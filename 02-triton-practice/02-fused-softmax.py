# 导入依赖库
import torch
import triton
import triton.language as tl
from triton.runtime import driver

# 获取当前GPU设备（你租的云端GPU）
DEVICE = triton.runtime.driver.active.get_active_torch_device()

def is_hip():
    """判断当前Triton后端是不是AMD的HIP（AMD GPU）
    返回True=AMD GPU；False=NVIDIA CUDA GPU
    """
    return triton.runtime.driver.active.get_current_target().backend == "hip"

def is_cdna():
    """判断是否是AMD CDNA架构GPU（如A100 AMD版，gfx9系列）"""
    return is_hip() and triton.runtime.driver.active.get_current_target().arch in (
        'gfx940', 'gfx941', 'gfx942', 'gfx90a')

def naive_softmax(x):
    """
    朴素版本softmax，用原生PyTorch实现，作为基准对照
    输入x: [M, N]二维张量，按dim=1对每行做softmax
    softmax公式：exp(x_i - max) / sum(exp(x_i - max))
    减去每行最大值是为了防止exp数值溢出
    """
    # 取出每一行的最大值，shape [M]
    x_max = x.max(dim=1)[0]
    # 广播：每行所有元素减去该行最大值，x_max[:,None]扩充维度
    z = x - x_max[:, None]
    # 分子：e的z次方
    numerator = torch.exp(z)
    # 分母：每行所有exp值求和，shape [M]
    denominator = numerator.sum(dim=1)
    # 分子 / 分母，广播相除得到softmax结果
    ret = numerator / denominator[:, None]
    return ret

# Triton JIT编译装饰器：把这个函数编译成GPU kernel，运行在GPU上
@triton.jit
def softmax_kernel(output_ptr, input_ptr,
                   input_row_stride, output_row_stride,
                   n_rows, n_cols,
                   BLOCK_SIZE: tl.constexpr,
                   num_stages: tl.constexpr):
    """
    Triton GPU内核：在GPU上并行计算softmax
    参数说明：
    output_ptr: 输出张量y的显存起始指针
    input_ptr:  输入张量x的显存起始指针
    input_row_stride: 输入张量一行占多少元素（步长）
    output_row_stride:输出张量一行占多少元素
    n_rows: 矩阵总行数 M
    n_cols: 矩阵总列数 N
    BLOCK_SIZE: 单次kernel加载处理多少列，编译期常量
    num_stages: 软件流水线阶段数，用来掩盖显存延迟
    """
    # program_id(0): 当前这个program在第0维度的编号
    row_start = tl.program_id(0)
    # num_programs(0): 一共启动了多少个program
    row_step = tl.num_programs(0)

    # tl.range：Triton专用循环，轮询分配行 + 开启软件流水线
    # 当前program处理：row_start, row_start+row_step, row_start+2*row_step...
    for row_idx in tl.range(row_start, n_rows, row_step, num_stages=num_stages):
        # 计算当前行在输入显存中的起始地址
        row_start_ptr = input_ptr + row_idx * input_row_stride
        # 生成0~BLOCK_SIZE-1的列偏移数组
        col_offsets = tl.arange(0, BLOCK_SIZE)
        # 计算这一行所有待读取元素的显存地址
        input_ptrs = row_start_ptr + col_offsets
        # mask掩码：当BLOCK_SIZE大于真实n_cols时，超出列的位置无效
        mask = col_offsets < n_cols
        # 从显存加载一行数据；mask无效位置填充-inf，exp(-inf)=0
        row = tl.load(input_ptrs, mask=mask, other=-float('inf'))

        # 减去本行最大值，防止exp溢出
        row_minus_max = row - tl.max(row, axis=0)
        numerator = tl.exp(row_minus_max)       # exp计算
        denominator = tl.sum(numerator, axis=0)# 求和得到分母
        softmax_output = numerator / denominator# softmax结果

        # 计算输出行的起始显存地址
        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        output_ptrs = output_row_start_ptr + col_offsets
        # 将计算好的softmax结果写回全局显存，同样带上掩码
        tl.store(output_ptrs, softmax_output, mask=mask)

# ========== 获取GPU硬件参数，用来自动计算并行度/占用率 ==========
properties = driver.active.utils.get_device_properties(DEVICE.index)
NUM_SM = properties["multiprocessor_count"]  # GPU SM（流式多处理器）总数
NUM_REGS = properties["max_num_regs"]        # 每个SM拥有的寄存器数量
SIZE_SMEM = properties["max_shared_mem"]     # 每个SM的共享内存大小（字节）
WARP_SIZE = properties["warpSize"]            # 一个warp包含多少线程，NVIDIA一般32

def softmax(x):
    """
    Host端（CPU）包装函数：调用上面的triton kernel，对外提供softmax接口
    输入x：二维张量 [M,N]，在GPU上
    返回：softmax后的张量y，shape和x一致
    """
    # 获取输入矩阵行列
    n_rows, n_cols = x.shape
    # BLOCK_SIZE必须是2的幂，取大于等于n_cols最小的2次幂
    BLOCK_SIZE = triton.next_power_of_2(n_cols)

    num_warps = 8  # 每个program由8个warp组成
    # 共享内存大就用4级流水线，否则2级
    num_stages = 4 if SIZE_SMEM > 200000 else 2

    # 预先分配输出张量，形状设备类型和x完全一样
    y = torch.empty_like(x)

    # warmup：预热kernel，提前编译、收集kernel资源占用（寄存器、共享内存）
    kernel = softmax_kernel.warmup(
        y, x, x.stride(0), y.stride(0), n_rows, n_cols,
        BLOCK_SIZE=BLOCK_SIZE, num_stages=num_stages,
        num_warps=num_warps, grid=(1,))
    kernel._init_handles()

    # 读取编译后kernel硬件资源消耗
    n_regs = kernel.n_regs          # 每个线程占用寄存器数量
    size_smem = kernel.metadata.shared # 每个program占用共享内存字节数

    # 根据AMD / NVIDIA不同架构，计算occupancy（SM占用率）
    if is_hip():
        NUM_GPRS = NUM_REGS
        if is_cdna():
            NUM_GPRS = NUM_REGS * 2
        MAX_NUM_THREADS = properties["max_threads_per_sm"]
        max_num_waves = MAX_NUM_THREADS // WARP_SIZE
        occupancy = min(NUM_GPRS // WARP_SIZE // n_regs, max_num_waves) // num_warps
    else:
        # NVIDIA GPU占用率公式：每个SM最多可以放多少个program
        occupancy = NUM_REGS // (n_regs * WARP_SIZE * num_warps)

    # 寄存器算出来的占用率 和 共享内存限制，取更小值
    occupancy = min(occupancy, SIZE_SMEM // size_smem)
    # 总program数量 = SM数量 × 每个SM最多能跑的program
    num_programs = NUM_SM * occupancy
    # program数量不能超过总行数，没必要创建多于任务数的program
    num_programs = min(num_programs, n_rows)

    # 启动kernel！grid=(num_programs,1,1)，在GPU上并行运行program
    kernel[(num_programs, 1, 1)](
        y, x, x.stride(0), y.stride(0), n_rows, n_cols, BLOCK_SIZE, num_stages)
    return y

if __name__ == "__main__":
    # 设置随机种子，保证每次运行生成相同随机数，方便复现
    torch.manual_seed(0)
    # 在GPU生成[1823,781]的正态分布随机矩阵
    x = torch.randn(1823, 781, device=DEVICE)
    # 我们手写Triton softmax
    y_triton = softmax(x)
    # PyTorch官方softmax，作为标准答案
    y_torch = torch.softmax(x, axis=1)
    # 断言：两个结果在浮点误差范围内相等；不等直接报错终止程序
    assert torch.allclose(y_triton, y_torch), (y_triton, y_torch)
    print("[OK] 单元测试通过")

    # Triton性能测试装饰器，自动批量跑benchmark，可绘图/打印数据
    @triton.testing.perf_report(
        triton.testing.Benchmark(
            x_names=['N'],                    # 自变量名称，x轴
            x_vals=[128 * i for i in range(2, 100)], # 列N的取值列表
            line_arg='provider',              # 区分不同实现版本
            line_vals=['triton', 'torch', 'naive_softmax'],
            line_names=["Triton", "Torch", "Naive Softmax"],
            styles=[('blue', '-'), ('green', '-'), ('red', '-')],
            ylabel="GB/s",                    # Y轴：显存带宽GB/s，越高越好
            plot_name="softmax-performance",  # 保存图片文件名
            args={'M': 4096},                 # 固定行数M=4096，只改变N
        ))
    def benchmark(M, N, provider):
        """测速函数，M固定4096，N变化；provider选择不同softmax实现"""
        # 生成测试矩阵，float32，放GPU
        x = torch.randn(M, N, device=DEVICE, dtype=torch.float32)
        # 根据provider选择对应的softmax实现，多次运行测耗时(ms)
        if provider == 'torch':
            ms = triton.testing.do_bench(lambda: torch.softmax(x, axis=-1))
        if provider == 'triton':
            ms = triton.testing.do_bench(lambda: softmax(x))
        if provider == 'naive_softmax':
            ms = triton.testing.do_bench(lambda: naive_softmax(x))

        # 计算显存带宽 GB/s
        # 2 * numel * element_size：读输入 + 写输出总字节；1e-9转GB；ms*1e-3转秒
        gbps = lambda ms: 2 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)
        return gbps(ms)

    # 运行benchmark：不画图，控制台打印所有测试数据
    benchmark.run(show_plots=False, print_data=True)
