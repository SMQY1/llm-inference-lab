def softmax_kernel(output_ptr,input_ptr,
                   input_row_stride,output_row_stride,
                   n_rows,n_cols,
                   BLOCK_SIZE:tl.constexpr,
                   num_stages):
    #当前这个program在第0维度的编号
    row_start = tl.program_id(0)
    #一共启动了多少个program
    row_step = tl.num_program(0)

    for row_idx in tl.range(row_start,n_rows,row_step,num_stages = num_stages):
        #每一行的首地址
        row_start_ptr = input_ptr + row_idx * input_row_stride
        #相对于首地址的偏移地址，相对于第一个的列地址
        col_offsets = tl.arange(0,BLOCK_SIZE)
        #计算出每一个需要读取元素地址
        input_ptrs = row_start_ptr + col_offsets
        mask = col_offsets < n_cols

        row = tl.load(input_ptrs,mask = mask,other = -float('inf'))

        row_minus_max = row - tl.max(row,axis = 0)
        numerator = tl.exp(row_minus_max)
        denominator = tl.sum(numerator,axis = 0)
        softmax_output = numerator / denominator

        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        output_ptrs = output_row_start_ptr + col_offsets
        tl.store(output_ptrs,softmax_output,mask = mask)

# ========== 获取GPU硬件参数，用来自动计算并行度/占用率 ==========
properties = driver.active.utils.get_device_properties(DEVICE.index)
NUM_SM = properties["multiprocessor_count"]  # GPU SM（流式多处理器）总数
NUM_REGS = properties["max_num_regs"]        # 每个SM拥有的寄存器数量
SIZE_SMEM = properties["max_shared_mem"]     # 每个SM的共享内存大小（字节）
WARP_SIZE = properties["warpSize"]            # 一个warp包含多少线程，NVIDIA一般32

def sftmax(x):
    n_rows,n_cols = x.shape
    BLOCK_SIZE = triton.next.power_2(n_cols)
    #每个program由8个warp组成
    num_wraps = 8
    #共享内存大就用4级流水线，否则2级
    num_stages = 4 if SIZE_SMEM > 200000 else 2
    #预先分配输出张量，形状设备类型和x完全一样
    y = torch.empty_like(x)
    #warmup:预热kernel，提前编译、收集kernel资源占用（寄存器、共享内存）
    kernel = softmax_kernel.warmup(
        y,x,x.stride(0),y.stride(0),n_rows,n_cols,
        BLOCK_SIZE = BLOCK_SIZE,num_stages = num_stages,
        num_wraps = num_wraps,grid = (1,)
    )
    kernel._init_handles()
    #每个线程占用寄存器的数量
    n_regs = kernel.n_regs
    #每个program占用共享内存字节数
    size_smem = kernel.metadata.shared

    """- `NUM_GPRS`：单个 CU 全部逻辑通用寄存器（GPR）总数
- `WARP_SIZE`：1 个 wavefront 里面的线程数量（CDNA=64）
- `n_regs`：单个线程占用多少个 GPR 寄存器
"""

    if is_hip():
        NUM_GPRS = NUM_REGS
        if is_cdna():
            NUM_GPRS = NUM_REGS * 2
        MAX_NUM_THREADS = properties["max_threads_per_sm"]
        max_num_waves = MAX_NUM_THREADS // WARP_SIZE
        occupancy = min(NUM_GPRS // n_regs// WARP_SIZE,max_num_waves) // num_wraps
    else:
        occupancy = NUM_REGS // (n_regs * WARP_SIZE * num_wraps)

    occupancy = min(occupancy,SIZE_SMEM // size_smem)
    num_programs = NUM_SM * occupancy
    num_programs = min(num_programs,n_rows)

    kernel[(num_programs,1,1)](
        y,x,x.stride(0),y.stride(0),n_rows,n_cols,BLOCK_SIZE,num_stages)
    return y

if __name__ == '__main__':
    torch.manual_seed(0)
    x = torch.randn(1823,781,device = DEVICE)
    y_triton = softmax(x)
    y_torch = torch.softmax(x,axis = 1)
    assert torch.allclose(y_triton,y_torch),(y_triton,y_torch)
    print("【OK】 单元测试成功")

    @triton.testing.pref_report(
        triton.testing.Benchmark(
            x_name=['N'],
            x_vals = [128 * i for i in range(2,100)],
            line_arg = 'provider',
            line_vals = ['triton', 'torch', 'naive_softmax'],
            line_names = ["Triton", "Torch", "Naive Softmax"],
            styles=[('blue', '-'), ('green', '-'), ('red', '-')],
            ylabel = "GB/s",
            plot_name = "softmax-performance",
            args = {'M': 4096}
        ))

    def benchmark(M,N,provider):
        x = torch.randn(M,N,device = DEVICE,dtype = torch.float32)

        if provider == 'torch':
            ms = triton.testing.do_bench(lambda : torch.softmax(x,axis = -1))
        if provider == 'triton':
            ms = triton.testing.do_bench(lambda: softmax(x))
        if provider == 'naive_softmax':
            ms = triton.testing.do_bench(lambda: naive_softmax(x))
        gbps = lambda ms: 2 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)
        return gbps(ms)

    benchmark.run()