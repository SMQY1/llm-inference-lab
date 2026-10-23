""" Flash Attention 简化版实现 =========================
包含：
1. 基础 Flash Attention（无 causal mask）
2. 带 causal mask 的版本（真 Flash Attention）
3. 正确性验证
4. 性能对比（Triton vs PyTorch）
"""
import torch
import triton
import triton.language as tl

# ============================================================
# 1. Flash Attention kernel（无 causal mask，BERT这类编码器使用）
# ============================================================
@triton.jit
def flash_attn_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, sm_scale,
    Out_ptr,
    seqlen_q, seqlen_k, head_dim,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_DMODEL: tl.constexpr,
):
    """
    Triton GPU核函数，FlashAttention前向，无因果mask
    Q_ptr/K_ptr/V_ptr/Out_ptr: Q,K,V,输出张量 在GPU显存的起始地址（指针，不是tensor）
    seqlen_q: Q的token数量；seqlen_k:K的token数量
    head_dim: 每个token向量维度
    BLOCK_M: 一次处理多少个Q token；BLOCK_N：一次处理多少K token
    BLOCK_DMODEL：等价head_dim，编译期常量
    """
    # 获取当前program编号，每一个program负责处理一块Q
    start_m = tl.program_id(0)
    # offs_m：当前Q块内，各个token在全局Q序列的索引，shape [BLOCK_M]
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    # offs_d：向量内部维度索引，0 ~ head_dim-1，shape [BLOCK_DMODEL]
    offs_d = tl.arange(0, BLOCK_DMODEL)

    # ========== 加载一块Q到SRAM ==========
    # 计算Q每个元素的显存指针：起始地址 + token偏移*维度数 + 向量内偏移
    q_ptrs = Q_ptr + offs_m[:, None] * BLOCK_DMODEL + offs_d[None, :]
    # 根据指针，从全局显存读取Q块到片上高速SRAM
    q = tl.load(q_ptrs)

    # ========== Online Softmax 三个核心状态变量 ==========
    # acc：结果累加器，保存逐步算出的注意力输出，初始全0，shape [BLOCK_M, BLOCK_DMODEL]
    acc = tl.zeros((BLOCK_M, BLOCK_DMODEL), dtype=tl.float32)
    # m_i：已经遍历过的所有K块，每行Q的最大分数，初始负无穷 shape [BLOCK_M]
    m_i = tl.zeros((BLOCK_M,), dtype=tl.float32) - float('inf')
    # l_i：softmax分母，exp累加总和，初始0，shape [BLOCK_M]
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)

    # 计算K序列需要切分成多少小块，也就是for循环迭代次数（向上取整除法）
    num_n_blocks = tl.cdiv(seqlen_k, BLOCK_N)

    # 循环遍历每一块K、V
    for start_n in range(0, num_n_blocks):
        # offs_n：当前K块内所有token，在全局K序列的索引
        offs_n = start_n * BLOCK_N + tl.arange(0, BLOCK_N)

        # 计算K、V显存指针，加载K块、V块到SRAM
        k_ptrs = K_ptr + offs_n[:, None] * BLOCK_DMODEL + offs_d[None, :]
        v_ptrs = V_ptr + offs_n[:, None] * BLOCK_DMODEL + offs_d[None, :]
        k = tl.load(k_ptrs)
        v = tl.load(v_ptrs)

        # ========= 计算注意力相似度分数 Q*K^T =========
        # tl.trans(k) 转置K；tl.dot 矩阵乘法，得到QK转置
        qk = tl.dot(q, tl.trans(k))
        # 乘以缩放系数，防止exp数值爆炸
        qk *= sm_scale

        # ========= Online Softmax 更新逻辑 =========
        # m_block：当前这块K里面，每行Q的最大分数
        m_block = tl.max(qk, axis=1)
        # m_new：合并旧最大值m_i和当前块最大值，得到新全局最大值
        m_new = tl.maximum(m_i, m_block)
        # alpha：缩放系数，旧的exp全部需要乘以这个系数适配新最大值
        alpha = tl.exp(m_i - m_new)

        # p：未归一化softmax权重，减去最新全局最大值保证数值稳定
        p = tl.exp(qk - m_new[:, None])
        # l_new = 缩放后的旧总和 + 当前K块exp求和，更新累积分母
        l_new = l_i * alpha + tl.sum(p, axis=1)

        # 旧的累加结果acc，整体缩放，匹配新最大值
        acc = acc * alpha[:, None]
        # 计算当前K块的贡献 P @ V，加到累加器acc
        acc += tl.dot(p.to(v.dtype), v)

        # 更新状态变量，进入下一轮K块循环
        m_i = m_new
        l_i = l_new

    # 全部K块循环结束，归一化：acc除以累积总和，得到最终注意力输出
    acc = acc / l_i[:, None]

    # 计算输出张量的显存指针，把SRAM中acc写回全局显存
    out_ptrs = Out_ptr + offs_m[:, None] * BLOCK_DMODEL + offs_d[None, :]
    tl.store(out_ptrs, acc)

# ============================================================
# 2. Flash Attention kernel（带 causal mask，GPT解码器，看不到未来token）
# ============================================================
@triton.jit
def flash_attn_fwd_kernel_causal(
    Q_ptr, K_ptr, V_ptr, sm_scale,
    Out_ptr,
    seqlen_q, seqlen_k, head_dim,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_DMODEL: tl.constexpr,
):
    start_m = tl.program_id(0)
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_DMODEL)

    # 加载Q，mask防止索引越界，超出序列长度的位置填0
    q_ptrs = Q_ptr + offs_m[:, None] * BLOCK_DMODEL + offs_d[None, :]
    q = tl.load(q_ptrs, mask=offs_m[:, None] < seqlen_q, other=0.0)

    # Online Softmax状态变量初始化，和无causal版本一致
    acc = tl.zeros((BLOCK_M, BLOCK_DMODEL), dtype=tl.float32)
    m_i = tl.zeros((BLOCK_M,), dtype=tl.float32) - float('inf')
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)

    # causal核心：只遍历【序号<=当前Q】的K块，不会加载未来token
    hi = tl.minimum((start_m + 1) * BLOCK_M, seqlen_k)
    num_n_blocks = tl.cdiv(hi, BLOCK_N)

    for start_n in range(0, num_n_blocks):
        offs_n = start_n * BLOCK_N + tl.arange(0, BLOCK_N)

        # 加载K、V，增加越界mask
        k_ptrs = K_ptr + offs_n[:, None] * BLOCK_DMODEL + offs_d[None, :]
        v_ptrs = V_ptr + offs_n[:, None] * BLOCK_DMODEL + offs_d[None, :]
        k = tl.load(k_ptrs, mask=offs_n[:, None] < seqlen_k, other=0.0)
        v = tl.load(v_ptrs, mask=offs_n[:, None] < seqlen_k, other=0.0)

        # QK^T 点积+缩放
        qk = tl.dot(q, tl.trans(k))
        qk *= sm_scale

        # ==========因果掩码核心代码==========
        # offs_m[:, None] >= offs_n[None, :]：Q的token编号 >= K的token编号
        # 如果条件不成立（K是未来token），填充负无穷，softmax之后权重变成0
        causal_mask = offs_m[:, None] >= offs_n[None, :]
        qk = tl.where(causal_mask, qk, float('-inf'))

        # 下面Online Softmax逻辑和不带causal完全一样
        m_block = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_block)
        alpha = tl.exp(m_i - m_new)

        p = tl.exp(qk - m_new[:, None])
        l_new = l_i * alpha + tl.sum(p, axis=1)

        acc = acc * alpha[:, None]
        acc += tl.dot(p.to(v.dtype), v)

        m_i = m_new
        l_i = l_new

    # 归一化
    acc = acc / l_i[:, None]
    # 写回输出，带mask防止越界
    out_ptrs = Out_ptr + offs_m[:, None] * BLOCK_DMODEL + offs_d[None, :]
    tl.store(out_ptrs, acc, mask=offs_m[:, None] < seqlen_q)

# ============================================================
# 3. Python包装函数：对外调用入口，选择causal/非causal kernel
# ============================================================
def flash_attn_forward(q, k, v, sm_scale=None, causal=False):
    """
    对外接口
    q, k, v: shape (seq_len, head_dim)
    causal=True 开启因果掩码(GPT)；False关闭(BERT)
    """
    # 必须保证张量在显存中连续，才能用指针偏移公式读取
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    seqlen_q, head_dim = q.shape
    seqlen_k = k.shape[0]

    # 如果用户没有传入scale，自动计算 sm_scale = 1/sqrt(head_dim)
    if sm_scale is None:
        sm_scale = 1.0 / (head_dim ** 0.5)

    # 创建输出空tensor，和q形状、类型完全一致
    out = torch.empty_like(q)
    # 分块大小定义
    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_DMODEL = head_dim

    # grid：确定并行启动多少个GPU program，每一块Q对应一个program
    grid = (triton.cdiv(seqlen_q, BLOCK_M),)

    # 根据causal选择不同kernel执行
    if causal:
        flash_attn_fwd_kernel_causal[grid](
            q, k, v, sm_scale, out,
            seqlen_q, seqlen_k, head_dim,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_DMODEL=BLOCK_DMODEL,
            num_warps=4,
        )
    else:
        flash_attn_fwd_kernel[grid](
            q, k, v, sm_scale, out,
            seqlen_q, seqlen_k, head_dim,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_DMODEL=BLOCK_DMODEL,
            num_warps=4,
        )
    return out

# ============================================================
# 4. PyTorch原生朴素Attention参考实现（用来验证Triton代码正确性）
# ============================================================
def torch_attn(q, k, v, causal=False):
    scale = 1.0 / (q.shape[-1] ** 0.5)
    # QK^T 点积缩放
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    if causal:
        seqlen_q, seqlen_k = q.shape[0], k.shape[0]
        # 生成上三角mask，未来token位置填充-inf
        mask = torch.tril(torch.ones(seqlen_q, seqlen_k, device=q.device)) == 0
        scores = scores.masked_fill(mask, float('-inf'))
    attn = torch.softmax(scores, dim=-1)
    return torch.matmul(attn, v)

# ============================================================
# 5. 主程序：正确性校验 + 性能测速
# ============================================================
if __name__ == "__main__":
    torch.manual_seed(0)
    head_dim = 64
    device = 'cuda'

    print("=" * 70)
    print("  1. 正确性验证（无 causal mask）")
    print("=" * 70)

    seq_len = 128
    q = torch.randn(seq_len, head_dim, device=device, dtype=torch.float16)
    k = torch.randn(seq_len, head_dim, device=device, dtype=torch.float16)
    v = torch.randn(seq_len, head_dim, device=device, dtype=torch.float16)

    out_triton = flash_attn_forward(q, k, v, causal=False)
    out_ref = torch_attn(q, k, v, causal=False)
    # 对比Triton结果和原生torch结果，误差范围内相等则校验通过
    torch.testing.assert_close(out_triton, out_ref, atol=1e-2, rtol=1e-2)
    print("[OK] 无 causal mask 验证通过")

    print()
    print("=" * 70)
    print("  2. 正确性验证（带 causal mask）")
    print("=" * 70)

    out_triton_c = flash_attn_forward(q, k, v, causal=True)
    out_ref_c = torch_attn(q, k, v, causal=True)
    torch.testing.assert_close(out_triton_c, out_ref_c, atol=1e-2, rtol=1e-2)
    print("[OK] 带 causal mask 验证通过")

    print()
    print("=" * 70)
    print("  3. 性能对比（不带 causal mask）")
    print("=" * 70)
    print(f"{'seq_len':>10} {'Triton (ms)':>15} {'Torch (ms)':>15} {'speedup':>10}")
    print("-" * 70)

    for seq_len in [128, 256, 512, 1024, 2048]:
        try:
            q = torch.randn(seq_len, head_dim, device=device, dtype=torch.float16)
            k = torch.randn(seq_len, head_dim, device=device, dtype=torch.float16)
            v = torch.randn(seq_len, head_dim, device=device, dtype=torch.float16)

            # triton测速函数
            ms_triton = triton.testing.do_bench(
                lambda: flash_attn_forward(q, k, v, causal=False)
            )
            ms_torch = triton.testing.do_bench(
                lambda: torch_attn(q, k, v, causal=False)
            )
            speedup = ms_torch / ms_triton
            print(f"{seq_len:>10} {ms_triton:>15.3f} {ms_torch:>15.3f} {speedup:>9.2f}x")
        except RuntimeError as e:
            print(f"{seq_len:>10} {'OOM / Error':>15} {'-':>15} {'-':>10}  ({e})")

    print()
    print("=" * 70)
    print("  4. 性能对比（带 causal mask）")
    print("=" * 70)
    print(f"{'seq_len':>10} {'Triton (ms)':>15} {'Torch (ms)':>10}")
    print("-" * 70)

    for seq_len in [128, 256, 512, 1024, 2048]:
        try:
            q = torch.randn(seq_len, head_dim, device=device, dtype=torch.float16)
            k = torch.randn(seq_len, head_dim, device=device, dtype=torch.float16)
            v = torch.randn(seq_len, head_dim, device=device, dtype=torch.float16)

            ms_triton = triton.testing.do_bench(
                lambda: flash_attn_forward(q, k, v, causal=True)
            )
            ms_torch = triton.testing.do_bench(
                lambda: torch_attn(q, k, v, causal=True)
            )
            speedup = ms_torch / ms_triton
            print(f"{seq_len:>10} {ms_triton:>15.3f} {ms_torch:>15.3f} {speedup:>9.2f}x")
        except RuntimeError as e:
            print(f"{seq_len:>10} {'OOM / Error':>15} {'-':>15} {'-':>10}  ({e})")

    print()
    print("[DONE] 全部完成")
