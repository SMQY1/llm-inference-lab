# ProSan 推理 Profiling 实验报告（精简版）
基于 PyTorch Profiler 的算子级性能分析 · Flan-T5-base · 4090 D

## 一、背景与目的
用 Flan-T5-base 代理 ProSan 做本地 Seq2Seq 隐私清洗，在 4090D 上用 PyTorch Profiler 抓取算子级耗时，寻找端侧推理瓶颈。


## 二、核心数据

| **指标** | **数值** | **备注** |
| --- | --- | --- |
| 墙钟时间 | 1318.46 s | 本次为开启 with_stack=True 与 profile_memory=True 的深度采集，插桩开销导致总耗时严重膨胀；此数值仅用于统计内部算子相对分布，不代表真实端到端延迟。 |
| GPU kernel | 52.70 s | 占比 4.0% |
| CPU op | 2008.71 s | 含等待，非互斥 |
| cudaLaunchKernel | 168.01 s | 22,854 次 |
| Top 热点 | cublasGemv 19.42 s（占 GPU 36.7%）；FMHA 4.19 s | CPU 侧 scaled_dot_product_attention 283 s |


| 注：墙钟时间与 GPU kernel 时间的巨大落差，既可能来自真实的计算瓶颈，也可能被 profiler 自身的记录开销放大。真实端侧延迟需在关闭 profiler 的情况下另行测量，方能定量归因。 |
| --- |


## 三、关键结论
**瓶颈是 CPU / 启动受限，不是 GPU 算力。**GPU 算力时间只占 4%，大量时间花在 2.29 万次 kernel 启动上。

**逐 token 生成的典型特征。**batch=1 的 Gemv 主导（44%），Flash Attention 次之。

**优化方向明确。**Continuous Batching / CUDA Graph / 算子融合 / FP16 降精度。


## 破局思路
本次 profiling 揭示的是相对分布特征：GPU 计算时间仅占极小比例（约 4%），大量时间消耗在细碎的 kernel 启动与 CPU 调度上。在剥离 profiler 插桩后，绝对耗时虽会大幅下降，但“细碎 kernel 启动开销占比过高”这一结构性瓶颈依然存在（主导为 batch=1 的 Gemv 与 Flash Attention）。因此破局的关键不在于换更强的显卡，而在于减少 kernel 次数、提升单次计算密度。


### 一、三条优化主线
**削减 kernel 启动次数。**针对 2.29 万次细碎 kernel 调用的结构性问题，用 CUDA Graph 捕获解码步、配合算子融合来减少 launch 次数。

**提升计算密度。**引入 Continuous Batching / 连续批处理，把 batch=1 的 Gemv 转化为大批次 Gemm，让占比 36.7% 的矩阵向量乘转化为高并行度的矩阵乘，摊薄每 token 的固定开销。

**降低单次计算成本。**当前 FMHA 使用 f32，可评估 FP16 / BF16 甚至量化对精度与吞吐的影响；同时确认 KV Cache 在 sample 路径中被充分复用，减少重复的注意力计算。


### 二、方法学去噪
在动手优化前，必须先厘清 1318 秒的构成。采样路径下 max_new_tokens=128 且使用 sample，单步延迟本就高于贪心解码；叠加 profiler 的记录开销，墙钟时间被显著放大。建议在关闭 profiler 的条件下测真实吞吐与延迟，并对"生成配置固定 / profiler 开关"做对照实验，把真实瓶颈与测量噪声分离后再定量归因。


### 三、研究切入点
端侧隐私清洗场景对延迟敏感，而自回归逐 token 生成天然与低延迟诉求冲突。可将"batch=1 采样解码下的启动瓶颈"作为可优化点，围绕延迟、隐私清洗质量与显存占用三方权衡设计系统级对比实验，形成以 profiling 驱动优化的论文主线。
