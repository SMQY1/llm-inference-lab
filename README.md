# LLM Inference Lab (大模型推理与部署实验室)

本仓库记录了我从大模型应用推理到 Triton 底层算子手写、再到算子级性能剖析的系统性工程实践。通过"宏观框架压测""微观算子实现"与"Profiling 驱动优化"相结合，深入探究大模型推理的性能瓶颈与优化方法。

项目分为三个核心子模块：

1. **[`01-recipe-recommender`](./01-recipe-recommender)**：基于 vLLM 的大模型应用推理优化与性能评测（宏观）。
2. **[`02-triton-practice`](./02-triton-practice)**：基于 Triton 的核心算子手写与加速（微观）。
3. **[`03-prosan-repro`](./03-prosan-repro)**：基于 PyTorch Profiler 的推理算子级剖析与优化 Benchmark（性能剖析驱动优化）。

---

## 📁 模块一：Recipe Recommender (vLLM 推理优化)

**定位**：应用层 / 推理框架优化 / 性能评测方法学  
**背景**：以"菜谱推荐"为载体，系统性评测 vLLM 相对于 HF 原生推理的优势，并深入探索量化、缓存、调参等工程实践。

### 核心发现

- **框架差异**：同卡同模型下，vLLM 相比 HF 原生推理，并发 16 时吞吐提升 **104 倍**。
- **量化双赢**：AWQ-INT4 不仅省 **63%** 显存，吞吐还提升 **52%**，且 20 个 prompt 质量一致率 **90%**。
- **顺序偏差（重点）**：发现同一配置冷热机性能差 22-40%。使用"随机顺序 + 3轮重复 + 配对 t-test（t=14.0, p<0.05）"，推翻了原先"0.9 最优"的直觉结论，证明了评测顺序对结果的影响。
- **长上下文**：4K prompt 延迟仅 0.36s，验证了 vLLM 的 Prefill 优化效率。

👉 **[查看详细实验报告 (report.md)](01-recipe-recommender/report_v3.md)**

---

## 📁 模块二：Triton Practice (核心算子手写)

**定位**：底层算子 / CUDA 替代 / Kernel 融合  
**背景**：为了理解大模型推理的底层访存瓶颈（Memory Wall），使用 Triton 从零手写了 Softmax 和 Flash Attention 算子。

### 核心产出

1. **Fused Softmax**：对比 PyTorch JIT，通过 kernel 融合减少显存读写，在 3080 Ti 上达到 **~800 GB/s** 的有效带宽。
2. **Flash Attention**：实现了基础的 Attention 前向传播与 Online Softmax。
   - 序列越长，Triton 计算访存比优势越明显。
   - **压测数据澄清**：在 `seq_len=2048`、单头、无 Causal Mask 的极限压测条件下，经过 Kernel 融合优化的 Triton 实现，相比未经底层高度特化的 PyTorch 原生逐算子实现，吞吐提升 **4.08 倍**。
3. **踩坑记录**：在云端配置 Triton 环境，安装 pandas/ninja 依赖，以及处理 vim 粘贴缩进等问题。

👉 **[查看 Triton 代码](./02-triton-practice)**

---

## 📁 模块三：ProSan Repro (推理 Profiling 与优化 Benchmark)

**定位**：算子级性能剖析 / 瓶颈归因 / 优化方向验证  
**背景**：以 Flan-T5-base 代理 ProSan 做 Seq2Seq 隐私清洗，在 AutoDL RTX 4090 D 上用 PyTorch Profiler 抓取算子级时间线，并在关闭 profiler 的条件下做精度与批处理的端到端基准复测。

### 核心发现

- **启动受限（launch-bound）**：深度采集下 GPU kernel 实际计算仅占约 4%，2.29 万次细碎 kernel 启动与 CPU 调度主导耗时；batch=1 的 cublasGemv 占 GPU 时间 36.7%，Flash Attention 次之。
- **数据口径严谨**：厘清 1318 s 墙钟时间为 `with_stack/profile_memory` 全开的插桩膨胀结果，**仅用于分析相对分布**，不代表真实端到端延迟；真实延迟须关 profiler 另测。
- **批处理放大是唯一被清晰验证的有效优化**：FP16 下 batch 1→8 吞吐从 2.38 升至 27.55 req/s（约 **11.6 倍**），直接针对启动受限瓶颈。
- **INT8 省显存成立、加速不成立**：398.9 MB 相对约 990 MB 省约 60%，但 weight-only 量化的反量化开销使小模型 batch=1 反而更慢（约 0.75 s）。

👉 **[查看 Profiling 报告](./03-prosan-repro/ProSan推理Profiling实验报告.md)** ｜ **[精简版](./03-prosan-repro/ProSan推理Profiling实验报告_精简版.md)** ｜ **[Benchmark 报告](./03-prosan-repro/ProSan推理优化Benchmark实验报告.md)** ｜ **[最小复现代码](./03-prosan-repro/prosan_minimal.py)**

---

## 🛠️ 技术栈总览

- **大模型推理**：vLLM, HuggingFace Transformers, AWQ 量化
- **底层算子**：Triton, PyTorch (CUDA)
- **性能剖析**：PyTorch Profiler, Chrome/Kineto Trace, 算子级归因
- **应用后端**：FastAPI, Uvicorn
- **实验方法**：控制变量法, 统计分析 (配对 t-test), 精度/批处理对照 Benchmark

---

## 📝 学习心得

不要盲目相信教程或直觉。在 vLLM 评测中，我学到了"评测顺序比数据更容易骗人"；在 Triton 手写中，我体会到了"内存墙"对算子性能的决定性影响；在 ProSan Profiling 中，我学会了先质疑测量本身——1318 秒里绝大部分是插桩开销，不厘清口径就会得出完全错误的结论。写代码只是第一步，严谨的量化分析才是揭示性能本质的钥匙。

---

*如果你对我的实验细节或代码感兴趣，欢迎通过 Issue 联系我。*