# LLM Inference Lab (大模型推理与部署实验室)

本仓库记录了我从大模型应用推理到 Triton 底层算子手写的系统性工程实践。通过"宏观框架压测"与"微观算子实现"相结合，深入探究大模型推理的性能瓶颈与优化方法。

项目分为两个核心子模块：

1. **[`01-recipe-recommender`](./01-recipe-recommender)**：基于 vLLM 的大模型应用推理优化与性能评测（宏观）。
2. **[`02-triton-practice`](./02-triton-practice)**：基于 Triton 的核心算子手写与加速（微观）。

---

## 📁 模块一：Recipe Recommender (vLLM 推理优化)

**定位**：应用层 / 推理框架优化 / 性能评测方法学  
**背景**：以"菜谱推荐"为载体，系统性评测 vLLM 相对于 HF 原生推理的优势，并深入探索量化、缓存、调参等工程实践。

### 核心发现

- **框架差异**：同卡同模型下，vLLM 相比 HF 原生推理，并发 16 时吞吐提升 **104 倍**。
- **量化双赢**：AWQ-INT4 不仅省 **63%** 显存，吞吐还提升 **52%**，且 20 个 prompt 质量一致率 **90%**。
- **顺序偏差（重点）**：发现同一配置冷热机性能差 22-40%。使用"随机顺序 + 3轮重复 + 配对 t-test（t=14.0, p<0.05）"，推翻了原先"0.9 最优"的直觉结论，证明了评测顺序对结果的影响。
- **长上下文**：4K prompt 延迟仅 0.36s，验证了 vLLM 的 Prefill 优化效率。

👉 **[查看详细实验报告 (report.md)](./01-recipe-recommender/report.md)**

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

## 🛠️ 技术栈总览

- **大模型推理**：vLLM, HuggingFace Transformers, AWQ 量化
- **底层算子**：Triton, PyTorch (CUDA)
- **应用后端**：FastAPI, Uvicorn
- **实验方法**：控制变量法, 统计分析 (配对 t-test)

---

## 📝 学习心得

不要盲目相信教程或直觉。在 vLLM 评测中，我学到了"评测顺序比数据更容易骗人"；在 Triton 手写中，我体会到了"内存墙"对算子性能的决定性影响。写代码只是第一步，严谨的量化分析才是揭示性能本质的钥匙。

---

*如果你对我的实验细节或代码感兴趣，欢迎通过 Issue 联系我。*