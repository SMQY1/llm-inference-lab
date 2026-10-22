# LLM Inference Lab (大模型推理与部署实验室)

本仓库记录了我（大三计算机学生）从**上层应用推理**到**底层算子手写**的系统性学习与实验过程。

项目分为两个子模块：
1. **`01-recipe-recommender`**：基于 vLLM 的大模型应用推理优化（宏观）。
2. **`02-triton-practice`**：基于 Triton 的核心算子手写与加速（微观）。

---

## 📁 模块一：Recipe Recommender (vLLM 推理优化)
**定位**：应用层 / 推理框架优化 / 性能评测方法学
**背景**：以“菜谱推荐”为载体，系统性评测 vLLM 相对于 HF 原生推理的优势，并深入探索量化、缓存、调参等工程实践。

### 核心发现
- **框架差异**：同卡同模型下，vLLM 相比 HF 原生推理，并发 16 时吞吐提升 **104 倍**。
- **量化双赢**：AWQ-INT4 不仅省 **63%** 显存，吞吐还提升 **52%**，质量一致率 **90%**。
- **顺序偏差**：发现同一配置冷热机性能差 22-40%，用“随机顺序 + 配对 t-test”推翻了原有的“0.9最优”结论。
- **长上下文**：4K prompt 延迟仅 0.36s。

👉 **[查看详细报告 (report.md)](./01-recipe-recommender/report.md)**

---

## 📁 模块二：Triton Practice (核心算子手写)
**定位**：底层算子 / CUDA 替代 / Kernel 融合
**背景**：为了理解大模型推理的底层瓶颈，使用 Triton 从零手写了 Softmax 和 Flash Attention。

### 核心产出
1. **Fused Softmax**：对比 PyTorch JIT，通过 kernel 融合减少显存读写，达到 **~800 GB/s** 带宽。
2. **Flash Attention**：实现了无 Causal 和带 Causal mask 的版本。
   - 序列越长，Triton 优势越明显。
   - `seq_len=2048` 时，带 Causal mask 的版本比 PyTorch 原生实现快 **4.08 倍**。
3. **踩坑记录**：在云端配置 Triton 环境，安装 pandas/ninja 依赖，以及处理 vim/heredoc 粘贴缩进问题。

👉 **[查看 Triton 代码](./02-triton-practice/)**

---

## 🛠️ 技术栈总览
- **大模型框架**：vLLM, HuggingFace Transformers
- **底层算子**：Triton, PyTorch (CUDA)
- **应用后端**：FastAPI, Uvicorn
- **实验方法**：控制变量法, 统计分析 (配对 t-test)

## 📝 学习心得
不要盲目相信教程或直觉。在 vLLM 评测中，我学到了“评测顺序比数据更容易骗人”；在 Triton 手写中，我体会到了“内存墙”对算子性能的决定性影响。

---
*如果你对我的实验细节或代码感兴趣，欢迎联系我。*