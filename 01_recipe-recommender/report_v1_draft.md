# vLLM 推理优化实验报告

## 环境
- GPU: NVIDIA RTX 3080 Ti (12 GB)
- 模型: Qwen2.5-1.5B-Instruct
- 推理框架: vLLM 0.30.0
- 硬件位置: AutoDL 云端 (内蒙 B 区)
- 部署方式: Docker/conda + SSH 隧道

## 性能对比

| 方案 | 模型 | 硬件 | 单请求延迟 | 并发 8 平均延迟 |
|------|------|------|------------|------------------|
| HF 原生 | Qwen2.5-0.5B | 本地 CPU | 15948 ms | 串行爆炸 |
| vLLM | Qwen2.5-1.5B | RTX 3080 Ti | **647 ms** | **2.71 s** |

## 关键优化点

1. **PagedAttention**: KV Cache 分页管理，显存利用率从 X 提升到 Y
2. **Continuous Batching**: 请求动态进出，并发 8 时延迟不爆炸
3. **CUDA Graph**: 减少 kernel 启动开销
4. **FlashInfer**: 加速 top-p / top-k 采样

## 并发测试结果
并发 1: 平均 2.64s, P95 2.92s
并发 4: 平均 2.70s, P95 2.92s
并发 8: 平均 2.71s, P95 2.89s


**关键发现**：并发从 1 涨到 8，**平均延迟几乎不变**，说明 vLLM 的 Continuous Batching 生效。

## 输出质量提升

| 项 | 阶段一 HF 0.5B | 阶段二 vLLM 1.5B |
|----|----------------|-------------------|
| 清蒸鲈鱼 | 50 kcal | **450 kcal** |
| 番茄炒蛋 | 60 kcal | **260 kcal** |
| 凉拌黄瓜 | 40 kcal | **100 kcal** |
| 合理性 | 明显偏低 | **符合常识** |

## 结论

1. **端到端延迟降低约 25 倍**（15948ms → 647ms）
2. **并发能力显著提升**（并发 8 时延迟不爆炸）
3. **输出质量提升**（模型更大 + 采样参数更合理）
4. **vLLM 通过 PagedAttention + Continuous Batching 实现了工业级推理性能**

## 环境部署记录

- 云 GPU: AutoDL RTX 3080 Ti
- vLLM 安装: pip install vllm (0.30.0)
- 模型来源: ModelScope (国内，规避 HF 被墙)
- 本地连接: SSH 隧道转发 8001 端口