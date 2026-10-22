# 推理优化实验计划

## 控制变量原则
所有实验遵守：
1. 同一张 GPU、同一个模型、同一个 prompt
2. 采样参数固定（temperature=0.0，max_tokens=200）
3. 每个配置测足够多次（并发×4）
4. 结果存 JSON，可复现

## 实验清单
- E1: HF vs vLLM（框架）
- E2: 并发扩展性 [1,2,4,8,16,32]
- E3: 量化对比 FP16 / AWQ / GPTQ
- E4: gpu_memory_utilization [0.7,0.8,0.9,0.95]
- E5: Prefix Caching 开/关
- E6: max_model_len [512,1024,2048,4096]
- E7: vLLM 短板探索（待定）

## 执行顺序
1. 开机、启 vLLM（8001）、启 HF 后端（8000）
2. `cd experiments && python e1_framework.py`
3. `python plot.py`
4. 依次跑 e2-e6
5. 关机

## 环境
- GPU: RTX 3080 Ti
- 模型: Qwen2.5-1.5B-Instruct
- vLLM: 0.30.0