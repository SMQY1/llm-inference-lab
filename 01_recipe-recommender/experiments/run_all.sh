#!/bin/bash
# 前提：vLLM 在 8001，HF 在 8000 都在跑
set -e
cd "$(dirname "$0")"

mkdir -p ../results/plots

echo "===== E1: 框架对比 ====="
python e1_framework.py

echo "===== E2: 并发扩展性 ====="
python e2_concurrency.py

echo "===== E3: 量化对比 ====="
python e3_quantization.py

echo "===== E4: 参数调优 ====="
python e4_param_tuning.py

echo "===== E5: Prefix Caching ====="
python e5_prefix_cache.py

echo "===== E6: max_model_len ====="
python e6_max_len.py

echo "===== 画图 ====="
python plot.py

echo "全部完成！结果在 ../results/"