"""GPU 到手后，第一个跑这个脚本检查环境"""
import os
import sys

print("=" * 60)
print("  环境检查")
print("=" * 60)

# 1. Python 路径
print(f"\n[1] Python: {sys.executable}")
print(f"    版本: {sys.version}")

# 2. Torch / CUDA
try:
    import torch
    print(f"\n[2] PyTorch: {torch.__version__}")
    print(f"    CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"    GPU: {torch.cuda.get_device_name(0)}")
        print(f"    显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
except Exception as e:
    print(f"\n[2] PyTorch 出错: {e}")

# 3. 关键包
print(f"\n[3] 关键包:")
for pkg in ["requests", "matplotlib", "transformers", "fastapi", "uvicorn", "openai"]:
    try:
        mod = __import__(pkg)
        version = getattr(mod, "__version__", "unknown")
        print(f"    {pkg}: {version}")
    except ImportError:
        print(f"    {pkg}: ❌ 未安装")

# 4. 项目目录
print(f"\n[4] 项目目录: {os.path.dirname(os.path.abspath(__file__))}")

# 5. 结果目录
results_dir = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "results"
)
print(f"\n[5] 结果目录: {os.path.abspath(results_dir)}")
if os.path.exists(results_dir):
    files = os.listdir(results_dir)
    json_files = [f for f in files if f.endswith(".json")]
    print(f"    已有 {len(json_files)} 个 JSON 文件")

print("\n完成。")