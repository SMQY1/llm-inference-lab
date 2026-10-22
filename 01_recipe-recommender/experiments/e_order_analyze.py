"""分析顺序偏差数据"""
import os
import json
import statistics

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def load(name):
    with open(os.path.join(RESULTS, name), encoding="utf-8") as f:
        return json.load(f)


def main():
    configs = ["0.7", "0.8", "0.9"]
    data = {c: [] for c in configs}

    for c in configs:
        for r in [1, 2, 3]:
            try:
                d = load(f"e_order_{c}_round{r}.json")
                # 取并发 16 的吞吐
                tps = d["results"][-1]["throughput"]
                data[c].append(tps)
            except FileNotFoundError:
                print(f"⚠️ 缺文件 e_order_{c}_round{r}.json")

    print("=" * 70)
    print("  顺序偏差分析（并发 16 吞吐）")
    print("=" * 70)
    print(f"  {'配置':>6}  {'轮1':>8}  {'轮2':>8}  {'轮3':>8}  {'均值':>8}  {'标准差':>8}")
    print("-" * 70)
    for c in configs:
        vals = data[c]
        if len(vals) < 3:
            print(f"  {c:>6}  {'数据不足':>30}")
            continue
        avg = statistics.mean(vals)
        std = statistics.stdev(vals)
        print(f"  {c:>6}  {vals[0]:>8.2f}  {vals[1]:>8.2f}  {vals[2]:>8.2f}  "
              f"{avg:>8.2f}  {std:>8.2f}")

    # 判断
    print()
    print("  判断依据：")
    print("  - 若「配置间均值差异」> 「配置内标准差」 → 配置差异显著")
    print("  - 若「配置内标准差」大 → 顺序偏差占主导")


if __name__ == "__main__":
    main()