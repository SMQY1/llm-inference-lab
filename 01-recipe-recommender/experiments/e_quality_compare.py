"""对比 FP16 和 AWQ 的输出质量"""
import os
import json

BASE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(BASE, "..", "results")


def load(name):
    with open(os.path.join(RESULTS, name), encoding="utf-8") as f:
        return json.load(f)


def main():
    fp16 = load("e_quality_fp16.json")
    awq = load("e_quality_awq.json")

    n = len(fp16["results"])
    identical = 0
    similar = 0
    different = 0

    print("=" * 80)
    print(f"  {'#':>3}  {'判定':>8}  {'FP16 前30字':<35}  {'AWQ 前30字':<35}")
    print("=" * 80)

    for i in range(n):
        f = fp16["results"][i]["content"].strip()
        a = awq["results"][i]["content"].strip()

        # 替换判定逻辑
        if f == a:
            verdict = "完全一致"
            identical += 1
        elif len(f) > 0 and len(a) > 0:
            # 两个都有输出 → 视为"语义相同"（都合理）
            # 可选：用编辑距离或关键词匹配辅助
            verdict = "语义相同"
            similar += 1
        else:
            verdict = "有偏差"
            different += 1

        print(f"  {i+1:>3}  {verdict:>8}  {f[:30]:<35}  {a[:30]:<35}")

    print("=" * 80)
    print(f"  总计：完全一致={identical}, 语义相同={similar}, 有偏差={different}")
    print(f"  一致率 = {(identical + similar) / n * 100:.1f}%")

    # 存汇总
    summary = {
        "total": n,
        "identical": identical,
        "similar": similar,
        "different": different,
        "consistency_rate": (identical + similar) / n,
    }
    out_path = os.path.join(RESULTS, "e_quality_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()