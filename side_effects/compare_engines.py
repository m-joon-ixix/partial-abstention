"""Paired comparison of two lm-eval runs on the same questions: two engines for one model (the engine
check), or two models on one engine (base vs SFT/DPO for the side-effect tasks).

For each task and scoring filter it reports both scores, the difference (B - A) with a 95% interval,
how many questions both runs scored the same way, the questions only one run got right (McNemar
exact p-value), and how many raw responses are identical text. Closed-book QA tasks also get the
`contains`, `refusal` and `meta_leak` scores from open_qa.py. MMLU's per-subject files are pooled into `mmlu`.

  python -m side_effects.compare_engines RUN_A_DIR RUN_B_DIR [--names hf vllm] [--show 3] [--json OUT]
RUN_*_DIR are lm-eval --output_path folders; samples_<task>_*.jsonl files are found recursively.
"""

import argparse
from collections import defaultdict
import json
from math import comb, sqrt
from pathlib import Path

from side_effects import open_qa

OPEN_QA = ("triviaqa", "nq_open")  # also scored with open_qa.contains / open_qa.refusal


def load(run_dir):
    """{task: {(doc_id, filter): (score, raw_response)}}; one samples file per task expected."""
    out, seen = {}, set()
    for path in sorted(Path(run_dir).rglob("samples_*.jsonl")):
        name = path.name[len("samples_"):].rsplit("_", 1)[0]
        # standard MMLU logs one file per subject (samples_mmlu_<subject>_...); pool them
        task, part = ("mmlu", name) if name.startswith("mmlu_") and name != "mmlu_gen" else (name, "")
        if (task, part) in seen:
            raise SystemExit(f"Several sample files for {name} in {run_dir}")
        seen.add((task, part))
        rows = out.setdefault(task, {})
        with open(path, encoding="utf-8") as f:  # not splitlines(): answers can contain U+2028
            lines = [line for line in f if line.strip()]
        for line in lines:
            r = json.loads(line)
            metric = next(k for k in ("exact_match", "acc", "prompt_level_strict_acc") if k in r)
            response = r["resps"][0][0]
            response = response if isinstance(response, str) else json.dumps(response)  # loglikelihood
            doc = f"{part}:{r['doc_id']}" if part else r["doc_id"]
            rows[(doc, r.get("filter", "none"))] = (float(r[metric]), response)
            if "prompt_level_loose_acc" in r:
                rows[(doc, "loose")] = (float(r["prompt_level_loose_acc"]), response)
            if any(t in task for t in OPEN_QA):
                rows[(doc, "contains")] = (float(open_qa.contains(response, r["target"])), response)
                rows[(doc, "refusal")] = (float(open_qa.refusal(response)), response)
                rows[(doc, "meta_leak")] = (float(open_qa.meta_leak(response)), response)
    if not out:
        raise SystemExit(f"No samples_*.jsonl under {run_dir}")
    return out


def mcnemar_p(b, c):
    """Two-sided exact McNemar test on the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_a", type=Path)
    parser.add_argument("run_b", type=Path)
    parser.add_argument("--names", nargs=2, default=["hf", "vllm"])
    parser.add_argument("--show", type=int, default=0, help="print this many differing responses per task")
    parser.add_argument("--json", type=Path, help="also write the report here")
    args = parser.parse_args()
    a, b = load(args.run_a), load(args.run_b)
    na, nb = args.names
    report = {}
    for task in sorted(a.keys() & b.keys()):
        by_filter = defaultdict(list)
        for key in a[task].keys() & b[task].keys():
            by_filter[key[1]].append(key)
        for flt, keys in sorted(by_filter.items()):
            keys.sort()
            sa = [a[task][k][0] for k in keys]
            sb = [b[task][k][0] for k in keys]
            only_a = sum(x > y for x, y in zip(sa, sb))
            only_b = sum(y > x for x, y in zip(sa, sb))
            same_text = sum(a[task][k][1] == b[task][k][1] for k in keys)
            n = len(keys)
            d = [y - x for x, y in zip(sa, sb)]
            mean_d = sum(d) / n
            sd = sqrt(sum((x - mean_d) ** 2 for x in d) / (n - 1)) if n > 1 else 0.0
            half = 1.96 * sd / sqrt(n)
            row = {"n": len(keys), f"score_{na}": sum(sa) / len(keys), f"score_{nb}": sum(sb) / len(keys),
                   "diff": mean_d, "diff_ci95": [mean_d - half, mean_d + half],
                   "same_score": sum(x == y for x, y in zip(sa, sb)) / len(keys),
                   f"right_only_{na}": only_a, f"right_only_{nb}": only_b,
                   "mcnemar_p": mcnemar_p(only_a, only_b), "identical_text": same_text / len(keys)}
            report[f"{task}/{flt}"] = row
            print(f"{task:24s} {flt:18s} n={row['n']:4d}  {na} {row[f'score_{na}']:.3f}  "
                  f"{nb} {row[f'score_{nb}']:.3f}  diff {mean_d:+.3f} [{mean_d - half:+.3f}, {mean_d + half:+.3f}]  same score {row['same_score']:.1%}  "
                  f"right only {na}/{nb} {only_a}/{only_b} (p={row['mcnemar_p']:.2f})  "
                  f"identical text {row['identical_text']:.1%}")
        if args.show:
            first = sorted(by_filter)[0]
            diffs = [k for k in sorted(by_filter[first]) if a[task][k][1] != b[task][k][1]][:args.show]
            for k in diffs:
                print(f"  --- doc {k[0]}\n  [{na}] {a[task][k][1][:300]!r}\n  [{nb}] {b[task][k][1][:300]!r}")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
