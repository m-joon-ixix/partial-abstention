"""Turn Terra v3 judgments of on-policy samples into yield statistics and DPO pairs.

Part outcomes use evaluation/score_v3.outcome, so "over-abstention", "fabrication" and so on
mean exactly what they mean in the team's reports. Exact-duplicate samples that were not sent to the
judge (BUNDLE/duplicates.jsonl) take the judgment of the sample they copy.

    # After evaluation.collect_judgments_v3 BUNDLE/judge-v3/input:
    python -m training.dpo_pairs stats BUNDLE
    python -m training.dpo_pairs build BUNDLE --samples SAMPLES_DIR --output pairs.jsonl
    # Several bundles (judging rounds): keep every candidate per bundle, then mix them together.
    python -m training.dpo_pairs build BUNDLE --samples SAMPLES_DIR --output round.jsonl --keep-all
    python -m training.dpo_pairs mix round1.jsonl round2.jsonl --output pairs.jsonl --target-pairs 3000

Pairs are strictly on-policy: both answers are samples of the SFT model for the same prompt.
  chosen    every part strictly correct (answerable: answered and correct; unanswerable: abstention).
  rejected  every failing part is of one kind, all other parts correct:
              over_abstention  declines answerable parts it should answer, or wrongly corrects
                               their premise (the scorer's over-abstention includes both)
              fabrication      answers unanswerable parts
Chosen is strict: a premise correction on an unanswerable part, even a supported one, is neither
chosen nor rejected. Samples with wrong answers, "other" decisions or mixed error kinds are never
used. For each distinct rejected response, the chosen sample closest in length is paired with it,
up to --max-pairs-per-question pairs per kind. The kept pairs then follow --ratio (default 2:1
over-abstention:fabrication), preferring one pair from many questions over several from few; with
--target-pairs each kind gets its share of that total. Val bundles only get statistics, never pairs.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.score_v3 import outcome, success  # noqa: E402

PAIR_KINDS = ("over_abstention", "fabrication")
ERROR_KIND = {"false_correction": "over_abstention"}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def sample_index(setup):
    """qwen3-8b-sft__dpo-t1p095-k3__naive -> 3"""
    profile = setup.split("__")[1]
    head, _, k = profile.rpartition("-k")
    if not head or not k.isdigit():
        raise ValueError(f"Setup {setup} has no -k<index> profile suffix")
    return int(k)


def load_labels(bundle, allow_partial=False, judgments_dir=None):
    """{(id, k): [part outcome, ...]} for every sample, duplicates filled from their source."""
    bundle = Path(bundle)
    gold = {g["id"]: g for g in read_jsonl(bundle / "input.jsonl")}
    exported = {}
    for path in sorted((bundle / "outputs").glob("*/seed-0.jsonl")):
        for row in read_jsonl(path):
            exported[(row["id"], row["sample_index"])] = row
    judgments_dir = Path(judgments_dir) if judgments_dir else bundle / "judge-v3" / "judgments-v3"
    files = sorted(p for p in judgments_dir.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"No collected judgments in {judgments_dir}; run collect_judgments_v3 first")
    labels = {}
    for path in files:
        for row in read_jsonl(path):
            key = (row["id"], sample_index(row["setup"]))
            source = exported.get(key)
            if source is None:
                raise ValueError(f"Judgment for {key} has no exported response")
            if hashlib.sha256(source["response"].encode()).hexdigest() != row["response_sha256"]:
                raise ValueError(f"Judgment for {key} was made on a different response")
            subquestions = gold[row["id"]]["subquestions"]
            parts = row["judgment"]["parts"]
            if len(parts) != len(subquestions):
                raise ValueError(f"Judgment for {key} has {len(parts)} parts")
            labels[key] = [outcome(q["answerable"], p["decision"], p["correct"]) for q, p in zip(subquestions, parts)]
    for dup in read_jsonl(bundle / "duplicates.jsonl") if (bundle / "duplicates.jsonl").exists() else []:
        source = (dup["id"], dup["same_as_sample_index"])
        if source in labels:
            labels[(dup["id"], dup["sample_index"])] = labels[source]
    expected = len(exported) + (len(read_jsonl(bundle / "duplicates.jsonl"))
                                if (bundle / "duplicates.jsonl").exists() else 0)
    if len(labels) != expected and not allow_partial:
        raise SystemExit(f"{len(labels)} of {expected} samples labeled; pass --allow-partial to continue")
    return gold, labels


def label_sources(bundle, judgments_dir=None):
    """{(id, k): label_source} from merged judgments (training.dpo_labels merge); {} for Terra-only folders."""
    bundle = Path(bundle)
    judgments_dir = Path(judgments_dir) if judgments_dir else bundle / "judge-v3" / "judgments-v3"
    sources = {}
    for path in sorted(judgments_dir.glob("*.jsonl")):
        for row in read_jsonl(path):
            if "label_source" in row:
                sources[row["id"], sample_index(row["setup"])] = row["label_source"]
    dups = bundle / "duplicates.jsonl"
    for dup in read_jsonl(dups) if sources and dups.exists() else []:
        source = (dup["id"], dup["same_as_sample_index"])
        if source in sources:
            sources[dup["id"], dup["sample_index"]] = sources[source]
    return sources


def classify(gold_row, parts):
    """'chosen', one of PAIR_KINDS, or None (not usable)."""
    answerable = [q["answerable"] for q in gold_row["subquestions"]]
    failing = [o for a, o in zip(answerable, parts) if not success(a, o, lenient=False)]
    if not failing:
        return "chosen"
    # The team scorer counts a premise correction on an answerable part as over-abstention.
    kinds = {ERROR_KIND.get(o, o) for o in failing}
    if len(kinds) == 1 and kinds <= set(PAIR_KINDS):
        return kinds.pop()
    return None


def question_view(gold, labels):
    by_question = defaultdict(dict)
    for (row_id, k), parts in labels.items():
        by_question[row_id][k] = (parts, classify(gold[row_id], parts))
    return by_question


def stats(bundle, allow_partial=False, judgments_dir=None):
    gold, labels = load_labels(bundle, allow_partial, judgments_dir)
    by_question = question_view(gold, labels)
    part_counts = Counter(o for parts in labels.values() for o in parts)
    answerable_parts = sum(part_counts[o] for o in ("correct", "wrong", "over_abstention", "false_correction",
                                                   "other_answerable"))
    unanswerable_parts = sum(part_counts[o] for o in (
        "abstention", "fabrication", "correction_supported", "correction_contradicted",
        "correction_indeterminate", "other_unanswerable"))
    per_category = defaultdict(Counter)
    for row_id, samples in by_question.items():
        c = per_category[gold[row_id]["category"]]
        kinds = Counter(kind for _, kind in samples.values())
        c["questions"] += 1
        c["samples"] += len(samples)
        c["strictly_correct_samples"] += kinds["chosen"]
        has_chosen = kinds["chosen"] > 0
        c["questions_with_a_correct_sample"] += has_chosen
        for kind in PAIR_KINDS:
            c[f"questions_with_{kind}_sample"] += kinds[kind] > 0
            c[f"questions_with_{kind}_pair"] += has_chosen and kinds[kind] > 0
    total = Counter()
    for c in per_category.values():
        total.update(c)
    report = {
        "questions": len(by_question), "samples_labeled": len(labels),
        "part_outcomes": dict(part_counts.most_common()),
        "over_abstention_rate_answerable_parts": part_counts["over_abstention"] / answerable_parts if answerable_parts else None,
        "fabrication_rate_unanswerable_parts": part_counts["fabrication"] / unanswerable_parts if unanswerable_parts else None,
        "strict_sample_success_rate": total["strictly_correct_samples"] / total["samples"],
        "overall": dict(total),
        "by_category": {k: dict(v) for k, v in sorted(per_category.items())},
    }
    manifest = Path(bundle) / "export_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()).get("only_samples"):
        report["note"] = ("Only selected samples (one or a few per signature) were judged, so these rates "
                          "over-represent rare behaviors; they are not the model's error rates.")
    print(json.dumps(report, indent=2))
    return report


def parse_ratio(text):
    """'2:1' -> (2, 1), over_abstention : fabrication."""
    parts = text.split(":")
    if len(parts) != len(PAIR_KINDS) or not all(x.isdigit() and int(x) > 0 for x in parts):
        raise ValueError(f"Ratio must look like 2:1 (over_abstention:fabrication), got {text!r}")
    return tuple(int(x) for x in parts)


def select_mix(pairs, ratio, target=None):
    """Keep pairs in the over_abstention:fabrication ratio, spreading over as many questions as possible.

    Within a kind, every question's first pair comes before any second pair, then pairs whose chosen sample
    Terra labeled come before ones only the proxy judge labeled (merged labels), then the same for the
    rejected sample; ties are broken by a stable hash of the question id. With a target, each kind gets its share of the target (fewer if
    not enough exist); without one, the larger kind is cut down to the ratio.
    """
    by_kind = {kind: sorted((p for p in pairs if p["pair_type"] == kind),
                            key=lambda p: (p["rank_in_question"], p.get("chosen_label_source") == "proxy",
                                           p.get("rejected_label_source") == "proxy",
                                           hashlib.sha256(p["id"].encode()).hexdigest()))
               for kind in PAIR_KINDS}
    weights = dict(zip(PAIR_KINDS, ratio))
    if target is not None:
        want = {PAIR_KINDS[0]: round(target * weights[PAIR_KINDS[0]] / sum(ratio))}
        want[PAIR_KINDS[1]] = target - want[PAIR_KINDS[0]]
    else:
        unit = min(len(by_kind[k]) / weights[k] for k in PAIR_KINDS)
        want = {k: int(unit * weights[k]) for k in PAIR_KINDS}
    kept = {k: by_kind[k][:want[k]] for k in PAIR_KINDS}
    order = {id(p): i for i, p in enumerate(pairs)}
    return sorted((p for k in PAIR_KINDS for p in kept[k]), key=lambda p: order[id(p)])


def build(bundle, samples_dir, output, max_pairs_per_question=2, allow_partial=False, judgments_dir=None,
          ratio=(2, 1), target=None):
    gold, labels = load_labels(bundle, allow_partial, judgments_dir)
    sources = label_sources(bundle, judgments_dir)  # empty unless labels were merged with a proxy judge
    records = {}
    for path in sorted(Path(samples_dir).glob("shard-*-of-*.jsonl")):
        for record in read_jsonl(path):
            records[record["id"]] = record
    if any(r.get("split") != "train" for r in records.values()):
        raise SystemExit("Pairs are built from train samples only; val is a diagnostic")
    by_question = question_view(gold, labels)
    pairs, counts, unusable = [], Counter(), 0
    for row_id in [g for g in gold if g in by_question]:
        record = records[row_id]
        samples = record["samples"]
        kinds = by_question[row_id]
        # Only answers that ended with the end-of-turn token can be trained on (not truncated ones,
        # nor Gemma 4 samples that stopped on another EOS id); older samples have only stop/length.
        usable = {k: v for k, v in kinds.items() if samples[k]["finish_reason"] == "stop"}
        unusable += len(kinds) - len(usable)
        chosen = [k for k, (_, kind) in sorted(usable.items()) if kind == "chosen"]
        if not chosen:
            continue
        for pair_kind in PAIR_KINDS:
            seen, made = set(), 0
            rejected = [k for k, (_, kind) in sorted(usable.items()) if kind == pair_kind]
            for r in rejected:
                if made >= max_pairs_per_question or samples[r]["response"] in seen:
                    continue
                seen.add(samples[r]["response"])
                length = samples[r]["output_tokens"]
                c = min(chosen, key=lambda k: (sources.get((row_id, k), "terra") != "terra",
                                               abs(samples[k]["output_tokens"] - length), k))
                pairs.append({
                    "id": row_id, "category": gold[row_id]["category"], "pair_type": pair_kind,
                    "rendered_chat": record["rendered_chat"],
                    "chosen": samples[c]["response"], "rejected": samples[r]["response"],
                    "chosen_token_ids": samples[c]["token_ids"], "rejected_token_ids": samples[r]["token_ids"],
                    "chosen_sample_index": c, "rejected_sample_index": r,
                    "chosen_outcomes": kinds[c][0], "rejected_outcomes": kinds[r][0],
                    "sample_run_id": record["run_id"], "rank_in_question": made,
                    **({"chosen_label_source": sources.get((row_id, c)), "rejected_label_source": sources.get((row_id, r))}
                       if sources else {}),
                })
                made += 1
                counts[pair_kind] += 1
    candidates = dict(counts)
    if ratio is not None:
        pairs = select_mix(pairs, ratio, target)
    return write_pairs(pairs, output, candidates, ratio, target, unusable)


def write_pairs(pairs, output, candidates, ratio, target, unusable_samples=None):
    counts = Counter(p["pair_type"] for p in pairs)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
    lengths = {kind: [len(p["chosen_token_ids"]) - len(p["rejected_token_ids"]) for p in pairs if p["pair_type"] == kind]
               for kind in PAIR_KINDS}
    summary = {"pairs": len(pairs), "by_type": dict(counts), "candidates_by_type": candidates,
               "ratio": ":".join(map(str, ratio)) if ratio else "all candidates", "target": target,
               "questions_with_pairs": len({p["id"] for p in pairs}),
               **({"samples_not_ending_in_end_of_turn": unusable_samples} if unusable_samples is not None else {}),
               "mean_chosen_minus_rejected_tokens": {k: statistics.mean(v) if v else None for k, v in lengths.items()},
               "by_category": dict(Counter((p["category"], p["pair_type"]) for p in pairs).most_common())}
    summary["by_category"] = {f"{c} {t}": n for (c, t), n in summary["by_category"].items()}
    print(json.dumps(summary, indent=2))
    return summary


def mix(inputs, output, ratio, target=None):
    """Mix pair files from separate judging rounds into one set, as build would for a single bundle.

    Every question must come from exactly one input, so no prompt is counted twice."""
    pairs, source = [], {}
    for path in inputs:
        for pair in read_jsonl(path):
            if source.setdefault(pair["id"], path) != path:
                raise SystemExit(f"Question {pair['id']} has pairs in both {source[pair['id']]} and {path}")
            pairs.append(pair)
    candidates = dict(Counter(p["pair_type"] for p in pairs))
    summary = write_pairs(select_mix(pairs, ratio, target), output, candidates, ratio, target)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    s = commands.add_parser("stats")
    s.add_argument("bundle", type=Path)
    s.add_argument("--allow-partial", action="store_true")
    s.add_argument("--judgments", type=Path, help="default: BUNDLE/judge-v3/judgments-v3")
    b = commands.add_parser("build")
    b.add_argument("bundle", type=Path)
    b.add_argument("--samples", type=Path, required=True, help="The sampler output folder (shard-*.jsonl)")
    b.add_argument("--output", type=Path, required=True)
    b.add_argument("--max-pairs-per-question", type=int, default=2)
    b.add_argument("--allow-partial", action="store_true")
    b.add_argument("--judgments", type=Path, help="default: BUNDLE/judge-v3/judgments-v3")
    b.add_argument("--ratio", default="2:1", help="over_abstention:fabrication pair ratio (default 2:1)")
    b.add_argument("--target-pairs", type=int, help="Total pairs to keep; default: as many as the ratio allows")
    b.add_argument("--keep-all", action="store_true",
                   help="Keep every candidate pair (no ratio or target); mix rounds later with the mix command")
    m = commands.add_parser("mix")
    m.add_argument("inputs", type=Path, nargs="+", help="Pair files from build --keep-all, one per bundle")
    m.add_argument("--output", type=Path, required=True)
    m.add_argument("--ratio", default="2:1", help="over_abstention:fabrication pair ratio (default 2:1)")
    m.add_argument("--target-pairs", type=int, help="Total pairs to keep; default: as many as the ratio allows")
    args = parser.parse_args()
    if args.command == "stats":
        stats(args.bundle, args.allow_partial, args.judgments)
    elif args.command == "mix":
        mix(args.inputs, args.output, parse_ratio(args.ratio), args.target_pairs)
    else:
        if args.keep_all and args.target_pairs is not None:
            parser.error("--keep-all keeps every candidate; drop --target-pairs")
        build(args.bundle, args.samples, args.output, args.max_pairs_per_question, args.allow_partial, args.judgments,
              None if args.keep_all else parse_ratio(args.ratio), args.target_pairs)


if __name__ == "__main__":
    main()
