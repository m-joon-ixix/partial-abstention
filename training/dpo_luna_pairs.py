"""Turn the Luna DPO pairs (text) into the pairs file training/dpo_lora.py trains on (token ids).

Source: the `dpo` split of `llm-partial-abstention-723/post-train`. `x` is the naive prompt,
`y_chosen` the SFT reference and `y_rejected` a Luna answer written to contain one assigned error.
Unlike the on-policy pairs (training/dpo_pairs.py), these answers were not sampled from the model,
so they are tokenized here exactly as SFT tokenized its targets (training/sft_lora.py `encode`):

    prompt  = tokenizer.apply_chat_template([{"role": "user", "content": x}], add_generation_prompt=True,
                                            enable_thinking=False)        -> stored as rendered_chat
    answer  = tokenizer(y, add_special_tokens=False).input_ids + [<|im_end|>]

The per-row assignments (failure_mode, target_subquestion_index) exist only in post-train revision
bc6c2f76; the pairs are read from fb0b0294 and checked to be identical. Each pair's `pair_type` is
its assigned mode, named like the on-policy pairs where they match (unsupported_answer ->
fabrication), so dpo_lora.py logs statistics per type.

    # 3,000 pairs mixed 2:1 like the on-policy set (2,000 over-abstention, 1,000 fabrication):
    python -m training.dpo_luna_pairs --mix over_abstention=2000,fabrication=1000 --output PAIRS.jsonl
    # Every pair:
    python -m training.dpo_luna_pairs --output PAIRS.jsonl
    # Every over-abstention and wrong-answer pair, half the fabrication pairs, and the rejected
    # answers' "the passage" written as "the context" (SFT's wording):
    python -m training.dpo_luna_pairs --mix over_abstention=all,wrong_answer=all,fabrication=1750 \
      --rejected-passage-to-context --output PAIRS.jsonl

--rejected-passage-to-context exists because Luna's rejected answers say "the passage" (79% of
them) where SFT and the preferred answers say "the context" (0.1% say "passage"), so wording alone
separates the two sides. It rewrites "the passage"/"The passage" in rejected answers only, never
"the passage of ..." (the noun for passing something), and leaves a pair unchanged when its
context itself contains "the passage". Pairs whose two answers become identical (they differed
only in that word) are dropped.

Writes PAIRS.jsonl and PAIRS.summary.json. Rows are sampled with a fixed seed, at most one pair per
question (the source has exactly one), and kept in source order.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

POST_TRAIN = "llm-partial-abstention-723/post-train"
PAIRS_REVISION = "fb0b029445e36fb0f79a07db9c75079f777cb7b5"
ASSIGNED_REVISION = "bc6c2f7696958b77fb5ec9a5190011c6d9a1fa7b"
MAIN = "llm-partial-abstention-723/llm-partial-abstention"
MAIN_REVISION = "1de2222bda4ccb3cb06cfc014d0fcb074f5ca705"
TRAIN_SHA256 = "388f316ff55a603f2bd72a309eef8797f0da72a6461a541c78e7d094387445b6"
PASSAGE = re.compile(r"\b([Tt])he passage\b(?! of\b)")
PAIR_TYPES = {"over_abstention": "over_abstention", "unsupported_answer": "fabrication", "wrong_answer": "wrong_answer"}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download(repo, filename, revision):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, filename, repo_type="dataset", revision=revision)


def load_rows(pairs_path, assigned_path, train_path, prompt_path):
    """Pairs joined to their train rows and assignments; raises on any mismatch."""
    if sha256(train_path) != TRAIN_SHA256:
        raise ValueError(f"{train_path}: not the pinned train split")
    pairs, assigned, gold = read_jsonl(pairs_path), read_jsonl(assigned_path), read_jsonl(train_path)
    if not len(pairs) == len(assigned) == len(gold):
        raise ValueError(f"Row counts differ: pairs {len(pairs)}, assignments {len(assigned)}, train {len(gold)}")
    template = Path(prompt_path).read_text()
    rows = []
    for i, (p, a, g) in enumerate(zip(pairs, assigned, gold)):
        if (p["x"], p["y_chosen"], p["y_rejected"]) != (a["x"], a["y_chosen"], a["y_rejected"]):
            raise ValueError(f"Row {i}: pair differs between the pairs and assignments revisions")
        if p["x"] != template.format(context=g["context"], question=g["question"]):
            raise ValueError(f"Row {i} ({g['id']}): prompt does not match the train row")
        if a["failure_mode"] not in PAIR_TYPES:
            raise ValueError(f"Row {i}: unknown failure_mode {a['failure_mode']!r}")
        rows.append({"row": i, "id": g["id"], "category": g["category"], "x": p["x"],
                     "chosen": p["y_chosen"], "rejected": p["y_rejected"],
                     "pair_type": PAIR_TYPES[a["failure_mode"]], "failure_mode": a["failure_mode"],
                     "target_subquestion_index": a["target_subquestion_index"]})
    return rows


def select(rows, mix, seed):
    """mix: {pair_type: count or "all"} or None for all rows. Drops pairs whose two answers are identical."""
    usable = [r for r in rows if r["chosen"].strip() != r["rejected"].strip()]
    if mix is None:
        return usable, len(rows) - len(usable)
    unknown = set(mix) - set(PAIR_TYPES.values())
    if unknown:
        raise ValueError(f"Unknown pair types in --mix: {sorted(unknown)}")
    rng = random.Random(seed)
    chosen = []
    for kind, count in mix.items():
        pool = [r for r in usable if r["pair_type"] == kind]
        if count == "all":
            chosen += pool
            continue
        if count > len(pool):
            raise ValueError(f"--mix asks for {count} {kind} pairs; only {len(pool)} exist")
        chosen += rng.sample(pool, count)
    return sorted(chosen, key=lambda r: r["row"]), len(rows) - len(usable)


def passage_to_context(rows):
    """Rejected answers' "the passage" -> "the context".

    Returns (rows, rejected answers changed, pairs dropped because both answers became identical)."""
    out, changed, dropped = [], 0, 0
    for r in rows:
        if PASSAGE.search(r["rejected"]) and not re.search(r"\bthe passage\b", r["x"], re.I):
            r = dict(r, rejected=PASSAGE.sub(lambda m: m.group(1) + "he context", r["rejected"]))
            changed += 1
            if r["rejected"].strip() == r["chosen"].strip():
                dropped += 1
                continue
        out.append(r)
    return out, changed, dropped


def encode(rows, tokenizer, end_of_turn, max_length, chat_template_kwargs):
    eot = tokenizer(end_of_turn, add_special_tokens=False).input_ids
    if len(eot) != 1:
        raise ValueError(f"End-of-turn token {end_of_turn!r} is not a single token")
    out = []
    for r in rows:
        chat = tokenizer.apply_chat_template([{"role": "user", "content": r["x"]}], tokenize=False,
                                             add_generation_prompt=True, **chat_template_kwargs)
        prompt_len = len(tokenizer(chat, add_special_tokens=False).input_ids)
        pair = {k: r[k] for k in ("id", "category", "pair_type", "failure_mode", "target_subquestion_index")}
        pair["rendered_chat"] = chat
        for side in ("chosen", "rejected"):
            ids = tokenizer(r[side], add_special_tokens=False).input_ids + eot
            if prompt_len + len(ids) > max_length:
                raise ValueError(f"{r['id']} {side}: {prompt_len + len(ids)} tokens > max_length {max_length}")
            pair[side] = r[side]
            pair[f"{side}_token_ids"] = ids
        if pair["chosen_token_ids"] == pair["rejected_token_ids"]:
            raise ValueError(f"{r['id']}: chosen and rejected tokenize identically")
        pair["source_row"] = r["row"]
        out.append(pair)
    return out


def parse_mix(text):
    if not text:
        return None
    mix = {}
    for item in text.split(","):
        kind, _, count = item.partition("=")
        mix[kind.strip()] = "all" if count.strip() == "all" else int(count)
    return mix


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "dpo_lora_qwen3_8b_luna.json",
                        help="DPO config: model, end_of_turn and max_length come from it")
    parser.add_argument("--mix", help="e.g. over_abstention=2000,fabrication=1000 (default: every pair)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rejected-passage-to-context", action="store_true",
                        help='write "the passage" as "the context" in rejected answers (see above)')
    parser.add_argument("--pairs-file", type=Path, help="local dpo.jsonl @ fb0b0294 (default: download)")
    parser.add_argument("--assignments-file", type=Path, help="local dpo.jsonl @ bc6c2f76 (default: download)")
    parser.add_argument("--train-file", type=Path, help="local train.jsonl (default: download)")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    spec = config["model"]
    pairs_path = args.pairs_file or download(POST_TRAIN, "data/dpo.jsonl", PAIRS_REVISION)
    assigned_path = args.assignments_file or download(POST_TRAIN, "data/dpo.jsonl", ASSIGNED_REVISION)
    train_path = args.train_file or download(MAIN, "data/train.jsonl", MAIN_REVISION)
    prompt_path = ROOT / "prompts" / "evaluation" / "naive_prompt.txt"
    rows = load_rows(pairs_path, assigned_path, train_path, prompt_path)
    picked, identical = select(rows, parse_mix(args.mix), args.seed)
    rewritten = None
    if args.rejected_passage_to_context:
        picked, changed, same = passage_to_context(picked)
        rewritten = {"rejected_changed": changed, "dropped_identical_after_rewrite": same}

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(spec["model_id"], revision=spec["revision"])
    pairs = encode(picked, tokenizer, spec["end_of_turn"], config["data"]["max_length"],
                   spec.get("chat_template_kwargs", {}))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
    lengths = {s: [len(p[f"{s}_token_ids"]) for p in pairs] for s in ("chosen", "rejected")}
    summary = {
        "pairs": len(pairs), "output_sha256": sha256(args.output), "mix": parse_mix(args.mix), "seed": args.seed,
        "by_type": dict(Counter(p["pair_type"] for p in pairs)),
        "by_category_and_type": {f"{c} {t}": n for (c, t), n in sorted(Counter(
            (p["category"], p["pair_type"]) for p in pairs).items())},
        "dropped_identical_text": identical,
        "rejected_passage_to_context": rewritten,
        "rejected_with_passage": sum("passage" in p["rejected"].lower() for p in pairs),
        "chosen_with_passage": sum("passage" in p["chosen"].lower() for p in pairs),
        "mean_tokens": {s: sum(v) / len(v) for s, v in lengths.items()},
        "mean_chosen_minus_rejected_tokens": sum(a - b for a, b in zip(lengths["chosen"], lengths["rejected"])) / len(pairs),
        "sources": {"pairs": {"repo": POST_TRAIN, "revision": PAIRS_REVISION, "file": "data/dpo.jsonl",
                              "sha256": sha256(pairs_path)},
                    "assignments": {"repo": POST_TRAIN, "revision": ASSIGNED_REVISION, "sha256": sha256(assigned_path)},
                    "train": {"repo": MAIN, "revision": MAIN_REVISION, "sha256": TRAIN_SHA256}},
        "tokenizer": {"model_id": spec["model_id"], "revision": spec["revision"]},
    }
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("pairs", "by_type", "dropped_identical_text", "rejected_passage_to_context",
                                              "rejected_with_passage", "mean_tokens",
                                              "mean_chosen_minus_rejected_tokens")}, indent=2))


if __name__ == "__main__":
    main()
