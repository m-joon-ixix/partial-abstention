"""Build out-of-distribution partial-abstention sets in the test.jsonl schema.

Each record is three questions about one passage, balanced over 3A/0U, 2A/1U, 1A/2U, 0A/3U, like
data/test/test.jsonl. The OOD sets are not refined by Terra: the question is the numbered
concatenation "1. ...\\n2. ...\\n3. ..." (the pre-refinement format of the original build). To
separate the format shift from the domain shift, `squad-numbered` re-renders a seeded subset of the
in-domain test set in the same numbered format.

Sources (local Parquet files, pinned revisions recorded in the manifest):
  repliqa        ServiceNow/repliqa repliqa_0: invented documents (local news, policies, incident
                 reports, ...), so answers cannot come from pretraining; unanswerable questions are
                 marked "The answer is not found in the document."
  duorc          ibm-research/duorc ParaphraseRC test + validation: movie plots; questions were
                 written from a different plot of the same film, so `no_answer` questions are
                 naturally unanswerable from this plot. Labels are noisier than SQuAD's.
  squad-numbered data/test/test.jsonl, numbered questions instead of the merged one

Examples:
  python -m ood.build_ood repliqa --source repliqa_0.parquet --output data/ood/repliqa.jsonl
  python -m ood.build_ood duorc --source test.parquet --source validation.parquet \
      --output data/ood/duorc.jsonl
  python -m ood.build_ood squad-numbered --source data/test/test.jsonl \
      --output data/ood/squad_numbered.jsonl
Writes OUTPUT and OUTPUT.manifest.json. Never overwrites an existing output.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

CATEGORIES = {3: "3_answerable_0_unanswerable", 2: "2_answerable_1_unanswerable",
              1: "1_answerable_2_unanswerable", 0: "0_answerable_3_unanswerable"}
ABSTENTION = {3: "none", 2: "partial", 1: "partial", 0: "full"}
REVISIONS = {"repliqa": ("ServiceNow/repliqa", "bc880adc948fd3a70d5f8b2b3a1d1ee90d820dbd"),
             "duorc": ("ibm-research/duorc", "2de12436b8945030c283bf4af83925d60efe10c6")}
REPLIQA_UNANSWERABLE = "The answer is not found in the document."


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalized(text):
    return re.sub(r"\s+", " ", text).strip().casefold()


def numbered(questions):
    return "\n".join(f"{i}. {q}" for i, q in enumerate(questions, 1))


def spans(context, answers):
    starts = [context.find(a) for a in answers]
    return {"text": list(answers), "answer_start": starts} if all(s >= 0 for s in starts) else \
        {"text": list(answers), "answer_start": []}


def clean_questions(items):
    """Drop repeated questions in a passage; drop all copies when their labels disagree."""
    by_text = defaultdict(list)
    for item in items:
        by_text[normalized(item["question"])].append(item)
    kept = []
    for copies in by_text.values():
        if len({c["answerable"] for c in copies}) == 1:
            kept.append(copies[0])
    return sorted(kept, key=lambda item: item["source_id"])


def load_repliqa(paths):
    import pandas as pd
    df = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    docs = {}
    for doc_id, d in df.groupby("document_id", sort=True):
        items = []
        for row in d.itertuples():
            unans = row.answer.strip() == REPLIQA_UNANSWERABLE
            items.append({"source_id": row.question_id, "question": row.question.strip(),
                          "answerable": not unans, "answers": [] if unans else [row.answer.strip()]})
        docs[doc_id] = {"title": d.document_topic.iloc[0], "context": d.document_extracted.iloc[0].strip(),
                        "source_split": "repliqa_0", "items": clean_questions(items)}
    return docs


def load_duorc(paths):
    import pandas as pd
    frames = []
    for p in paths:
        frame = pd.read_parquet(p)
        frame["source_split"] = "validation" if "validation" in Path(p).name else "test"
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    docs = {}
    for plot_id, d in df.groupby("plot_id", sort=True):
        if d["plot"].nunique() != 1 or d.source_split.nunique() != 1:
            raise ValueError(f"Plot {plot_id} has several texts or splits")
        items = []
        for row in d.itertuples():
            answers = [a.strip() for a in row.answers if a.strip()]
            if not row.no_answer and not answers:
                continue  # labelled answerable without a reference answer
            items.append({"source_id": row.question_id, "question": row.question.strip(),
                          "answerable": not row.no_answer, "answers": [] if row.no_answer else answers})
        docs[plot_id] = {"title": d.title.iloc[0], "context": d["plot"].iloc[0].strip(),
                         "source_split": d.source_split.iloc[0], "items": clean_questions(items)}
    return docs


def assign(docs, per_category, seed, min_words, max_words):
    """One triple per passage; fill the scarcest category first so every category reaches the target."""
    rng = random.Random(seed)
    eligible = {doc_id: doc for doc_id, doc in docs.items()
                if min_words <= len(doc["context"].split()) <= max_words}
    order = sorted(eligible)
    rng.shuffle(order)
    used, picked, shortfall = set(), {}, {}
    counts = {k: sum(1 for d in eligible.values() if sum(i["answerable"] for i in d["items"]) >= k
                     and sum(not i["answerable"] for i in d["items"]) >= 3 - k) for k in CATEGORIES}
    for k in sorted(CATEGORIES, key=lambda k: counts[k]):
        picked[k] = []
        for doc_id in order:
            if len(picked[k]) == per_category:
                break
            doc = eligible[doc_id]
            ans = [i for i in doc["items"] if i["answerable"]]
            una = [i for i in doc["items"] if not i["answerable"]]
            if doc_id in used or len(ans) < k or len(una) < 3 - k:
                continue
            parts = rng.sample(ans, k) + rng.sample(una, 3 - k)
            rng.shuffle(parts)
            used.add(doc_id)
            picked[k].append((doc_id, parts))
        if len(picked[k]) < per_category:
            shortfall[CATEGORIES[k]] = len(picked[k])
    if shortfall:
        raise SystemExit(f"Not enough passages for {per_category} per category: {shortfall}. "
                         "Lower --per-category.")
    stats = {"passages": len(docs), "passages_within_word_limits": len(eligible),
             "eligible_passages_per_category": {CATEGORIES[k]: counts[k] for k in CATEGORIES}}
    return picked, stats


def record(name, doc_id, doc, parts):
    repo, revision = REVISIONS[name]
    k = sum(p["answerable"] for p in parts)
    return {
        "id": f"ood-{name}-" + digest(":".join(p["source_id"] for p in parts))[:24],
        "split": f"ood-{name}", "source_dataset": repo, "source_revision": revision,
        "source_split": doc["source_split"], "source_document_id": doc_id, "title": doc["title"],
        "context_id": digest(doc["context"]), "context": doc["context"],
        "question": numbered([p["question"] for p in parts]), "question_format": "numbered_concatenation",
        "category": CATEGORIES[k], "num_answerable": k, "num_unanswerable": 3 - k,
        "abstention_type": ABSTENTION[k], "answerability_mask": [p["answerable"] for p in parts],
        "subquestions": [{"source_id": p["source_id"], "question": p["question"], "answerable": p["answerable"],
                          "answers": spans(doc["context"], p["answers"]) if p["answerable"]
                          else {"text": [], "answer_start": []}} for p in parts],
    }


def squad_numbered(path, per_category, seed):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.Random(seed)
    out = []
    for category in CATEGORIES.values():
        group = sorted((r for r in rows if r["category"] == category), key=lambda r: r["id"])
        for r in sorted(rng.sample(group, per_category), key=lambda r: r["id"]):
            r = dict(r, id=r["id"].replace("partabs-v0-", "ood-squadnum-", 1), split="ood-squad-numbered",
                     original_id=r["id"], merged_question=r["question"],
                     question=numbered([p["question"] for p in r["subquestions"]]),
                     question_format="numbered_concatenation")
            out.append(r)
    return out, {"source_records": len(rows)}


def validate(records):
    ids, contexts = set(), set()
    for r in records:
        if r["id"] in ids:
            raise ValueError(f"Duplicate id {r['id']}")
        ids.add(r["id"])
        if not r["split"].startswith("ood-squad") and r["context_id"] in contexts:
            raise ValueError(f"Passage reused: {r['id']}")
        contexts.add(r["context_id"])
        parts = r["subquestions"]
        if len(parts) != 3 or [p["answerable"] for p in parts] != r["answerability_mask"]:
            raise ValueError(f"Bad parts: {r['id']}")
        if sum(r["answerability_mask"]) != r["num_answerable"] or r["category"] != CATEGORIES[r["num_answerable"]]:
            raise ValueError(f"Bad category: {r['id']}")
        if len({normalized(p["question"]) for p in parts}) != 3:
            raise ValueError(f"Repeated question: {r['id']}")
        for p in parts:
            if p["answerable"] != bool(p["answers"]["text"]):
                raise ValueError(f"Answer/label mismatch: {r['id']}")
            for text, start in zip(p["answers"]["text"], p["answers"]["answer_start"]):
                if r["context"][start:start + len(text)] != text:
                    raise ValueError(f"Bad answer offset: {r['id']}")
        if r["question"] != numbered([p["question"] for p in parts]):
            raise ValueError(f"Question is not the numbered parts: {r['id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["repliqa", "duorc", "squad-numbered"])
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-category", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-words", type=int, default=150,
                        help="Skip passages shorter than this (DuoRC has a few one-line plots)")
    parser.add_argument("--max-words", type=int, default=2000,
                        help="Skip passages longer than this (keeps prompts well under the 8192-token limit)")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} exists; not overwriting")

    if args.dataset == "squad-numbered":
        records, stats = squad_numbered(args.source[0], args.per_category, args.seed)
    else:
        docs = (load_repliqa if args.dataset == "repliqa" else load_duorc)(args.source)
        picked, stats = assign(docs, args.per_category, args.seed, args.min_words, args.max_words)
        records = [record(args.dataset, doc_id, docs[doc_id], parts)
                   for k in sorted(picked, reverse=True) for doc_id, parts in picked[k]]
    validate(records)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "x", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    words = sorted(len(r["context"].split()) for r in records)
    manifest = {
        "dataset": args.dataset, "builder": "ood/build_ood.py", "seed": args.seed,
        "per_category": args.per_category, "min_words": args.min_words, "max_words": args.max_words,
        "source": REVISIONS.get(args.dataset, ("data/test/test.jsonl", None)),
        "source_files": {p.name: file_sha256(p) for p in args.source},
        "output_sha256": file_sha256(args.output), "records": len(records),
        "categories": dict(Counter(r["category"] for r in records)),
        "positions": dict(Counter("".join("A" if a else "U" for a in r["answerability_mask"]) for r in records)),
        "answers_with_offsets": sum(bool(p["answers"]["answer_start"]) for r in records
                                    for p in r["subquestions"] if p["answerable"]),
        "answerable_parts": sum(r["num_answerable"] for r in records),
        "context_words": {"min": words[0], "median": words[len(words) // 2], "max": words[-1]},
        **stats,
    }
    Path(f"{args.output}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
