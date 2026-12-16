# DPO pairs from SFT references

Each pair uses the original learner prompt and the saved SFT response as
`chosen`. Luna receives the original SFT reference prompt, including its style
guidance, labeled subquestions, and available gold answers, plus one exception
for the selected subquestion. The saved chosen response stays out of the
teacher prompt. Pass `--include-passage` to append the source text. By default,
the source text is omitted, as it was for SFT reference generation. Luna writes
a complete `rejected` response. The other two subanswers should retain the
reference's facts and answer-or-abstain decisions.

## Reproduce the published training run

The published `dpo` split used the [DPO generator](../data_prep/dpo_rejected.py),
the [targeted error prompt](../prompts/dpo_rejected.txt), and the
[SFT model configuration](../configs/sft_references.json) for GPT-6 Luna at
medium reasoning effort. The generator uses the
[SFT Docker Compose worker](../data_prep/sft-compose.yaml).

This assumes the 14 training shards are in `outputs/sft/shards/` (see
[SFT reference generation](sft_references.md)).
With `huggingface_hub` installed, run the following from the repository root.
It joins the pinned published SFT responses to the source rows, checks prompt
alignment, and assigns targets to the full training pool with seed 0 before
splitting the resulting plan across the original shard boundaries.

```bash
python3 - <<'PYTHON'
from collections import Counter, defaultdict
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from data_prep.dpo_rejected import (
    DEFAULT_MIX, INSTRUCTIONS, LEARNER_PROMPT, make_plan, write_new,
)
from data_prep.sft_references import BUNDLED_SHARDS, SHARD_MANIFEST, labeled_subquestions, split_rows

manifest = json.loads(SHARD_MANIFEST.read_text())
sft = Path(hf_hub_download(
    "llm-partial-abstention-723/post-train", "data/sft.jsonl",
    repo_type="dataset", revision="fb0b029445e36fb0f79a07db9c75079f777cb7b5",
))
learner = LEARNER_PROMPT.read_text(encoding="utf-8")
pool = {}
shard_for = {}
with sft.open(encoding="utf-8") as references:
    for shard in manifest["shards"]:
        source = BUNDLED_SHARDS / shard["file"]
        for row in split_rows(source, "train"):
            reference = json.loads(next(references))
            expected_prompt = learner.format(context=row["context"], question=row["question"])
            if reference["x"] != expected_prompt or row["id"] in pool:
                raise ValueError(f"Source and SFT reference do not align for {row['id']}.")
            pool[row["id"]] = row, labeled_subquestions(row), reference["y"]
            shard_for[row["id"]] = source.parent.name
    if next(references, None) is not None or len(pool) != manifest["examples"]:
        raise ValueError("The source and SFT reference counts differ.")

plan = make_plan(pool, len(pool), DEFAULT_MIX, seed=0, include_passage=True)
shards = defaultdict(list)
for case in plan["cases"]:
    shards[shard_for[case["id"]]].append(case)
for name, cases in sorted(shards.items()):
    counts = Counter(case["failure_mode"] for case in cases)
    quotas = {mode: counts[mode] for mode in INSTRUCTIONS}
    path = Path("outputs/dpo/train-shards") / name / "plan.json"
    write_new(path, [json.dumps({**plan, "quotas": quotas, "cases": cases}, ensure_ascii=False) + "\n"])
PYTHON
```

After following the [Codex login and Docker setup](sft_references.md), run one
shard at a time. Repeat for each shard using its own plan and output directory.

```bash
python3 -m data_prep.dpo_rejected run \
  --plan outputs/dpo/train-shards/shard-01/plan.json \
  --output-dir outputs/dpo/train-shards/shard-01/generation \
  --workers 8
```

Each output directory contains `candidates.jsonl` with the generated rejected
responses. The seed reproduces target assignments and request text. Model
sampling can produce different wording across runs.

## Plan and preview offline

From the repository root, point the planner to completed training references.
Repeat `--source` and `--references` in matching order to allocate quotas across
multiple shards. Choose a count smaller than the input pool to leave replacements
available after review.

```bash
python3 -m data_prep.dpo_rejected plan \
  --source outputs/sft/shards/shard-05/shard.jsonl \
  --references outputs/sft/shards/shard-05/references.jsonl \
  --count 20 --output outputs/dpo/pilot/plan.json

python3 -m data_prep.dpo_rejected preview \
  --plan outputs/dpo/pilot/plan.json --failure-mode over_abstention
```

The other preview modes are `unsupported_answer` and `wrong_answer`. Use
`--index` to view another case within a mode. The plan freezes the exact prompts
used for generation and assigns at most one failure mode per training ID.
Create a new plan to use a revised prompt template or toggle `--include-passage`.
The default mix is 60% over-abstention, 25% unsupported answers, and 15% wrong
answers. Use `--mix` to vary those three percentages in that order and `--seed`
to vary the assignment. Over-abstention sampling gives highest priority to
questions with only one answerable part. The planner varies the target position
within each mode and keeps unused eligible rows as reserves.

Use `--split val` with the source validation rows and their saved SFT
references to plan validation pairs. `--mode-counts` accepts exact counts in
the same order as `--mix` when answerability limits the percentage targets.

## Generate after reviewing the prompts

`run` uses the same Docker and Codex CLI setup and model configuration as
[SFT reference generation](sft_references.md). Keep the plan outside the generation
directory so the same plan can also be previewed or exported from the host.

```bash
python3 -m data_prep.dpo_rejected run \
  --plan outputs/dpo/pilot/plan.json --output-dir outputs/dpo/pilot/generation
```

`--workers` sets the number of simultaneous calls. Concurrent calls use the SFT
login freshness checks. The worker refreshes `candidates.jsonl` as the run
progresses, with a final snapshot when it finishes. Each row already contains
both `chosen` and `rejected`, plus the learner prompt and failure metadata.

For the full training set, the plans under `outputs/dpo/train-shards` keep the
original 14 SFT shard boundaries. The 60/25/15 mix is allocated across the full
split because some shards have more than 250 fully unanswerable examples. Each
shard writes its combined JSONL to its own `generation/candidates.jsonl`.

Review `generation/candidates.jsonl` against the corresponding plan case.
Verify that the chosen response is grounded and complete and that the target
has the assigned failure. Compare the other two subanswers one at a time with
the chosen response. Preserve each answer-or-abstain decision, the requested
details, and any material qualifiers or relationships. Paraphrases can pass.
Changing a stated cause into a timing claim changes the meaning, for example.
Format and duplicate-response checks run automatically.
Record each semantic decision in `generation/reviews.jsonl`, using the ID and
`rejected_sha256` from the candidate row.

```json
{"id":"example-id","rejected_sha256":"<copy from the candidate row>","accepted":true}
```

Use `false` for a failed candidate. Rerunning the same command fills review
rejections from the reserves in the corresponding failure mode. Unreviewed
candidates count toward the generation quota while they await review. Completed
generations are checkpointed by ID.

When the accepted counts reach all three quotas, export the training JSONL.

```bash
python3 -m data_prep.dpo_rejected export \
  --plan outputs/dpo/pilot/plan.json --output-dir outputs/dpo/pilot/generation \
  --output outputs/dpo/pilot/pairs.jsonl
```

Each exported row has `id`, `prompt`, `chosen`, and `rejected`.
