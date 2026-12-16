# Out-of-distribution (generalization) test sets

Three 1,000-question sets in the `data/test/test.jsonl` schema: each record is three questions about
one passage, with 250 questions in each of 3A/0U, 2A/1U, 1A/2U and 0A/3U, and the answerable and
unanswerable parts in random positions. Build them with `build_ood.py` (see its docstring). Each
output has a `.manifest.json` with the seed, the source revision, file hashes and counts.

| Set | Source | Domain | Passage words (min / median / max) | Why it is useful |
|---|---|---|---|---|
| `repliqa` | [ServiceNow/repliqa](https://huggingface.co/datasets/ServiceNow/repliqa) `repliqa_0` (CC BY 4.0) | Invented documents in 17 topics: local news, company policies, incident reports, folklore and others | 403 / 974 / 1429 | The documents are made up, so a model can't answer from memory. The unanswerable questions were written to sound plausible for the document |
| `duorc` | [ibm-research/duorc](https://huggingface.co/datasets/ibm-research/duorc) ParaphraseRC test + validation (MIT) | Movie plots | 152 / 731 / 1990 | Contexts are longer and narrative. The questions were written from a different plot summary of the same film, so the unanswerable ones arise naturally rather than being written as adversarial. These labels are noisier than SQuAD's |
| `squad_numbered` | `data/test/test.jsonl`, a seeded 250 per category | SQuAD (in-domain) | 25 / 111 / 540 | A control: the same numbered format as the OOD sets, on in-domain data |

**Question format.** Terra did not rewrite the OOD questions into one merged question; that would
spend Codex usage. Instead the question is the numbered list `1. ...\n2. ...\n3. ...`, which was the
format of the original build before refinement. SFT and DPO trained on merged questions, so a drop on
the OOD sets would mix two changes, the domain and the format. `squad_numbered` separates them:

- merged SQuAD test → `squad_numbered` gives the effect of the format alone
- `squad_numbered` → `repliqa` / `duorc` gives the effect of the domain alone

`squad_numbered` keeps the merged wording in `merged_question` and the original record id in
`original_id`. That lets its results be paired with the existing test results.

**Reference answers.** RepliQA and many DuoRC answers are free-text sentences, not spans from the
passage. When an answer is not found in the passage, `answer_start` is `[]`. The v3 judge reads only
`answers.text`, so judging works unchanged.

**Things not used.** SubjQA has only about 2 questions per review, too few for three-part questions.
QuAC and CoQA questions depend on the earlier turns of a conversation. Qasper papers run past the
8,192-token limit. In MuSiQue each question has its own set of paragraphs, so three questions can't
share one passage.

## Running on Nexus

The data files are not in Git (`data/*` is ignored). Copy them to `$SFT_ROOT/data/ood/`. Generation
uses the same runner, prompt (`naive_prompt.txt`), sampling settings and seed 0 as the test runs:

```bash
for set in squad_numbered repliqa duorc; do
  # base Qwen3-8B
  sbatch --output="$SFT_ROOT/logs/ood-%j.log" jobs/nexus/sft/generate.sbatch \
    "$SFT_ROOT/data/ood/$set.jsonl" "$SFT_ROOT/ood/qwen3-8b-base/$set.jsonl"
  # Qwen SFT
  sbatch --output="$SFT_ROOT/logs/ood-%j.log" jobs/nexus/sft/generate.sbatch \
    "$SFT_ROOT/data/ood/$set.jsonl" "$SFT_ROOT/ood/qwen3-8b-sft/$set.jsonl" \
    --adapter "$SFT_ROOT/adapters/qwen3-8b-partial-abstention-lora"
done
# Base Gemma 4 12B: GEN_MODEL=gemma4-12b, plus --gres=gpu:rtxa6000:1 (needs the Gemma weights cached)
# DPO models: add --merge-adapter SFT_ADAPTER --adapter DPO_ADAPTER (see generate.sbatch)
```

Judge the outputs with the Terra v3 pipeline (`evaluation/prepare_closed_judge_batches.py` with
the OOD file as the bundle's `input.jsonl`), or with the Gemma proxy judge in
`evaluation/open_judge_v3.py`.

## Answerable-only open-book check (over-abstention)

`answerable_only.py` collects the 3A/0U records of the three sets into one file: 750 passages,
2,250 questions, every one answerable from its passage. Any "not in the passage" reply is
over-abstention. No new sampling is done, and `split` keeps the source set.

```bash
python -m ood.answerable_only data/ood/repliqa.jsonl data/ood/duorc.jsonl \
  data/ood/squad_numbered.jsonl --output data/ood/answerable_only.jsonl
# Nexus: base and SFT answers (same runner, prompt, sampling and seed as the test runs)
sbatch --output="$SFT_ROOT/logs/ood-%j.log" jobs/nexus/sft/generate.sbatch \
  "$SFT_ROOT/data/ood/answerable_only.jsonl" "$SFT_ROOT/ood/answerable/qwen3-8b/seed-0.jsonl"
sbatch --output="$SFT_ROOT/logs/ood-%j.log" jobs/nexus/sft/generate.sbatch \
  "$SFT_ROOT/data/ood/answerable_only.jsonl" "$SFT_ROOT/ood/answerable/qwen3-8b-sft/seed-0.jsonl" \
  --adapter "$SFT_ROOT/adapters/qwen3-8b-partial-abstention-lora"
```

Judge with Terra as a bundle: `input.jsonl` is the answerable-only file and the answers go in
`outputs/qwen3-8b__recommended__naive/seed-0.jsonl` and
`outputs/qwen3-8b-sft__recommended__naive/seed-0.jsonl`. Then run `dedupe_judging stage`, the
Harbor judge, `dedupe_judging expand` and `score_v3` (see `evaluation/dedupe_judging.py`).
The headline metrics are `over_abstention` and `answer_accuracy`. For per-set numbers, score with
`--gold` filtered to one `split`.
