# Dataset preparation

Download the ready-to-use dataset from
[`m-joon-ixix/llm-partial-abstention`](https://huggingface.co/datasets/m-joon-ixix/llm-partial-abstention)
on Hugging Face. It contains 14,000 train, 3,000 val, and 3,000 test records, plus
the unchanged historical 100-record `prelim` split:

```python
from datasets import load_dataset

train = load_dataset("m-joon-ixix/llm-partial-abstention", split="train")
val = load_dataset("m-joon-ixix/llm-partial-abstention", split="val")
test = load_dataset("m-joon-ixix/llm-partial-abstention", split="test")
```

All four splits use the default configuration. `prelim` can overlap the main
release and is not an independent held-out evaluation set. The Hub dataset card
documents the schema, construction, license, and review status. Raw SQuAD, full
dataset exports, inspection samples, caches, and run logs belong outside the Git
checkout. The repository ships no data; the scripts expect it to be in place.

## Environment

Dataset tools use the `part-abs` Conda environment (Python 3.15.2). On a workstation:

```bash
conda env create -f environment.yml
conda activate part-abs
```

On Unity, create the environment through the Slurm setup below. Dataset
dependencies are in `requirements-data.txt`. The separate Nexus inference
environment uses `requirements.txt` and `jobs/nexus/setup.sh`.

## Unity workflow

Choose your persistent Unity `/work` project directory:

```bash
export PART_ABS_ROOT=/work/YOUR_GROUP/YOUR_USER/LLM-partial-abstention
mkdir -p "$PART_ABS_ROOT/logs"
sbatch --output="$PART_ABS_ROOT/logs/setup-%j.out" jobs/unity/setup.sbatch
```

Setup creates `$PART_ABS_ROOT/envs/part-abs`, installs the dataset dependencies,
and downloads both SQuAD 2.0 splits to `$PART_ABS_ROOT/data/squad_v2`. The source
repository is public/ungated; no Hugging Face token is required. The downloader
pins the dataset revision, retains original Parquet files/card, checks source
annotations, and writes a provenance manifest. CPU-only processing stays in Slurm.

After setup completes:

```bash
sbatch --output="$PART_ABS_ROOT/logs/build-%j.out" jobs/unity/build.sbatch
```

This constructs unrefined triples with one exact source passage per example,
balanced 3A/0U, 2A/1U, 1A/2U, and 0A/3U classes. Source training articles supply
train; source validation articles supply val/test. Article, passage, and source
question IDs do not cross output splits. Downsampling gives the exact 80/10/10
ratio: 18,496 train, 2,312 val, and 2,312 test examples.

To construct a new 100-example Terra-refined sample:

```bash
sbatch --output="$PART_ABS_ROOT/logs/refine-%j.out" jobs/unity/refine.sbatch
```

The job samples 25 examples per class with distinct passages, uses the shared
refinement prompt at medium effort, and writes complete records to
`$PART_ABS_ROOT/data/partial_abstention_terra_100/dataset.json`. Completed matching
Codex runs are reused. `--export-only` exports existing completed runs without
model calls. Optional source-review notes and generation details stay in the
external run manifest rather than public records.

The public JSON omits `question_format`, `refined`, `sample_id`,
`refinement_review_status`, `refinement`, and `original_question`. Refinement
preserves all three requests and their order; labels and gold spans are inherited,
so human semantic/label review is still needed. False/unsupported premises are
preserved rather than repaired. The refiner does not receive the passage or gold
information. It does not create free-form preferred responses or DPO pairs.

## Full-corpus refinement

```bash
sbatch --output="$PART_ABS_ROOT/logs/refine-corpus-%j.out" jobs/unity/refine_corpus.sbatch
```

This preserves the original `partial_abstention_v0/train.jsonl` and writes seven
contiguous, near-equal `train-shard1.jsonl` through `train-shard7.jsonl` files beside
it. Concatenating the shards reproduces the original byte for byte. Shards contain
2,642–2,643 examples each; val and test retain 2,312 examples each. Sharding does
not change the existing train/val/test assignments.

To finish evaluation and defer train4–train7, append `--stop-after-file test.jsonl`
to the corpus `sbatch` command. This option persists through continuation jobs.
The runner exits successfully with status `stopped_after_file` after test finishes;
the next scheduled Slack report is the final report for this run. Saved training
and evaluation outputs remain available for a later run without the stop option.

To stop at an exact total across all splits, append `--stop-at-total 20000` instead.
The count includes already saved and reused refinements. The runner checks this
limit before processing another record, persists it through Slurm continuations,
and exits successfully as `stopped_at_total`, retaining a partial shard when
needed. The next Slack report is the final report for this run. In the evaluation-
first order, 20,000 records leaves 478 records in train6 and all of train7.

All nine files are refined sequentially in the order train1–train3, val, test,
then train4–train7, with the same Terra/medium prompt and
isolated subscription-backed backend. Compatible saved Terra generations from
the earlier pilots are reused by prompt hash. Results are written under
`$PART_ABS_ROOT/data/partial_abstention_terra_full/`, with the same nine filenames
and the same clean public record schema as the 100-example sample. A `.partial`
file is a checkpoint, not a completed split or shard. Source questions, context,
labels, and answer spans are validated and preserved. Semantic review remains
pending human review.

`run_manifest.json` tracks progress; `request_usage.jsonl` retains per-request
token counts. Malformed question formats get up to three attempts before the run
stops for inspection. Each job checkpoints after 3h45m and submits
a sequential continuation, releasing its CPU allocation between jobs. A recognized
quota error stops requests immediately and schedules a continuation after the
reported reset, or after 5h2m if the CLI supplies no machine-readable reset time.
Weekly limits can therefore require several waits. Other generation or formatting
errors stop the run for inspection, except temporary model-capacity, server, or
transport failures: those schedule a retry after 5 minutes, backing off to a
maximum of 30 minutes for repeated failures on the same record. Terra/medium is
retained throughout. Slack reports show the failure reason and scheduled retry.
The batch runner also sends immediate Slack error alerts through `--notify-errors`,
including saved progress, the reason, and the planned EDT retry time. Permanent
errors explicitly report that no retry is scheduled. A notification failure does
not prevent saving progress or scheduling the refinement continuation.
Resubmitting the same script resumes saved
records without generating them again; concurrent writers are rejected. No API-key
billing or automatic publishing is enabled.

To shard and validate without making model requests, add `--prepare-only` to the
same `sbatch` command. Cancel an active or pending continuation with `scancel JOBID`.

Completed records and request accounting are flushed after each response; the
runner also synchronizes them to persistent storage. A partial final JSONL line
from an interrupted write is repaired on resume. Jobs permit Slurm requeue; an
administratively cancelled job can be resumed by submitting the same script.

To start the separately scheduled Slack progress reports:

```bash
"$PART_ABS_ROOT/envs/part-abs/bin/python" -m utils.refinement_progress \
    --output-dir "$PART_ABS_ROOT/data/partial_abstention_terra_full" --schedule-only
```

Reports use `utils.slack` and the Git-ignored `configs/secret.yml`. They are queued
for 03:00, 06:00, 09:00, 12:00, 15:00, 18:00, 21:00, and 00:00 in fixed EDT
(UTC−4), independently of generation or quota waits. Slurm can delay delivery if
resources are unavailable. Each report lists completed/total records and changes
since the previous successful report for train1–train7, val, and test. Completed
counts include reused refinements. `slack_reports.json` stores the next job ID and
schedule; no webhook credentials appear there. Reports stop after a final report
once all records are completed. To stop earlier, create `STOP_SLACK_REPORTS` in
the output directory and cancel the next reporting job with `scancel JOBID`.

Request pacing is controlled by the external output directory's `pacing.json`.
It specifies separate request-start intervals for the remaining current usage
window and subsequent fresh windows, with a switch timestamp at the estimated
reset. This file is reread while waiting, so later pace adjustments do not require
restarting the job. `pacing_state.json` preserves the last request start across
requeues. Every new call, including format retries, is paced; reused results do
not consume a request slot. The interval includes generation time. A request that
would exceed the job's time budget is deferred to a continuation.

`python -m data_prep.pacing --help` describes calibration from an observed usage
percentage and elapsed window time. Run calibration through Slurm because it
reads historical request metadata. Targets are estimates: caching, other account
activity, and model consumption can change the actual exhaustion time. Existing
subscription/credit settings are retained.

## Redistributed 20K dataset

The completed 20,000-record refinement is redistributed under
`$PART_ABS_ROOT/data/partial_abstention_20k/` into unsharded `train.jsonl` (14,000),
`val.jsonl` (3,000), and `test.jsonl` (3,000). `examples_5.json` contains five
seeded random complete records for manual inspection. `manifest.json` records
input/output hashes, seed, class distributions, original split counts, and
validation results. Only the record's `split` field changes; `source_split`
continues to identify the original SQuAD split.

Existing val/test records remain in their evaluation splits. Seeded subsets of
whole training articles supply 688 additional records for each evaluation split.
Articles, passages, and source question IDs do not cross the new split boundaries.
The previous sharded dataset is retained as provenance. Regenerate with
`python -m data_prep.redistribute --source-dir /path/to/partial_abstention_terra_full
--output-dir /path/to/new-output` through Slurm. Outputs must be new or empty;
the tool does not overwrite an existing dataset or publish to Hugging Face.

## Other environments

The modules are runnable from the repository root. On a workstation, use explicit
data directories:

```bash
python -m data_prep.download --output-dir /path/to/research-data/squad_v2
python -m data_prep.build --source-dir /path/to/research-data/squad_v2 \
  --output-dir /path/to/research-data/partial_abstention_v0
python -m data_prep.refine --source /path/to/research-data/partial_abstention_v0/train.jsonl \
  --output-dir /path/to/research-data/refined-sample --count 100
```

On Unity, submit substantial downloads/processing through Slurm as above. Keep
model generation on the subscription-backed [Codex backend](codex_generation.md).
These scripts do not publish the dataset to Hugging Face.

Run lightweight checks with `python -m unittest discover -s tests -t .`.
