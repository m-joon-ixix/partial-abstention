# SFT reference generation

The runner sends one dataset example per fresh Codex CLI session. The model
receives the combined question, the three ordered subquestions and labels, and
the gold answer text for answerable parts. It uses the labels to write prose that
answers supported parts and identifies the specific gaps in the source context
for every unsupported part. A style cue selected by example ID encourages
varied abstention phrasing across examples.

## Prepare and preview

The training split was processed in 14 shards: consecutive 1,000-row slices of the
pinned Hugging Face `train` file, in its original order, placed at
`outputs/sft/shards/shard-XX/shard.jsonl`. [`configs/sft_shards.json`](../configs/sft_shards.json)
records the dataset revision, each shard's row range and SHA-256 checksums. The published
[`sft` split](https://huggingface.co/datasets/m-joon-ixix/llm-partial-abstention-post-train)
contains 14,000 train pairs and 3,000 validation pairs in `sft_val`.
The runner accepts local train and validation exports as JSON or JSONL with
the published fields. Pass `--split val` and an explicit `--output-dir` for
validation inputs.

Preview a zero-based train row without Docker or Codex.

```bash
python -m data_prep.sft_references preview \
  --source outputs/sft/shards/shard-01/shard.jsonl --index 6
```

## Generate in Docker

Use Python 3.11+, local Docker with Compose v2, and a file-based ChatGPT Codex
login with access to the selected model. The runner reads `$CODEX_HOME/auth.json`
or `~/.codex/auth.json` by default. Use `--auth-file /path/to/auth.json` to
select another login. To create a file-based login, run
`codex login -c 'cli_auth_credentials_store="file"'` with your chosen `CODEX_HOME`.

```bash
# Check Docker, login, CLI isolation, and all selected inputs without model calls.
python3 -m data_prep.sft_references run --check-only \
  --source outputs/sft/shards/shard-01/shard.jsonl

# Generate the shard.
python3 -m data_prep.sft_references run \
  --source outputs/sft/shards/shard-01/shard.jsonl
```

The shared [config](../configs/sft_references.json) sets GPT-6 Luna and medium
reasoning effort. For experiments, copy it, edit `model` or `reasoning_effort`,
and pass `--config /path/to/config.json` with a new output directory. Existing
`--model` and `--reasoning-effort` flags override the config. The generation
timeout defaults to 300 seconds. Pass `--workers 2` for up to two simultaneous
Codex requests within one shard. The default is one worker. Use the same flag
with `--check-only` to check login freshness before a parallel run. The runner
stops launching requests after a fatal error and keeps completed checkpoints.
You can change the worker count on resume. Use a separate login for each
simultaneous launcher.

For a shard under `outputs/sft/shards`, outputs go into its folder by default. Use
`--output-dir` to write elsewhere, including for a subset pilot. Inputs outside
that directory require an explicit output directory.

Compose reuses the pinned Codex image definition and OpenAI-only proxy from the
existing judging environment. The container sees the dataset and code via
read-only mounts and checks its network before generation. The launcher stages
only the login cache in a private temporary directory and copies back refreshes
if the original login cache still matches. The Codex wrapper audits a new
temporary session per call and rejects tool-using or incomplete responses.

## Resume and export

Rerun the same command after an interruption or a Codex error to reuse
completed matching turns. A generation error pauses the run for inspection. A
non-prose response gets one retry before the run stops. Prompt, source, range,
model, and generation code are fingerprinted in `profile.json`. Use a fresh
output directory when changing the run profile.

`cases/<id>/attempt-*/` holds the teacher prompt, raw output, and CLI audit
artifacts. Each accepted response is appended and flushed to `references.jsonl`
as it finishes. In parallel runs, the partial file follows completion order.
Resume skips saved IDs and repairs an interrupted final write. On successful
completion the runner rewrites the file atomically in source order. Each row
contains `id` and `reference_response`. The ID is copied from the Hugging Face example.
Join the file to the matching source snapshot by `id`, then render the
[naive prompt](../prompts/evaluation/naive_prompt.txt) from the matched row's
`context` and `question` when building the training inputs. This also works
for a shard or a train export in a different order.

The format checks catch empty responses and common list, heading, and
code-block markers. Factual coverage and abstention quality require review.

## Reproduce the post-training dataset

The Docker runner in [data_prep/sft_references.py](../data_prep/sft_references.py)
generated the validation references from the pinned source revision below. The
published run used GPT-6 Luna, medium reasoning, and six concurrent requests.

```bash
mkdir -p outputs/sft/val
curl --fail --location \
  'https://huggingface.co/datasets/m-joon-ixix/llm-partial-abstention/resolve/1de2222bda4ccb3cb06cfc014d0fcb074f5ca705/data/val.jsonl' \
  --output outputs/sft/val/val.jsonl
python3 -m data_prep.sft_references run --split val --workers 6 \
  --model gpt-6-luna --reasoning-effort medium \
  --source outputs/sft/val/val.jsonl --output-dir outputs/sft/val
```

For an exact rebuild, reuse the saved references in
`outputs/sft/shards/shard-*/references.jsonl` and
`outputs/sft/val/references.jsonl`. The published splits also preserve the
original source row order and can be used to recover the saved responses by
matching each `y` to its source row. Regenerating references can yield different text.

[data_prep/sft_dataset.py](../data_prep/sft_dataset.py) joins saved responses by
ID, renders the naive prompt into `x`, and writes the reference into `y`. It
builds `sft` with 14,000 rows and `sft_val` with 3,000 rows.

```bash
python3 -m data_prep.sft_dataset build
```

The two JSONL files are written under `outputs/sft/post-train-hub/data`.
Publishing uses the `huggingface-hub` dependency and a locally authenticated
Hugging Face account with write access to the destination dataset. Pass one
split with `--split` when publishing it on its own.

```bash
python3 -m data_prep.sft_dataset publish \
  --repo-id m-joon-ixix/llm-partial-abstention-post-train
```

The original uploads are recorded at [`sft`](https://huggingface.co/datasets/m-joon-ixix/llm-partial-abstention-post-train/commit/6d64749071d1af0e82fb55dc14eab6c1e99129fd)
and [`sft_val`](https://huggingface.co/datasets/m-joon-ixix/llm-partial-abstention-post-train/commit/2b02a39889daca164a65a5fea2bc54929815898f).
