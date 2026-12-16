# Answer What You Can: Partial Abstention When Context Only Supports Part of a Question

Code for the CMSC 723 (Fall 2026) course project by Minjoon Choi, Deniz Böloni-Turgut,
David Mazi and Srija Anand.

Given a passage and a question made of three parts, a model should answer the parts that the
passage supports and abstain on the rest. This repository has the code to:

1. build the benchmark: three-part questions from SQuAD 2.0 with a per-part answerability label;
2. generate answers from open-weight models (Qwen3-8B, Llama-3.1-8B-Instruct, Gemma 4 12B and 31B)
   and closed models (GPT-6 Luna, Claude Haiku 5.5) under two prompts;
3. judge every answer with an LLM judge (GPT-6.1 Terra, v3 rubric), score it, and check the judge
   against human labels;
4. post-train Qwen3-8B and Gemma 4 12B with LoRA SFT and then DPO (on-policy and off-policy pairs);
5. measure side effects of post-training (open-book over-abstention on RepliQA and DuoRC, and the
   general benchmarks TriviaQA, NQ-open, GSM8K and IFEval);
6. draw the report's figures.

The repository holds code, configs, prompts and job scripts only. Datasets, model outputs,
judgments and model weights are not included (see [Data and models](#data-and-models)); the
scripts assume the data has been downloaded and placed where each step says.

## Repository layout

| Folder | Contents |
|---|---|
| [`data_prep/`](data_prep) | Benchmark construction (SQuAD 2.0 download, three-part question building, question rewriting with Terra, split redistribution) and the post-training data: SFT reference answers and off-policy DPO rejected answers written by GPT-6 Luna, and the `sft`/`sft_val` split builder |
| [`inference/`](inference) | Answer generation for open-weight models (`run.py`: one GPU, batch size 1, per-example seeds), Slurm submission of the model × prompt matrix (`submit_matrix.py`), and the isolated Codex CLI backend (`codex.py`) |
| [`inference/closed/`](inference/closed) | Closed-model generation through the Codex CLI (GPT-6 Luna) and the Claude Code CLI (Claude Haiku 5.5) with stripped harnesses |
| [`evaluation/`](evaluation) | Terra v3 judging (batch staging, judge worker, collection, quote repair, de-duplication), the scorer `score_v3.py` (metrics and paired bootstrap intervals), an HTML report, the Gemma 4 31B proxy judge and its comparison with Terra, and the fixed validation subsets |
| [`harbor/`](harbor) | Docker tasks for [Harbor](https://pypi.org/project/harbor/) that run closed-model generation (`closed-gen/`) and the Terra judge (`closed-judge/`) in a container whose network reaches only the model provider |
| [`training/`](training) | LoRA SFT (`sft_lora.py`); DPO: on-policy sampling, judge export, label merging, pair building, our DPO trainer (`dpo_lora.py`), the iterative driver (`dpo_iterate.py`) and the off-policy Luna pairs (`dpo_luna_pairs.py`) |
| [`ood/`](ood) | Out-of-domain open-book sets (RepliQA, DuoRC, numbered SQuAD) and the answerable-only over-abstention check |
| [`side_effects/`](side_effects) | General-benchmark side effects: lm-evaluation-harness task definitions, closed-book QA scoring, adapter merging, engine checks and plain-prompt probes |
| [`analysis/`](analysis) | Judge–human agreement study (sampling and analysis), an audit of the Luna DPO pairs, and the report figures |
| [`configs/`](configs) | Generation settings per model family, SFT/DPO training and sampling configs, SFT reference and closed-model configs |
| [`prompts/`](prompts) | The two answer prompts (`evaluation/naive_prompt.txt`, `evaluation/naive_abstention.txt`), the judge rubric (`judge/v3.txt`), the question-rewriting prompt, the SFT reference prompt and the DPO rejected-answer instruction |
| [`jobs/`](jobs) | Slurm scripts for the UMIACS Nexus cluster (generation, SFT, DPO, proxy judge, lm-eval) and the UMass Unity cluster (dataset building and rewriting) |
| [`docs/`](docs) | Longer notes: [data preparation](docs/data_preparation.md), [SFT references and splits](docs/sft_references.md), [off-policy DPO pairs](docs/dpo_rejected.md), [Codex backend](docs/codex_generation.md), [judging and scoring](docs/scoring_v3.md), [generation settings](docs/recommended_generation_settings.md), [annotation interface](docs/annotation_interface.pdf) |
| [`tests/`](tests) | Unit tests (no GPU, model or network needed; they build synthetic records instead of using real data) |

Every module runs from the repository root as `python -m <package>.<module>`, and documents its
usage in its docstring and `--help`.

## Data and models

| Resource | Hugging Face | Notes |
|---|---|---|
| Benchmark (train 14,000 / val 3,000 / test 3,000, plus `prelim` 100) | [`llm-partial-abstention-723/llm-partial-abstention`](https://huggingface.co/datasets/llm-partial-abstention-723/llm-partial-abstention) | Built by `data_prep/`. The code pins revisions under the earlier name `m-joon-ixix/llm-partial-abstention`, which redirects here |
| Post-training data (`sft`, `sft_val` and `dpo` splits) | [`llm-partial-abstention-723/post-train`](https://huggingface.co/datasets/llm-partial-abstention-723/post-train) | SFT references written by GPT-6 Luna (`data_prep/sft_references.py`, assembled by `data_prep/sft_dataset.py`) and off-policy DPO pairs (`data_prep/dpo_rejected.py`) |
| Base models | `Qwen/Qwen3-8B`, `meta-llama/Llama-3.1-8B-Instruct`, `google/gemma-4-12B-it`, `google/gemma-4-31B-it` | Revisions are pinned in [`configs/inference.json`](configs/inference.json) |

```python
from datasets import load_dataset
test = load_dataset("llm-partial-abstention-723/llm-partial-abstention", split="test")
```

Each record has a `context`, a merged three-part `question`, and the three original SQuAD 2.0
`subquestions` with their answerability labels and gold answers. `category` is one of `3A0U`,
`2A1U`, `1A2U` or `0A3U` (number of answerable and unanswerable parts). Models see only `context`
and `question`; the labels are used for scoring.

## Environments

GPU work ran on single RTX A5000 (24 GB) or RTX A6000 (48 GB) GPUs on a Slurm cluster, and the
Codex and Claude Code steps ran on a laptop with Docker. Each stage has its own environment:

| Stage | Python | Dependencies | Setup |
|---|---|---|---|
| Dataset building | see `environment.yml` | [`requirements-data.txt`](requirements-data.txt) (`datasets`, `huggingface-hub`, `PyYAML`) | [`environment.yml`](environment.yml), [`jobs/unity/setup.sbatch`](jobs/unity/setup.sbatch) |
| Base-model generation | 3.12 | `torch==2.7.1` (CUDA 12.6) and [`requirements.txt`](requirements.txt) | [`jobs/nexus/setup.sh`](jobs/nexus/setup.sh) |
| SFT, DPO, answers from post-trained models | 3.12 | `torch==2.7.1` (CUDA 12.6) and [`jobs/nexus/sft/requirements.txt`](jobs/nexus/sft/requirements.txt) (adds `peft`, `wandb`) | [`jobs/nexus/sft/setup.sbatch`](jobs/nexus/sft/setup.sbatch) |
| Gemma 4 31B proxy judge | 3.12 | `vllm` | [`jobs/nexus/judge/setup.sbatch`](jobs/nexus/judge/setup.sbatch) |
| Side-effect benchmarks | 3.12 | `lm-eval[hf,vllm,ifeval]==0.4.13`, `vllm==0.35.0`, `peft` | [`jobs/nexus/lmeval/setup.sbatch`](jobs/nexus/lmeval/setup.sbatch) |
| Terra judging, closed models, SFT references, question rewriting | 3.12 | `harbor==0.25.0` ([`environment-judge.yml`](environment-judge.yml); the Harbor scripts look for it in `.venv/` or `$PART_ABS_HARBOR`), Docker with Compose v2, Codex CLI 0.166.0 logged in with ChatGPT, Claude Code 2.1.322 (Haiku only) | — |
| Scoring and figures | 3.11+ | `numpy`, `matplotlib` | — |

The Codex and Claude Code steps use subscription logins, never API keys: the runners refuse to
start when `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` is set. Credentials are copied into a private
temporary folder for each run and never written to the repository.

The cluster scripts assume the Nexus layout (`$SFT_ROOT`, default `/fs/nexus-scratch/$USER/sft`;
see [`jobs/nexus/sft/env.sh`](jobs/nexus/sft/env.sh) and [`jobs/nexus/sft/README.md`](jobs/nexus/sft/README.md))
and its account and partition names. On another cluster, change the `#SBATCH` lines and the root
folders. The Python modules do not depend on the cluster, except that `inference/run.py` and
`training/dpo_sample.py` refuse to run outside a Slurm allocation so that no model is loaded on a
login node.

## Reproducing the report

The steps follow the report's sections. Commands run from the repository root.

### 1. Build the benchmark (Section 4)

```bash
python -m data_prep.download --output-dir DATA/squad_v2                # pinned SQuAD 2.0 revision
python -m data_prep.build --source-dir DATA/squad_v2 --output-dir DATA/partial_abstention_v0 --seed 42
python -m data_prep.refine_corpus --source-dir DATA/partial_abstention_v0 \
    --output-dir DATA/partial_abstention_terra_full --stop-at-total 20000   # Terra rewrites each question
python -m data_prep.redistribute --source-dir DATA/partial_abstention_terra_full \
    --output-dir DATA/partial_abstention_20k                            # 14,000 / 3,000 / 3,000
```

- `build.py` combines three SQuAD 2.0 questions about one passage into balanced classes
  (3A/0U, 2A/1U, 1A/2U, 0A/3U). No article or passage is shared between splits.
- `refine_corpus.py` asks GPT-6.1 Terra (medium effort, [`prompts/refine_question_v1.txt`](prompts/refine_question_v1.txt))
  to rewrite the three requests as one natural question, through `inference/codex.py`. The rewriter
  sees only the three question texts; labels and gold spans are copied unchanged from SQuAD 2.0.
- `redistribute.py` moves seeded whole training articles into validation and test (688 questions
  each) to reach the final split sizes.

On Unity the same steps are `jobs/unity/{setup,build,refine_corpus}.sbatch`. See
[docs/data_preparation.md](docs/data_preparation.md) for resuming, request pacing and checks.

### 2. Baselines (Section 5)

**Open-weight models.** `inference.submit_matrix` freezes the data, prompts, configs and code into
a bundle and submits one Slurm array task per model and prompt. Each task runs `inference/run.py`
with the model card's sampling settings ([`configs/inference_recommended_*.json`](configs)), thinking
off, at most 1,024 new tokens and seed 0; Gemma 4 31B loads in 4-bit NF4.

```bash
source jobs/nexus/env.sh
sbatch jobs/nexus/setup.sbatch                                           # Python environment
sbatch jobs/nexus/prepare.sbatch --models qwen3-8b llama31-8b gemma4-12b gemma4-31b   # pinned weights
python -m inference.submit_matrix --data test.jsonl --models qwen3-8b llama31-8b \
    --profiles recommended --prompts naive abstention --time 08:00:00    # A5000 models
python -m inference.submit_matrix --data test.jsonl --models gemma4-12b gemma4-31b \
    --profiles recommended --prompts naive abstention --time 08:00:00    # A6000 models
```

**Closed models.** `inference.closed.api_batch prepare` builds a bundle for both models and both
prompts ([`configs/inference_api.json`](configs/inference_api.json)). The Harbor task then answers
every question once through the stripped CLIs (`cli_codex_stripped.py` for Luna with reasoning effort
`none`, `cli_claude.py` for Haiku with thinking off) inside a container that can reach only the
providers.

```bash
python -m inference.closed.api_batch prepare --data test.jsonl --conditions haiku55 gpt6-luna \
    --prompts naive abstention --reps 0
PART_ABS_BUNDLE=outputs/api-runs/<bundle> bash harbor/closed-gen/run.sh
```

### 3. Judging and scoring (Sections 4–5)

All answers, from every model, go through the same pipeline ([docs/scoring_v3.md](docs/scoring_v3.md)).
A *bundle* is a folder with the gold rows in `input.jsonl` and the answers in
`outputs/<model>__<profile>__<prompt>/seed-0.jsonl`; the generation steps above write this layout.

```bash
python -m evaluation.prepare_closed_judge_batches BUNDLE                       # stage batches
PART_ABS_JUDGE_INPUT=BUNDLE/judge-v3/input bash harbor/closed-judge/run.sh     # Terra v3, one answer per call
python -m evaluation.collect_judgments_v3 BUNDLE/judge-v3/input                # validate and merge
python -m evaluation.score_v3 --gold test.jsonl \
    --judgments BUNDLE/judge-v3/judgments-v3/*.jsonl --out scores --boot 2000 --seed 723
python -m evaluation.report_v3 scores --out report.html                        # optional HTML summary
```

- The judge is `gpt-6.1-terra` at medium reasoning effort with the rubric in
  [`prompts/judge/v3.txt`](prompts/judge/v3.txt). It labels each part as answered, abstention,
  premise correction or other, and marks answers correct or not. `evaluation/judge_v3_batch.py`
  defines the judge input and validates its output; `evaluation/judge_v3_closed.py` is the worker
  that runs inside the container.
- `evaluation/score_v3.py` turns the labels into part outcomes and computes strict and lenient
  whole-question success, answer accuracy, over-abstention and unsupported answers, with 95% paired
  bootstrap intervals over questions. Passing all setups' judgments in one call also writes the
  paired comparisons (`comparisons.json`).
- `harbor/closed-judge/auto_resume.sh` restarts the judge after a usage limit,
  `evaluation/dedupe_judging.py` sends identical answers to the judge only once, and
  `evaluation/repair_quotes_v3.py` repairs evidence quotes that differ from the passage only in
  spacing or punctuation.

**Judge–human agreement (Section 4.2).** `analysis/build_terra_annotation_sample.py` draws the blind
annotation sample (36 responses, each labeled by two annotators), and
`analysis/analyze_terra_annotations.py` computes Terra–human agreement (Cohen's κ) and human–human
agreement (Fleiss' κ) from the exported labels. Annotators labeled each part of a response as
answered, abstention, premise correction or other (or marked it unsure) without seeing Terra's
verdict; [docs/annotation_interface.pdf](docs/annotation_interface.pdf) shows the labeling page.

### 4. LoRA SFT (Section 6)

```bash
sbatch jobs/nexus/sft/setup.sbatch
sbatch jobs/nexus/sft/prepare.sbatch configs/sft_lora_qwen3_8b.json        # pinned SFT data and base model
sbatch jobs/nexus/sft/train.sbatch configs/sft_lora_qwen3_8b.json "$SFT_ROOT/runs/qwen3-8b-sft"
sbatch --gres=gpu:rtxa6000:1 jobs/nexus/sft/train.sbatch \
    configs/sft_lora_gemma4_12b.json "$SFT_ROOT/runs/gemma4-12b-sft"
```

- The SFT targets are reference answers that GPT-6 Luna (medium reasoning effort) wrote from the
  question and the labels and gold answers of the three parts, for the 14,000 training and 3,000
  validation questions. `data_prep/sft_dataset.py` joins them to their questions, renders the naive
  prompt as the input, and writes the `sft` and `sft_val` splits:

  ```bash
  python -m data_prep.sft_references run --source outputs/sft/shards/shard-01/shard.jsonl # one shard of train
  python -m data_prep.sft_references run --split val --workers 6 \
      --source outputs/sft/val/val.jsonl --output-dir outputs/sft/val                    # validation
  python -m data_prep.sft_dataset build      # -> outputs/sft/post-train-hub/data/{sft,sft_val}.jsonl
  ```

  The reference runner works in Docker (see [docs/sft_references.md](docs/sft_references.md) and
  [`prompts/sft_reference.txt`](prompts/sft_reference.txt)); `sft_dataset publish` uploads the splits.
- `training/sft_lora.py` renders the naive prompt through each model's chat template (thinking off)
  and computes the loss on the reference answer only. The settings (rank 16, α 32, dropout 0.05, all
  attention and MLP projections, learning rate 1e-4 with a cosine schedule, 2 epochs, effective
  batch 32) are in [`configs/sft_lora_qwen3_8b.json`](configs/sft_lora_qwen3_8b.json) and
  [`configs/sft_lora_gemma4_12b.json`](configs/sft_lora_gemma4_12b.json).
  `python -m training.sft_lora --config CONFIG --show-examples 2` prints the tokenization and loss
  mask without a GPU.
- Test answers from the SFT model use the same runner, prompt, sampling settings and seed as the base
  model: `jobs/nexus/sft/generate.sbatch test.jsonl OUT.jsonl --adapter ADAPTER`. Put the output in a
  bundle and judge it as in step 3.

### 5. DPO (Section 6)

DPO trains a fresh LoRA adapter on top of the merged SFT model, which also serves as the frozen
reference model. `training/dpo_lora.py` implements the sigmoid DPO loss on the Transformers
`Trainer` (β = 0.1, learning rate 1e-5, 32 pairs per step). The preferred answer of a pair is a
strict success; the rejected one either answers an unsupported part (fabrication) or abstains on a
supported one (over-abstention).

**On-policy pairs.** One round:

1. Sample 8 answers per training question from the current model with `training/dpo_sample.py`
   (`jobs/nexus/dpo/sample.sbatch`, [`configs/dpo_sample_qwen3_8b.json`](configs/dpo_sample_qwen3_8b.json)).
2. Export them as a bundle (`training/dpo_export.py`) and screen every sample with the Gemma 4 31B
   proxy judge (`evaluation/open_judge_v3.py`, `jobs/nexus/judge/judge.sbatch`).
3. Build candidate pairs and mix them at a fixed over-abstention : fabrication ratio
   (`training/dpo_pairs.py`); Terra labels both answers of every selected pair, and pairs that Terra
   disagrees with are replaced (`training/dpo_labels.py`).
4. Train with `jobs/nexus/dpo/train.sbatch` and [`configs/dpo_lora_qwen3_8b.json`](configs/dpo_lora_qwen3_8b.json)
   or [`configs/dpo_lora_gemma4_12b.json`](configs/dpo_lora_gemma4_12b.json).
5. Answer the val-1000 subset (`evaluation/val_subset.py`), judge it with Terra, and keep another
   round only if over-abstention plus fabrication falls by at least one point without either rate
   rising above SFT.

`training/dpo_iterate.py` runs these steps end to end (GPU steps as Slurm jobs, Terra in Docker) and
resumes from its state file. The Gemma 4 12B run, for example, used:

```bash
python -m training.dpo_iterate --policy gemma4-12b --ratio 3:2 --terra-both \
    --val-judge terra --objective errors --name iter1t
```

`evaluation/compare_judges_v3.py` measures how well the proxy judge agrees with Terra.

**Off-policy pairs.** Each pair keeps the SFT reference as the preferred answer. For the rejected
answer, `data_prep/dpo_rejected.py` gives GPT-6 Luna the SFT reference prompt plus one exception
([`prompts/dpo_rejected.txt`](prompts/dpo_rejected.txt)): on one chosen part, abstain although it is
answerable, invent an answer although it is unanswerable, or give a wrong answer (60 / 25 / 15% of
pairs). The other two parts keep the reference's decisions. The tool plans the assignments with a
fixed seed, previews the exact prompts, generates in Docker, takes manual accept/reject reviews
(rejected cases are refilled from reserves) and exports the pairs:

```bash
python -m data_prep.dpo_rejected plan --source SHARD.jsonl --references SHARD_REFERENCES.jsonl \
    --count 1000 --output outputs/dpo/plan.json
python -m data_prep.dpo_rejected run --plan outputs/dpo/plan.json --output-dir outputs/dpo/generation
python -m data_prep.dpo_rejected export --plan outputs/dpo/plan.json \
    --output-dir outputs/dpo/generation --output outputs/dpo/pairs.jsonl
```

[docs/dpo_rejected.md](docs/dpo_rejected.md) has the exact recipe for the published `dpo` split (all
14,000 training questions, seed 0, planned across the 14 shards).
`training/dpo_luna_pairs.py` then turns that split into training pairs:

```bash
python -m training.dpo_luna_pairs --output pairs-A.jsonl                      # run A: all 14,000 pairs
python -m training.dpo_luna_pairs --mix over_abstention=all,wrong_answer=all,fabrication=1750 \
    --rejected-passage-to-context --output pairs-B.jsonl                      # run B: 12,247 pairs
```

These train with [`configs/dpo_lora_qwen3_8b_luna.json`](configs/dpo_lora_qwen3_8b_luna.json),
[`configs/dpo_lora_qwen3_8b_luna_14k.json`](configs/dpo_lora_qwen3_8b_luna_14k.json) or
[`configs/dpo_lora_gemma4_12b_luna.json`](configs/dpo_lora_gemma4_12b_luna.json).
`analysis/dpo_pair_audit.py` judges a sample of these pairs with Terra to check that each rejected
answer contains the error it was assigned.

Answers from a DPO model need the SFT adapter merged first:
`jobs/nexus/sft/generate.sbatch DATA OUT.jsonl --merge-adapter SFT_ADAPTER --adapter DPO_ADAPTER`.

### 6. Side effects (Section 7)

**Open-book over-abstention.** `ood/build_ood.py` builds the RepliQA, DuoRC and numbered-SQuAD sets in
the benchmark's format, and `ood/answerable_only.py` keeps the passages whose three questions are all
answerable. Answers are generated and judged as in steps 3–5; see [ood/README.md](ood/README.md).

**General benchmarks.** The lm-evaluation-harness runs with greedy decoding, the chat template on and
thinking off:

```bash
sbatch jobs/nexus/lmeval/setup.sbatch                                   # environment and task data
sbatch jobs/nexus/lmeval/prepare.sbatch fetch                           # weights and adapters
sbatch --gres=gpu:rtxa6000:1 jobs/nexus/lmeval/prepare.sbatch merge     # base + SFT, merged
sbatch jobs/nexus/lmeval/run.sbatch vllm ifeval,gsm8k_cot_zeroshot,sidefx_triviaqa,sidefx_nq_open OUT [ADAPTER]
python -m side_effects.compare_engines RUN_A RUN_B                      # paired comparison of two runs
```

- [`side_effects/tasks/`](side_effects/tasks) defines closed-book TriviaQA and NQ-open as chat
  questions, and `side_effects/open_qa.py` scores sentence answers (the answer contains a reference)
  and flags refusals.
- `side_effects/merge_adapter.py` merges the SFT adapter for vLLM, and `side_effects/check_merged.py`
  (`jobs/nexus/lmeval/check.sbatch`) checks that the merged weights equal base plus LoRA and that vLLM
  and Transformers give the same answers.
- `side_effects/plain_prompts.py` (`jobs/nexus/lmeval/plain.sbatch`) asks everyday prompts, for the
  manual error analysis.

### 7. Figures

```bash
python -m analysis.make_figures --results RESULTS_DIR --out figs/
```

`RESULTS_DIR` collects the `score_v3` outputs of the steps above (the expected layout is in the
script's docstring). The script writes `prompt_effects.pdf`, `category_strict.pdf`,
`dpo_validation.pdf`, `fabrication_by_class.pdf` and `side_effects.pdf`.

## Tests

```bash
python -m unittest discover -s tests -t .
```

The tests need Python 3.11+ with `numpy` and `PyYAML`. They use fake model calls and never load a
model or call an API. `tests/test_codex_generation.py` also needs the `codex` executable on `PATH`.

## License and attribution

The code is released under the MIT License ([LICENSE](LICENSE)). The benchmark is derived from
[SQuAD 2.0](https://huggingface.co/datasets/rajpurkar/squad_v2) (Rajpurkar, Jia and Liang, 2018)
and is released under CC BY-SA 4.0. The out-of-domain sets are built from
[RepliQA](https://huggingface.co/datasets/ServiceNow/repliqa) (CC BY 4.0) and
[DuoRC](https://huggingface.co/datasets/ibm-research/duorc) (MIT).
