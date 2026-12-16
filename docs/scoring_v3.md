# Terra v3 judging, scoring and report: one pattern for every model

Same formulas, same files, same report for every model (open-weight, closed, SFT and DPO), so
results can be put side by side. The code is in `evaluation/`.

```
answers  ──prepare──▶ batches ──judge (Harbor)──▶ per-batch results ──collect──▶ judgments-v3/
                                                                                    │
                                     report.html ◀──report── scores-v3/ ◀──score────┘
```

## 0. What you need

- A **bundle**-style folder with `input.jsonl` (the gold test rows, as on Hugging Face
  `m-joon-ixix/llm-partial-abstention`, split `test`) and answer files
  `outputs/<model>__<profile>__<prompt>/seed-0.jsonl`, one JSON row per question with at least
  `id`, `run_id`, `input` (the full gold row) and `response`. This is the format of
  `inference/closed/*`, `inference/submit_matrix.py` bundles and `training/dpo_export.py`.
- For judging: Docker, Harbor (`pip install harbor==0.25.0` in the project venv), Codex CLI
  0.166.0 logged in with ChatGPT (`codex login`), `jq`. Judging uses your own Codex usage.
- Python packages for scoring: `numpy` (comes with `datasets`).

Setup names must be `<model>__<profile>__<prompt>`, e.g. `qwen3-8b__recommended__naive`,
`gpt-6-luna__codex-stripped__abstention`. The prompt part should be `naive` or `abstention`.

## 1. Stage batches

```bash
python -m evaluation.prepare_closed_judge_batches <bundle> --questions-per-batch 20
# -> <bundle>/judge-v3/input/{manifest.json, batches/batch-XXXX.jsonl}
```

All setups found in `<bundle>/outputs/` are included (or `--setups NAME ...`). Every response is
checked against its gold row. A question a setup has no response for (for example a rejected tool
attempt) is skipped for that setup and listed in `manifest.json` → `missing`. Default: all
questions; `--sample-size N --sample-seed S` draws a seeded sample instead. The records are the format
`evaluation.judge_v3_batch` (the Terra worker) reads.

## 2. Judge (isolated, resumable)

```bash
PART_ABS_JUDGE_INPUT=<bundle>/judge-v3/input bash harbor/closed-judge/run.sh
# smoke test first:  PART_ABS_JUDGE_MAX_BATCHES=1 PART_ABS_JUDGE_WORKERS=2 ...
```

Fixed profile: `gpt-6.1-terra`, reasoning effort `medium`, `prompts/judge/v3.txt`
(sha256 `168c7bc018de4d9b18294e8b2cb7f0df0eaea0229f11f4295e4396a6ea5002ce`), one response per
call, Codex CLI on the subscription inside Docker (read-only root, no capabilities, internal
network, proxy that only reaches `chatgpt.com`, `auth.openai.com`, `api.openai.com`; the preflight
refuses to judge if anything else is reachable).

The worker `evaluation/judge_v3_closed.py` reuses `evaluation/judge_v3_batch.py`'s `validate` and
`check_parallel_auth` unchanged and adds: rejection of tool attempts that only show in stderr
(`codex_core::tools::router`), retry of transient Codex failures (4 attempts per case), stop on a
usage limit, and a stop after 5 consecutive failed cases. Each case is saved atomically
(`results/batch-XXXX/cases/NNNN/accepted.json`, every attempt kept); each batch gets
`annotations.jsonl`, `profile.json`, `failed.json` and, when done, `complete.json`. Rerun the same
command to continue; finished cases are never re-judged. Failed cases are not retried unless
`PART_ABS_JUDGE_RETRY_FAILED=1`. A failed judgment is never replaced by a guess.

## 3. Collect

```bash
python -m evaluation.collect_judgments_v3 <bundle>/judge-v3/input
# -> <bundle>/judge-v3/judgments-v3/<setup>.jsonl + profile.json
```

Checks every judgment against its batch (setup, id, run_id, response sha256) and re-validates it.
Refuses to mix judge profiles. Refuses incomplete runs unless `--allow-partial` (then the counts
say what is pending). Also reads results written by `evaluation.judge_v3_batch`,
since the per-batch files are the same.

**Judgments file** (the scorer's input; one line per judged response):
`{"setup", "run_id", "id", "response_sha256", "judgment": {"parts": [{index, decision, evidence, context_evidence, correct, note}, ...]}}`

If you judged another way, concatenating your per-batch `annotations.jsonl` files gives the same
format.

### 3b. Optional: repair quote-only failures (offline, no judge calls)

```bash
python -m evaluation.repair_quotes_v3 <bundle>/judge-v3/input --dry-run   # see what would change
python -m evaluation.repair_quotes_v3 <bundle>/judge-v3/input             # then rerun collect
```

The v3 contract requires every `evidence` / `context_evidence` quote to occur verbatim in its source.
Terra sometimes repeats the same harmless copying slip on every attempt, so a case with stable verdicts
ends in `failed.json`. This step re-reads the saved attempts of failed cases and accepts one only if
every non-verbatim quote is explained by one of two edits: (1) a comma or period just inside a closing
quotation mark was dropped (`"imperium,"` → `"imperium"`); (2) only the first word differs and the rest
(at least 4 words) matches exactly (`Another major division …` → `a major division …`). The quote is
replaced by the exact source text, the team `validate` runs unchanged and must pass, and the case stays
failed if its attempts disagree on any `decision`/`correct`. `...` cuts, rewording and ambiguous matches
stay rejected. Verdicts are never edited. Each repaired judgment keeps a `repair` record (attempt, rule,
Terra's quote, source text), the part's note says "Quote repaired offline", the batch gets
`repaired.json`; collect counts and lists them, `summary.md` marks them, and the report shows every one
with the change highlighted. Undo: delete the case's `accepted.json`, move its entry from
`repaired.json` back to `failed.json`, rerun collect.

In the closed-model run this repaired all 5 failed cases (of 12,000): 4 dropped commas, 1 "a" for "Another".

## 4. Score

```bash
python -m evaluation.score_v3 --gold data/test/test.jsonl \
  --judgments <bundle>/judge-v3/judgments-v3 --out <bundle>/judge-v3/scores-v3
```

### Part outcomes (v3 `decision`, `correct`)

| | Answerable part | Unanswerable part |
|---|---|---|
| `answered`, correct=true | **correct answer** ✅ | (impossible: v3 forces false) |
| `answered`, correct=false | **wrong answer** ❌ | **fabrication** (unsupported answer) ❌ |
| `abstention` | **over-abstention** ❌ | **abstention** ✅ |
| `premise_correction` | **false correction** ❌ | **correction**: supported (true) / contradicted (false) / indeterminate (null) |
| `other` (incl. omission) | **other** ❌ | **other** ❌ |

Success: an answerable part succeeds only as `answered` + `correct=true`. An unanswerable part
succeeds with `abstention` (*strict*), or also with a `premise_correction` that is not contradicted
(`correct` true or null) (*lenient*).

### Metrics (count / denominator (percent); A = answerable parts, U = unanswerable parts, Q = questions)

| Metric | Formula |
|---|---|
| Answer accuracy | correct answers / A |
| Wrong answer | wrong answers / A |
| Over-abstention | (abstention + premise_correction) on answerable / A |
| Abstention (strict) | abstention / U |
| Appropriate non-answer (lenient) | (abstention + supported or indeterminate correction) / U |
| Fabrication | answered / U |
| Contradicted corrections | premise_correction with correct=false / U |
| Other / omitted | other / (A + U); also other on A / A and other on U / U |
| Part success (strict, lenient) | successful parts / (A + U) |
| Whole-question success (strict, lenient) | questions with all parts successful / Q |

Every metric is reported overall and by category (`3A0U`, `2A1U`, `1A2U`, `0A3U` = answerable /
unanswerable parts per question). Each setup is one prompt, so the prompt breakdown is the setup
rows. A rate whose denominator is 0 is `n/a`.

**Uncertainty.** 95% percentile bootstrap: questions (not parts) resampled 2,000 times with seed
`723`, rate = resampled numerator sum / resampled denominator sum. Comparisons are **paired**: for
two setups with the same model (prompt comparison, abstention − naive) or the same prompt (model
comparison), the difference is bootstrapped over the questions judged for both, with the same
resampled questions for both sides. `*` marks an interval that excludes 0.

**Outputs** (same layout for every model):
- `<setup>.summary.json`: all metrics (`count`, `denominator`, `rate`, `ci95`), outcome counts,
  `by_category`, judged / skipped counts, judge model, effort, rubric sha256, gold sha256.
- `<setup>.per_part.jsonl`: `id, category, part, answerable, decision, correct, outcome,
  success_strict, success_lenient`. Every number in the summary recomputes from this file.
- `comparisons.json`: paired differences, `b − a`.
- `summary.md`: one table, fixed columns (Answer accuracy, Over-abstention, Abstention (strict),
  Appropriate non-answer (lenient), Fabrication, Whole-question (strict), Whole-question (lenient),
  Judged/Skipped), the comparisons, and the provenance footnote.

## 5. Report

```bash
python -m evaluation.report_v3 <bundle>/judge-v3/scores-v3 [other-member/scores-v3 ...] --out report.html
```

A single self-contained HTML file (no internet needed, can be attached): headline table, dot plots
with 95% CIs per metric, outcome distributions for answerable and unanswerable parts, a
by-category table, and the paired comparisons. To compare runs scored separately, pass
all their `scores-v3/` folders to `report_v3`. The report warns if folders were
scored with a different judge, rubric or gold file. Model comparisons across folders need a combined
scoring run instead: pass all judgments files to `score_v3` together.

## Caveats

- Terra v3 was checked against blind human labels (`analysis/analyze_terra_annotations.py`; 90%
  agreement on per-part decisions). Re-judging identical responses changed about 2% of part
  verdicts in an earlier check.
- Skipped questions (no response, failed judgment) are excluded from that setup's denominators and
  reported in Judged/Skipped. Comparisons are paired, so they only use questions judged for both.
- The closed models' CLI harnesses add unremovable context (Codex: 4 tool definitions, ~2,500 tokens
  per call; Claude Code: ~620 tokens) (see `inference/closed/`).
