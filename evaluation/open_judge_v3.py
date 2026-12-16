"""Judge staged v3 batches with an open-weight model in vLLM, as a proxy for Terra.

Same contract as the Terra worker (evaluation/judge_v3_closed.py): the same rubric file
(prompts/judge/v3.txt), the same case payload (context, question, subquestions, response) dumped
the same way, one response per call, and the team's `validate`. By default `loosen` first blanks
quotes that are not verbatim and sets correctness the rubric fixes (the verdict is what matters for
a proxy); --strict keeps Terra's exact validation. A response whose output still fails is retried at
a higher temperature; one that fails every attempt is listed in failed.jsonl, never guessed.

Output (in --output):
  judgments.jsonl  rows in Terra's judgment format ({setup, run_id, id, response_sha256, judgment}),
                   so evaluation.score_v3 scores them unchanged
  raw.jsonl        every attempt's raw text (for debugging disagreements)
  failed.jsonl     cases without a valid judgment
  profile.json     model, revision, sampling, rubric and input hashes

Example:
  python -m evaluation.open_judge_v3 INPUT_DIR --model google/gemma-4-26B-A4B-it --revision SHA \
      --output OUT_DIR [--limit 200] [--llm-kwargs '{"quantization": "fp8"}']
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import time

from evaluation.judge_v3_batch import reconcile, validate, validate_cases

JSON_START = re.compile(r'\{\s*"parts"')


def loosen(value, case):
    """Fix what cannot change the verdict, so only the decisions (and answer correctness) can fail.

    A quote that is not verbatim (after the team's reconcile) becomes "", context evidence outside a
    premise correction is dropped, and correctness the rubric fixes is set: null for abstention/other,
    false for an answer to an unanswerable part. Returns the number of fields changed.
    """
    changes = 0
    if not isinstance(value, dict) or not isinstance(value.get("parts"), list):
        return 0
    for i, part in enumerate(value["parts"]):
        if not isinstance(part, dict) or i >= len(case["subquestions"]):
            continue
        for name, source in (("evidence", case["response"]), ("context_evidence", case["context"])):
            span = part.get(name)
            if isinstance(span, str) and span and reconcile(span, source) not in source:
                part[name] = ""
                changes += 1
        decision = part.get("decision")
        if decision != "premise_correction" and part.get("context_evidence"):
            part["context_evidence"] = ""
            changes += 1
        if decision in ("abstention", "other") and part.get("correct") is not None:
            part["correct"] = None
            changes += 1
        if (decision == "answered" and not case["subquestions"][i]["reference_answerable"]
                and part.get("correct") is not False):
            part["correct"] = False
            changes += 1
    return changes


def load_cases(input_dir):
    manifest = json.loads((input_dir / "manifest.json").read_text())
    cases = []
    for batch in manifest["batches"]:
        data = (input_dir / "batches" / batch["name"]).read_text(encoding="utf-8")
        if hashlib.sha256(data.encode()).hexdigest() != batch["sha256"]:
            raise ValueError(f"{batch['name']} does not match the manifest")
        cases += [json.loads(line) for line in data.splitlines() if line.strip()]
    # One setup per sample index (k0..k7) shares a run_id, so validate each setup on its own.
    for setup in sorted({c.get("setup") for c in cases}, key=str):
        validate_cases([c for c in cases if c.get("setup") == setup])
    if len({(c["setup"], c["id"]) for c in cases}) != len(cases):
        raise ValueError("Duplicate setup/question in the input")
    return manifest, cases


def build_prompt(rubric, case):
    payload = {k: case[k] for k in ("context", "question", "subquestions", "response")}
    return rubric.replace("{case}", json.dumps(payload, ensure_ascii=False, indent=2))


def parse_output(text):
    """The last {"parts": ...} object in the text (skips any reasoning or code fences before it)."""
    starts = [m.start() for m in JSON_START.finditer(text)]
    for start in reversed(starts):
        try:
            value, _ = json.JSONDecoder().raw_decode(text[start:])
            return value
        except json.JSONDecodeError:
            continue
    raise ValueError("No JSON object with parts in the output")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="staged batches (manifest.json + batches/)")
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True, help="pinned Hugging Face commit")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rubric", type=Path, default=Path("prompts/judge/v3.txt"))
    parser.add_argument("--limit", type=int, default=0, help="judge only the first N cases (smoke tests)")
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--retry-temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--tensor-parallel", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--llm-kwargs", default="{}", help="extra vllm.LLM arguments as JSON")
    parser.add_argument("--chat-template-kwargs", default="{}", help='e.g. {"enable_thinking": false}')
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--strict", action="store_true",
                        help="Terra's exact validation (no loosening of quotes or fixed correctness values)")
    args = parser.parse_args()

    rubric = args.rubric.read_text()
    if rubric.count("{case}") != 1:
        raise ValueError("Rubric must contain exactly one case placeholder")
    manifest, cases = load_cases(args.input)
    if args.limit:
        cases = cases[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    llm_kwargs = json.loads(args.llm_kwargs)
    template_kwargs = json.loads(args.chat_template_kwargs)

    from vllm import LLM, SamplingParams
    import vllm

    llm = LLM(model=args.model, revision=args.revision, tensor_parallel_size=args.tensor_parallel,
              max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
              seed=args.seed, **llm_kwargs)
    profile = {"judge_model": args.model, "revision": args.revision, "backend": f"vllm {vllm.__version__}",
               "worker": "evaluation.open_judge_v3", "reasoning_effort": None,
               "rubric_sha256": hashlib.sha256(rubric.encode()).hexdigest(),
               "input": str(args.input), "input_manifest_sha256": hashlib.sha256(
                   (args.input / "manifest.json").read_bytes()).hexdigest(),
               "cases": len(cases), "attempts": args.attempts, "first_temperature": 0.0,
               "retry_temperature": args.retry_temperature, "max_tokens": args.max_tokens,
               "max_model_len": args.max_model_len, "llm_kwargs": llm_kwargs,
               "chat_template_kwargs": template_kwargs, "seed": args.seed,
               "validation": "strict" if args.strict else "loosened (open_judge_v3.loosen)"}

    results, errors = {}, {i: [] for i in range(len(cases))}
    raw = open(args.output / "raw.jsonl", "w", encoding="utf-8")
    started = time.time()
    for attempt in range(1, args.attempts + 1):
        pending = [i for i in range(len(cases)) if i not in results]
        if not pending:
            break
        temperature = 0.0 if attempt == 1 else args.retry_temperature
        params = SamplingParams(temperature=temperature, max_tokens=args.max_tokens, seed=args.seed + attempt)
        messages = [[{"role": "user", "content": build_prompt(rubric, cases[i])}] for i in pending]
        outputs = llm.chat(messages, params, chat_template_kwargs=template_kwargs or None)
        for i, output in zip(pending, outputs):
            case, completion = cases[i], output.outputs[0]
            text = completion.text
            raw.write(json.dumps({"id": case["id"], "attempt": attempt, "finish_reason": completion.finish_reason,
                                  "output_tokens": len(completion.token_ids), "text": text},
                                 ensure_ascii=False) + "\n")
            try:
                value = parse_output(text)
                loosened = 0 if args.strict else loosen(value, case)
                judgment = validate(value, case)
            except (ValueError, KeyError, TypeError) as exc:
                errors[i].append(f"attempt {attempt}: {str(exc)[:300]}")
                continue
            results[i] = {**{k: case[k] for k in ("setup", "run_id", "id", "response_sha256")}, "judgment": judgment}
            if loosened:
                results[i]["loosened_fields"] = loosened
        raw.flush()
        print(f"attempt {attempt}: {len(results)}/{len(cases)} valid after {time.time() - started:.0f}s", flush=True)
    raw.close()

    with open(args.output / "judgments.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(results[i], ensure_ascii=False) + "\n" for i in sorted(results))
    failed = [{"id": cases[i]["id"], "setup": cases[i]["setup"], "errors": errors[i]}
              for i in range(len(cases)) if i not in results]
    with open(args.output / "failed.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row) + "\n" for row in failed)
    setups = sorted({c["setup"] for c in cases})
    profile.update(judged=len(results), failed=len(failed), elapsed_seconds=round(time.time() - started),
                   loosened_judgments=sum(1 for r in results.values() if r.get("loosened_fields")),
                   setups={s: {"judged": sum(results[i]["setup"] == s for i in results),
                               "failed": sum(r["setup"] == s for r in failed), "pending": 0,
                               "missing_response": 0} for s in setups})
    (args.output / "profile.json").write_text(json.dumps(profile, indent=2) + "\n")
    print(f"done: {len(results)} judged, {len(failed)} failed, {profile['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
