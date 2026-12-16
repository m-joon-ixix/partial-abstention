"""Closed-model generation through provider Batch APIs (50% of standard price).

Steps (each one is resumable; run them in order):
  prepare  freeze data, prompts, config and code into a bundle; write provider request files (no network)
  submit   upload one batch per condition; batch IDs are saved in the bundle's batches.json
  status   print provider batch progress
  collect  download results; write outputs/<model>__<profile>__<prompt>/seed-<rep>.jsonl
  retry    resubmit only the requests that failed in the last collect

Calls are stateless: no tools, no conversation chaining, and OpenAI responses are not stored
(store=false). No sampling parameters are sent, so repetitions are independent unseeded samples.
Keys come from ANTHROPIC_API_KEY / OPENAI_API_KEY in the environment, never from files in the repo.
"""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import shutil
import threading
import uuid

from inference.common import ROOT, canonical, digest, load_data, load_prompt, render_messages, render_prompt

# The two prompts agreed on Nov 5 (paths under prompts/; same aliases as inference/submit_matrix.py).
# Bundles store each prompt under prompts/<file name>, so runners read them from the bundle.
PROMPTS = {
    "naive": "evaluation/naive_prompt.txt",
    "abstention": "evaluation/naive_abstention.txt",
}
DEFAULT_CONFIG = ROOT / "configs/inference_api.json"
DEFAULT_ROOT = ROOT / "outputs/api-runs"
CODE_FILES = ("inference/closed/api_batch.py", "inference/common.py")
SAMPLING_KEYS = {"temperature", "top_p", "top_k", "seed"}
ANTHROPIC_FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "refusal": "refusal"}
TERMINAL = {"anthropic": {"ended"}, "openai": {"completed", "failed", "expired", "cancelled"}}


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _atomic_write(path, text):
    """Write to a sibling temp file, then rename: a stop mid-write never leaves a truncated file."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def write_json(path, value):
    _atomic_write(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    _atomic_write(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


# ---------------------------------------------------------------- configuration and planning

def load_api_config(path):
    config = read_json(path)
    if type(config.get("max_output_tokens")) is not int or config["max_output_tokens"] < 1:
        raise ValueError("max_output_tokens must be a positive integer.")
    reps = config.get("repetitions")
    if not reps or any(type(r) is not int or r < 0 for r in reps) or len(set(reps)) != len(reps):
        raise ValueError("repetitions must be distinct nonnegative integers.")
    outputs = set()
    for name, spec in config["conditions"].items():
        if SAMPLING_KEYS & set(spec):
            raise ValueError(f"{name}: sampling parameters are not part of the closed-model condition.")
        for key in ("provider", "model_alias", "model_id", "profile"):
            if not isinstance(spec.get(key), str) or not spec[key]:
                raise ValueError(f"{name}: missing {key}.")
        if spec["provider"] == "anthropic":
            if spec.get("thinking") != "disabled" or spec.get("effort") not in {"low", "medium", "high"}:
                raise ValueError(f"{name}: Anthropic conditions need thinking=disabled and effort low/medium/high.")
        elif spec["provider"] == "openai":
            if not isinstance(spec.get("reasoning_effort"), str):
                raise ValueError(f"{name}: OpenAI conditions need reasoning_effort.")
        else:
            raise ValueError(f"{name}: unknown provider {spec['provider']}.")
        key = (spec["model_alias"], spec["profile"])
        if key in outputs:
            raise ValueError(f"{name}: another condition writes the same model/profile output folder.")
        outputs.add(key)
    return config


def stratified_sample(rows, count, seed):
    """Equal number of records per category, chosen reproducibly; keeps dataset order."""
    groups = defaultdict(list)
    for row in rows:
        groups[row.get("category", "all")].append(row)
    if count % len(groups):
        raise ValueError(f"--sample must be a multiple of the {len(groups)} categories.")
    per, rng, chosen = count // len(groups), random.Random(seed), set()
    for category in sorted(groups):
        members = sorted(groups[category], key=lambda row: row["id"])
        if len(members) < per:
            raise ValueError(f"Category {category} has only {len(members)} records.")
        chosen.update(row["id"] for row in rng.sample(members, per))
    return [row for row in rows if row["id"] in chosen]


def anthropic_params(spec, messages, max_tokens):
    params = {"model": spec["model_id"], "max_tokens": max_tokens,
              "messages": [m for m in messages if m["role"] == "user"],
              "thinking": {"type": spec["thinking"]}, "output_config": {"effort": spec["effort"]}}
    system = [m["content"] for m in messages if m["role"] == "system"]
    if system:
        params["system"] = system[0]
    return params


def openai_body(spec, messages, max_tokens):
    return {"model": spec["model_id"], "input": [dict(m) for m in messages],
            "reasoning": {"effort": spec["reasoning_effort"]}, "max_output_tokens": max_tokens,
            "store": False}


def request_line(spec, custom_id, messages, max_tokens):
    if spec["provider"] == "anthropic":
        return {"custom_id": custom_id, "params": anthropic_params(spec, messages, max_tokens)}
    return {"custom_id": custom_id, "method": "POST", "url": "/v1/responses",
            "body": openai_body(spec, messages, max_tokens)}


def unit_name(spec, prompt_alias, rep):
    return f"{spec['model_alias']}__{spec['profile']}__{prompt_alias}/seed-{rep}"


def build_plan(config, rows, conditions, prompt_texts, reps, data_sha, code_sha):
    """One unit = one output file (condition x prompt x repetition); one entry = one API request."""
    units, entries = {}, []
    for condition in conditions:
        spec = config["conditions"][condition]
        for alias, prompt in prompt_texts.items():
            for rep in reps:
                identity = {"condition": condition, "spec": spec, "max_output_tokens": config["max_output_tokens"],
                            "prompt_alias": alias, "prompt_sha256": digest(prompt.encode()),
                            "data_sha256": data_sha, "code_sha256": code_sha, "repetition": rep}
                name = unit_name(spec, alias, rep)
                units[name] = {"run_id": digest(canonical(identity).encode()), **identity}
                for row in rows:
                    entries.append({"custom_id": f"q{len(entries):06d}", "condition": condition,
                                    "unit": name, "id": row["id"]})
    return units, entries


# ---------------------------------------------------------------- result parsing (pure functions)

def parse_anthropic(raw):
    result = raw["result"]
    if result["type"] != "succeeded":
        return {"ok": False, "error": result}
    message = result["message"]
    blocks = message.get("content", [])
    stop = message.get("stop_reason")
    usage = message.get("usage") or {}
    return {"ok": True, "response": "".join(b["text"] for b in blocks if b.get("type") == "text").strip(),
            "finish_reason": ANTHROPIC_FINISH.get(stop, stop), "stop_reason": stop,
            "stop_details": message.get("stop_details"), "refusal": None,
            "thinking_blocks": sum(b.get("type") in {"thinking", "redacted_thinking"} for b in blocks),
            "reasoning_tokens": None, "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"), "usage": usage,
            "model_returned": message.get("model"), "response_id": message.get("id"), "request_id": None}


def parse_openai(line):
    response = line.get("response")
    if line.get("error") or not response or response.get("status_code") != 200:
        return {"ok": False, "error": line.get("error") or response}
    body = response["body"]
    texts, refusals, reasoning_items = [], [], 0
    for item in body.get("output", []):
        if item.get("type") == "reasoning":
            reasoning_items += 1
        elif item.get("type") == "message":
            for content in item.get("content", []):
                if content.get("type") == "output_text":
                    texts.append(content["text"])
                elif content.get("type") == "refusal":
                    refusals.append(content.get("refusal", ""))
    status = body.get("status")
    reason = (body.get("incomplete_details") or {}).get("reason")
    if status == "completed":
        finish = "refusal" if refusals and not texts else "stop"
    else:
        finish = "length" if reason == "max_output_tokens" else (reason or status)
    usage = body.get("usage") or {}
    return {"ok": True, "response": "".join(texts).strip(), "finish_reason": finish, "stop_reason": status,
            "stop_details": body.get("incomplete_details"), "refusal": "\n".join(refusals) or None,
            "thinking_blocks": reasoning_items,
            "reasoning_tokens": (usage.get("output_tokens_details") or {}).get("reasoning_tokens"),
            "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
            "usage": usage, "model_returned": body.get("model"), "response_id": body.get("id"),
            "request_id": response.get("request_id")}


def output_row(unit, entry, row, prompt, parsed, batch_id):
    messages = render_messages(prompt, row)
    return {"run_id": unit["run_id"], "id": row["id"], "model_alias": unit["spec"]["model_alias"],
            "seed": unit["repetition"], "effective_seed": None, "input": row,
            "prompt": render_prompt(prompt, row), "messages": messages, "rendered_chat": None,
            "raw_response": parsed["response"], "response": parsed["response"], "reasoning": "",
            "unfinished_reasoning": False, "input_tokens": parsed["input_tokens"],
            "output_tokens": parsed["output_tokens"], "reasoning_tokens": parsed["reasoning_tokens"],
            "thinking_blocks": parsed["thinking_blocks"], "finish_reason": parsed["finish_reason"],
            "stop_reason": parsed["stop_reason"], "stop_details": parsed["stop_details"],
            "refusal": parsed["refusal"], "provider": unit["spec"]["provider"],
            "model_id": unit["spec"]["model_id"], "model_returned": parsed["model_returned"],
            "response_id": parsed["response_id"], "request_id": parsed["request_id"],
            "batch_id": batch_id, "custom_id": entry["custom_id"], "usage": parsed["usage"]}


# ---------------------------------------------------------------- provider clients (imported lazily)

def anthropic_client():
    import anthropic
    return anthropic.Anthropic()


def openai_client():
    import openai
    return openai.OpenAI()


def submit_file(provider, path, bundle, condition):
    lines = read_jsonl(path)
    if provider == "anthropic":
        batch = anthropic_client().messages.batches.create(requests=lines)
    else:
        client = openai_client()
        with Path(path).open("rb") as stream:
            uploaded = client.files.create(file=stream, purpose="batch")
        batch = client.batches.create(input_file_id=uploaded.id, endpoint="/v1/responses",
                                      completion_window="24h",
                                      metadata={"bundle": bundle.name, "condition": condition})
    return {"provider": provider, "batch_id": batch.id, "request_file": Path(path).name,
            "requests": len(lines), "submitted_at": now()}


def batch_status(record):
    if record["provider"] == "anthropic":
        batch = anthropic_client().messages.batches.retrieve(record["batch_id"])
        return batch.processing_status, batch.request_counts.to_dict()
    batch = openai_client().batches.retrieve(record["batch_id"])
    return batch.status, batch.request_counts.to_dict() if batch.request_counts else {}


def download(record):
    """Return raw result lines for one batch."""
    if record["provider"] == "anthropic":
        return [result.to_dict() for result in anthropic_client().messages.batches.results(record["batch_id"])]
    client = openai_client()
    batch = client.batches.retrieve(record["batch_id"])
    lines = []
    for file_id in (batch.output_file_id, batch.error_file_id):
        if file_id:
            lines += [json.loads(line) for line in client.files.content(file_id).text.splitlines() if line.strip()]
    return lines


# ---------------------------------------------------------------- commands

def cmd_prepare(args):
    config = load_api_config(args.config)
    unknown = set(args.conditions) - set(config["conditions"])
    if unknown:
        raise SystemExit(f"Unknown conditions: {sorted(unknown)}")
    rows = load_data(args.data)
    if args.sample:
        rows = stratified_sample(rows, args.sample, args.sample_seed)
    reps = args.reps if args.reps is not None else config["repetitions"]
    if not set(reps) <= set(config["repetitions"]):
        raise SystemExit("Repetitions must come from the config.")
    prompt_texts = {alias: load_prompt(ROOT / "prompts" / PROMPTS[alias]) for alias in args.prompts}
    for prompt in prompt_texts.values():
        for row in rows:
            render_messages(prompt, row)
    data_text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    code_sha = digest(canonical({f: digest((ROOT / f).read_bytes()) for f in CODE_FILES}).encode())
    units, entries = build_plan(config, rows, args.conditions, prompt_texts, reps,
                                digest(data_text.encode()), code_sha)
    by_id = {row["id"]: row for row in rows}
    requests = defaultdict(list)
    for entry in entries:
        unit = units[entry["unit"]]
        messages = render_messages(prompt_texts[unit["prompt_alias"]], by_id[entry["id"]])
        requests[entry["condition"]].append(
            request_line(unit["spec"], entry["custom_id"], messages, config["max_output_tokens"]))
    summary = {"records": len(rows), "conditions": args.conditions, "prompts": args.prompts,
               "repetitions": reps, "output_files": len(units), "requests": len(entries),
               "requests_per_condition": {c: len(r) for c, r in requests.items()},
               "approx_input_tokens_per_condition": {
                   c: sum(len(json.dumps(r)) for r in reqs) // 4 for c, reqs in requests.items()}}
    if args.dry_run:
        print(json.dumps(summary, indent=2))
        for condition, reqs in requests.items():
            print(f"\nFirst {condition} request:\n" + json.dumps(reqs[0], indent=2, ensure_ascii=False))
        return
    label = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-api-" + uuid.uuid4().hex[:8]
    bundle = Path(args.output_root) / label
    for sub in ("requests", "prompts", "configs", "code", "raw", "outputs"):
        (bundle / sub).mkdir(parents=True)
    (bundle / "input.jsonl").write_text(data_text, encoding="utf-8", newline="\n")
    for alias in args.prompts:
        shutil.copyfile(ROOT / "prompts" / PROMPTS[alias], bundle / "prompts" / Path(PROMPTS[alias]).name)
    shutil.copyfile(args.config, bundle / "configs" / Path(args.config).name)
    for name in CODE_FILES:
        (bundle / "code" / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, bundle / "code" / name)
    for condition, reqs in requests.items():
        write_jsonl(bundle / "requests" / f"{condition}.jsonl", reqs)
    write_json(bundle / "plan.json", {"created_at": now(), "settings_status": config["settings_status"],
                                      "prompt_files": {a: Path(PROMPTS[a]).name for a in args.prompts},
                                      "prompt_sources": {a: f"prompts/{PROMPTS[a]}" for a in args.prompts},
                                      "sample": {"count": args.sample, "seed": args.sample_seed},
                                      **summary, "units": units, "entries": entries})
    write_json(bundle / "batches.json", {})
    print(json.dumps({"bundle": str(bundle), **summary}, indent=2))


def load_bundle(path):
    bundle = Path(path)
    return bundle, read_json(bundle / "plan.json"), read_json(bundle / "batches.json")


def cmd_submit(args):
    bundle, plan, batches = load_bundle(args.bundle)
    for condition in plan["conditions"]:
        if batches.get(condition):
            print(f"{condition}: already submitted ({batches[condition][-1]['batch_id']}); skipping.")
            continue
        provider = plan["units"][next(e["unit"] for e in plan["entries"] if e["condition"] == condition)]["spec"]["provider"]
        record = submit_file(provider, bundle / "requests" / f"{condition}.jsonl", bundle, condition)
        batches[condition] = [record]
        write_json(bundle / "batches.json", batches)  # saved per batch so a crash never double-submits
        print(f"{condition}: submitted {record['requests']} requests as {record['batch_id']}")


def cmd_status(args):
    _, _, batches = load_bundle(args.bundle)
    if not batches:
        print("Nothing submitted yet.")
    for condition, records in batches.items():
        for record in records:
            status, counts = batch_status(record)
            print(f"{condition} {record['batch_id']} ({record['request_file']}): {status} {counts}")


def cmd_collect(args):
    bundle, plan, batches = load_bundle(args.bundle)
    for condition, records in batches.items():
        for record in records:
            status, _ = batch_status(record)
            if status not in TERMINAL[record["provider"]]:
                raise SystemExit(f"{condition} {record['batch_id']} is still {status}; run collect later.")
    parsed, batch_of = {}, {}
    for condition, records in batches.items():
        raw_lines = []
        for record in records:  # later (retry) batches override earlier failures
            lines = download(record)
            raw_lines += lines
            parse = parse_anthropic if record["provider"] == "anthropic" else parse_openai
            for line in lines:
                result = parse(line)
                if result["ok"] or not parsed.get(line["custom_id"], {}).get("ok"):
                    parsed[line["custom_id"]], batch_of[line["custom_id"]] = result, record["batch_id"]
        write_jsonl(bundle / "raw" / f"{condition}.jsonl", raw_lines)
    rows = {row["id"]: row for row in read_jsonl(bundle / "input.jsonl")}
    prompts = {alias: load_prompt(bundle / "prompts" / name) for alias, name in plan["prompt_files"].items()}
    by_unit, failed = defaultdict(list), []
    for entry in plan["entries"]:
        if entry["condition"] not in batches:
            continue
        result = parsed.get(entry["custom_id"], {"ok": False, "error": "missing from batch results"})
        if not result["ok"]:
            failed.append({**entry, "error": result["error"]})
            continue
        unit = plan["units"][entry["unit"]]
        by_unit[entry["unit"]].append(output_row(unit, entry, rows[entry["id"]], prompts[unit["prompt_alias"]],
                                                 result, batch_of[entry["custom_id"]]))
    finish_counts = defaultdict(int)
    for name, out_rows in by_unit.items():
        unit = plan["units"][name]
        path = bundle / "outputs" / f"{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(path, out_rows)
        write_json(path.with_suffix(".manifest.json"), {
            **unit, "model_alias": unit["spec"]["model_alias"], "settings_status": plan["settings_status"],
            "provider": unit["spec"]["provider"], "batch_ids": sorted({r["batch_id"] for r in out_rows}),
            "expected_rows": plan["records"], "written_rows": len(out_rows), "collected_at": now()})
        for out in out_rows:
            finish_counts[out["finish_reason"]] += 1
    write_json(bundle / "failed.json", failed)
    print(json.dumps({"output_files": len(by_unit), "rows_written": sum(map(len, by_unit.values())),
                      "failed": len(failed), "finish_reasons": dict(finish_counts)}, indent=2))
    if failed:
        print("Failed requests are listed in failed.json; resubmit them with: retry " + str(bundle))


def cmd_retry(args):
    bundle, plan, batches = load_bundle(args.bundle)
    failed = read_json(bundle / "failed.json") if (bundle / "failed.json").exists() else []
    if not failed:
        raise SystemExit("No failed requests recorded; run collect first.")
    for condition in sorted({f["condition"] for f in failed}):
        ids = {f["custom_id"] for f in failed if f["condition"] == condition}
        lines = [line for line in read_jsonl(bundle / "requests" / f"{condition}.jsonl") if line["custom_id"] in ids]
        path = bundle / "requests" / f"{condition}.retry-{len(batches[condition])}.jsonl"
        write_jsonl(path, lines)
        provider = batches[condition][0]["provider"]
        batches[condition].append(submit_file(provider, path, bundle, condition))
        write_json(bundle / "batches.json", batches)
        print(f"{condition}: resubmitted {len(lines)} failed requests as {batches[condition][-1]['batch_id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Freeze inputs and write batch request files (no network)")
    prepare.add_argument("--data", type=Path, required=True)
    prepare.add_argument("--conditions", nargs="+", required=True)
    prepare.add_argument("--prompts", nargs="+", choices=list(PROMPTS), default=list(PROMPTS))
    prepare.add_argument("--reps", nargs="+", type=int, help="Repetition indexes (default: all in config)")
    prepare.add_argument("--sample", type=int, help="Stratified subset size (equal per category)")
    prepare.add_argument("--sample-seed", type=int, default=20261104)
    prepare.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    prepare.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    prepare.add_argument("--dry-run", action="store_true", help="Print the plan and sample requests only")
    prepare.set_defaults(func=cmd_prepare)
    for name, func, text in (("submit", cmd_submit, "Upload batches (needs API keys)"),
                             ("status", cmd_status, "Show batch progress"),
                             ("collect", cmd_collect, "Download results and write outputs"),
                             ("retry", cmd_retry, "Resubmit failed requests")):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("bundle", type=Path)
        sub.set_defaults(func=func)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
