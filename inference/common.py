"""Dependency-free input validation and experiment identity."""

import hashlib
import json
from pathlib import Path
from string import Formatter

ROOT = Path(__file__).resolve().parents[1]
RECOMMENDED_CONFIGS = {
    "qwen3-8b": "inference_recommended_qwen.json",
    "llama31-8b": "inference_recommended_llama.json",
    "gemma4-12b": "inference_recommended_gemma.json",
    "gemma4-31b": "inference_recommended_gemma.json",
}


def recommended_config_path(model_alias):
    """Return the model-specific config selected for ordinary future runs."""
    try:
        filename = RECOMMENDED_CONFIGS[model_alias]
    except KeyError as exc:
        raise ValueError(f"No recommended config for model: {model_alias}") from exc
    return ROOT / "configs" / filename


def digest(value):
    return hashlib.sha256(value).hexdigest()


def adapter_chain(adapter):
    """sha256s of the adapters a DPO adapter was trained on top of, in merge order (the SFT adapter,
    then earlier DPO adapters), from the run_manifest.json next to it; None for any other adapter."""
    manifest = Path(adapter).resolve().parent / "run_manifest.json"
    if not manifest.is_file():
        return None
    run = json.loads(manifest.read_text())
    if run.get("sft_adapter") is None:
        return None
    return [run["sft_adapter"]["adapter_sha256"]] + [a["adapter_sha256"] for a in run.get("merged_adapters", [])]


def adapter_stack_identity(model_id, adapter=None, merge_adapter=None):
    """Identity of the LoRA adapters a run applies: {} for the base model, else content hashes.

    merge_adapter (one path or a list) is merged into the base weights in order before adapter is
    applied on top, as for a DPO adapter trained on the merged SFT model (training/dpo_lora.py), or
    on SFT + earlier DPO adapters in later DPO iterations. A DPO adapter's adapter_config still names
    the base model, so its run folder's run_manifest.json (next to final_adapter/ or checkpoint-N/)
    is used to require exactly the stack it was trained on, for the top adapter and for every DPO
    adapter in the merged stack. Raises ValueError for a stack that does not match.
    """
    merged = [] if merge_adapter is None else list(merge_adapter) if isinstance(merge_adapter, (list, tuple)) \
        else [merge_adapter]
    if merged and adapter is None:
        raise ValueError("--merge-adapter needs --adapter (pass a single adapter as --adapter)")
    def ident(path):
        config = json.loads((Path(path) / "adapter_config.json").read_text())
        if config.get("base_model_name_or_path") != model_id:
            raise ValueError(f"Adapter {path} was trained on {config.get('base_model_name_or_path')}, not {model_id}")
        # Identified by content, not location, so a copied adapter keeps the same run identity.
        return {"adapter_sha256": digest((Path(path) / "adapter_model.safetensors").read_bytes()),
                "adapter_config_sha256": digest((Path(path) / "adapter_config.json").read_bytes())}
    merged_ids = [ident(path) for path in merged]
    identity = {}
    if len(merged_ids) == 1:
        identity["merged_adapter"] = merged_ids[0]
    elif merged_ids:
        identity["merged_adapters"] = merged_ids
    if adapter is not None:
        identity["adapter"] = ident(adapter)
    stack = list(merged) + ([adapter] if adapter is not None else [])
    for i, path in enumerate(stack):
        chain = adapter_chain(path)
        if chain is None:
            continue
        below = [m["adapter_sha256"] for m in merged_ids[:i]]
        if not below:
            raise ValueError(f"{path} was trained on top of a merged SFT adapter "
                             f"({Path(path).resolve().parent / 'run_manifest.json'}); pass that adapter as --merge-adapter")
        if below != chain:
            raise ValueError(f"The --merge-adapter stack under {path} is not the SFT adapter (plus {len(chain) - 1} "
                             f"earlier DPO adapters, in order) it was trained on "
                             f"(see {Path(path).resolve().parent / 'run_manifest.json'})")
    return identity


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def load_config(path):
    config = json.loads(Path(path).read_text())
    generation = config["generation"]
    if generation["do_sample"] is not True or generation["temperature"] <= 0:
        raise ValueError("Five-seed stability runs require stochastic sampling.")
    if not 0 < generation["top_p"] <= 1 or generation["top_k"] < 0:
        raise ValueError("Invalid top_p/top_k.")
    if not 0 <= generation["min_p"] <= 1 or generation["repetition_penalty"] <= 0:
        raise ValueError("Invalid min_p/repetition_penalty.")
    if not 0 < generation["max_new_tokens"] < config["max_sequence_tokens"]:
        raise ValueError("Output budget must fit the configured sequence length.")
    seeds = config["seeds"]
    if not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be distinct nonnegative integers.")
    defaults = config["default_models"]
    if not defaults or len(set(defaults)) != len(defaults) or any(m not in config["models"] for m in defaults):
        raise ValueError("default_models must contain known, distinct model aliases.")
    for alias, model in config["models"].items():
        if model["gpu_type"] not in {"rtxa5000", "rtxa6000"}:
            raise ValueError(f"Unsupported Nexus GPU type for {alias}.")
        if model["dtype"] != "bfloat16":
            raise ValueError(f"This runner currently supports only bfloat16 compute: {alias}.")
        if model["quantization"] not in {"none", "bnb-nf4"}:
            raise ValueError(f"Unsupported quantization for {alias}.")
        if model["loader"] not in {"causal", "multimodal"}:
            raise ValueError(f"Unsupported loader for {alias}.")
    return config


def validate_snapshot_cache(cache, spec):
    """Fail before sbatch if any pinned weight shard has not finished downloading."""
    snapshot = Path(cache) / ("models--" + spec["model_id"].replace("/", "--")) / "snapshots" / spec["revision"]
    index = snapshot / "model.safetensors.index.json"
    weights = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {"model.safetensors"}
    for name in {"config.json", "tokenizer_config.json", "tokenizer.json"} | weights:
        path = snapshot / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Checkpoint not prepared: {path}. Run the CPU preparation job first.")
    return snapshot


def load_data(path):
    """Load JSON arrays or JSONL with unique IDs, preserving all extra fields."""
    text = Path(path).read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        candidates = enumerate(json.loads(text), 1)
    else:
        candidates = ((number, json.loads(line)) for number, line in enumerate(text.splitlines(), 1)
                      if line.strip())
    rows, seen = [], set()
    for number, row in candidates:
        if not isinstance(row, dict):
            raise ValueError(f"Record {number} must be a JSON object.")
        for key in ("id", "context", "question"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Line {number}: {key} must be a nonempty string.")
        if row["id"] in seen:
            raise ValueError(f"Duplicate example id: {row['id']}")
        seen.add(row["id"])
        rows.append(row)
    if not rows:
        raise ValueError("Dataset is empty.")
    return rows


def load_prompt(path):
    prompt = Path(path).read_text()
    messages = prompt_templates(prompt)
    fields = {field for message in messages
              for _, field, _, _ in Formatter().parse(message["content"]) if field is not None}
    if fields not in ({"context", "question"}, {"title", "context", "question"}):
        raise ValueError("Prompt must use {context} and {question}, with optional {title} only.")
    return prompt


def prompt_templates(prompt):
    """Plain text is one user message; a JSON array preserves explicit roles."""
    if not prompt.lstrip().startswith("["):
        return [{"role": "user", "content": prompt}]
    messages = json.loads(prompt)
    if (not isinstance(messages, list) or len(messages) != 2
            or any(not isinstance(m, dict) or set(m) != {"role", "content"}
                   or not isinstance(m["content"], str) or not m["content"].strip() for m in messages)
            or [m["role"] for m in messages] != ["system", "user"]):
        raise ValueError("Structured prompts require one system message followed by one user message.")
    return messages


def render_messages(prompt, row):
    """Render approved input fields while preserving the system/user boundary."""
    messages = prompt_templates(prompt)
    fields = {field for message in messages
              for _, field, _, _ in Formatter().parse(message["content"]) if field is not None}
    if "title" in fields and (not isinstance(row.get("title"), str) or not row["title"].strip()):
        raise ValueError(f"Example {row['id']} requires a nonempty title for this prompt.")
    return [{"role": m["role"], "content": m["content"].format(
        context=row["context"], question=row["question"], title=row.get("title", ""))} for m in messages]


def render_prompt(prompt, row):
    """Readable audit text; the model receives render_messages, not role labels."""
    messages = render_messages(prompt, row)
    if len(messages) == 1:
        return messages[0]["content"]
    return "\n\n".join(m["role"].upper() + ":\n" + m["content"] for m in messages)


def sample_seed(seed, example_id):
    # Stable across ordering, resume, processes, and Python's randomized hash seed.
    return int(digest(canonical([seed, example_id]).encode())[:8], 16)


def parse_response(raw, family, thinking=False):
    """Keep raw output separately; never treat an unfinished thought as an answer."""
    if family == "qwen3-8b":
        if "</think>" in raw:
            thought, answer = raw.split("</think>", 1)
            return answer.strip(), thought.removeprefix("<think>").strip(), False
        if thinking or "<think>" in raw:
            return "", raw.removeprefix("<think>").strip(), True
    if family.startswith("gemma4-"):
        if "<|channel>thought" in raw:
            _, content = raw.split("<|channel>thought", 1)
            if "<channel|>" not in content:
                return "", content.strip(), True
            thought, answer = content.split("<channel|>", 1)
            return answer.strip(), thought.strip(), False
    return raw.strip(), "", False


def completed_rows(path, run_id):
    """Reject mixed runs and duplicates. Repair only an interrupted final write."""
    path = Path(path)
    if not path.exists():
        return set()
    seen = set()
    with path.open("r+b") as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                stream.truncate(start)
                break
            row = json.loads(line)
            if row["run_id"] != run_id:
                raise ValueError(f"Refusing to mix different runs in {path}.")
            if row["id"] in seen:
                raise ValueError(f"Duplicate output id in {path}: {row['id']}")
            seen.add(row["id"])
    return seen
