"""Checks that the vLLM runs of the DPO models use the models that were trained.

weights MERGED_DIR BASE_SNAPSHOT SFT_ADAPTER
    Tensor by tensor, without loading a whole model: the merged checkpoint has exactly the base
    model's tensor names, shapes and dtypes; every tensor the SFT adapter targets equals
    base + (alpha/r) * B @ A (computed in float32; allowed error: one bfloat16 step of the result
    plus one of the update, which PEFT rounds before adding) and differs from base; every other tensor is bit-identical to base.

engine OUT.jsonl --model-id ID --revision SHA --loader causal|multimodal --merge-adapter SFT
       --adapter DPO [--limit 20] [--max-new-tokens 1280]
    Greedy answers from Hugging Face transformers with the team's loading (inference.run: bfloat16
    base, merge the SFT adapter, apply the DPO adapter unmerged) to the first N IFEval prompts,
    rendered with the base chat template and enable_thinking=False exactly as lm-eval does. Compare
    against lm-eval/vLLM's samples for the same prompts with `compare`.

compare OUT.jsonl VLLM_SAMPLES.jsonl
    Prompt-by-prompt: identical rendered prompts, identical answers, and the shared prefix length.

weights runs on CPU in a few GB of RAM; engine needs one GPU and PYTHONPATH at a repo checkout.
"""

import argparse
import json
import sys
from pathlib import Path


def tensor_index(folder):
    """{tensor name: file} for a safetensors checkpoint folder (sharded or single file)."""
    folder = Path(folder)
    index = folder / "model.safetensors.index.json"
    if index.exists():
        return {k: folder / v for k, v in json.loads(index.read_text())["weight_map"].items()}
    from safetensors import safe_open
    out = {}
    for f in sorted(folder.glob("*.safetensors")):
        with safe_open(str(f), "pt") as h:
            out.update({k: f for k in h.keys()})
    return out


def check_weights(args):
    import torch
    from safetensors import safe_open
    merged, base = tensor_index(args.merged), tensor_index(args.base)
    config = json.loads((args.adapter / "adapter_config.json").read_text())
    if config.get("use_rslora") or config.get("use_dora"):
        sys.exit("rsLoRA/DoRA adapters are not handled")
    scale = config["lora_alpha"] / config["r"]
    lora = {}
    with safe_open(str(args.adapter / "adapter_model.safetensors"), "pt") as h:
        for k in h.keys():
            module, part = k.split(".lora_")
            lora.setdefault(module.removeprefix("base_model.model."), {})[part.split(".")[0]] = h.get_tensor(k)
    targets = {m + ".weight": ab for m, ab in lora.items()}
    problems = []
    if set(merged) != set(base):
        problems.append(f"tensor names differ: {len(set(merged) - set(base))} only in merged "
                        f"(e.g. {sorted(set(merged) - set(base))[:3]}), {len(set(base) - set(merged))} only in base "
                        f"(e.g. {sorted(set(base) - set(merged))[:3]})")
    missing = sorted(set(targets) - set(base))
    if missing:
        problems.append(f"{len(missing)} adapter modules not in the base checkpoint (e.g. {missing[:3]})")
    handles = {}
    def get(path, name):
        if path not in handles:
            handles[path] = safe_open(str(path), "pt")
        return handles[path].get_tensor(name)
    checked_targets = identical_other = 0
    worst = {"ulps_over_1": 0, "max_abs_err": 0.0, "unchanged_targets": 0}
    for name in sorted(set(merged) & set(base)):
        m, b = get(merged[name], name), get(base[name], name)
        if m.shape != b.shape or m.dtype != b.dtype:
            problems.append(f"{name}: merged {tuple(m.shape)} {m.dtype} vs base {tuple(b.shape)} {b.dtype}")
            continue
        if name in targets:
            ab = targets[name]
            delta = (ab["B"].float() @ ab["A"].float()) * scale
            expected = (b.float() + delta).to(b.dtype)
            err = (m.float() - expected.float()).abs()
            # PEFT rounds B @ A * scale to bfloat16 before adding it, so allow one bfloat16 step of the
            # result plus one of the update.
            tol = (expected.float().abs() + delta.abs()) * 2.0 ** -7 + 2.0 ** -133
            worst["ulps_over_1"] += int((err > tol).sum())
            worst["max_abs_err"] = max(worst["max_abs_err"], float(err.max()))
            if torch.equal(m, b):
                worst["unchanged_targets"] += 1
            checked_targets += 1
        elif torch.equal(m, b):
            identical_other += 1
        else:
            problems.append(f"{name}: not targeted by the adapter but differs from base")
    if checked_targets != len(targets):
        problems.append(f"checked {checked_targets} of {len(targets)} adapter-targeted tensors")
    if worst["unchanged_targets"]:
        problems.append(f"{worst['unchanged_targets']} targeted tensors equal base (merge did nothing there)")
    if worst["ulps_over_1"]:
        problems.append(f"{worst['ulps_over_1']} targeted values outside the bfloat16 rounding tolerance "
                        f"(max abs error {worst['max_abs_err']:.3g})")
    report = {"merged": str(args.merged), "tensors": len(merged), "adapter_targets_checked": checked_targets,
              "other_tensors_bit_identical": identical_other, "lora_scale": scale,
              "max_abs_err_targets": worst["max_abs_err"], "problems": problems,
              "verdict": "PASS" if not problems else "FAIL"}
    print(json.dumps(report, indent=2), flush=True)
    sys.exit(0 if not problems else 1)


def ifeval_prompts(limit):
    import datasets
    rows = datasets.load_dataset("google/IFEval", split="train")
    return [r["prompt"] for r in rows.select(range(limit))]


def check_engine(args):
    import torch
    import transformers
    from training.adapters import load_adapter, model_class
    spec = {"model_id": args.model_id, "revision": args.revision, "loader": args.loader}
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_id, revision=args.revision)
    model = model_class(spec).from_pretrained(args.model_id, revision=args.revision, dtype=torch.bfloat16,
                                              device_map="cuda").eval()
    for path in args.merge_adapter:
        model = load_adapter(model, path, merge=True).eval()
    model = load_adapter(model, args.adapter).eval()
    prompts = ifeval_prompts(args.limit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as out:
        for i, prompt in enumerate(prompts):
            text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False)
            ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda")
            with torch.no_grad():
                gen = model.generate(**ids, do_sample=False, max_new_tokens=args.max_new_tokens)
            answer = tokenizer.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
            out.write(json.dumps({"doc_id": i, "prompt": text, "answer": answer}) + "\n")
            print(f"{i + 1}/{len(prompts)} done", flush=True)


def compare(args):
    ours = [json.loads(line) for line in open(args.ours, encoding="utf-8")]
    theirs = {}
    for line in open(args.vllm, encoding="utf-8"):
        row = json.loads(line)
        theirs[row["doc_id"]] = row
    same_prompt = same_answer = 0
    prefixes = []
    for row in ours:
        other = theirs.get(row["doc_id"])
        if other is None:
            continue
        prompt = other["arguments"]["gen_args_0"]["arg_0"] if "arguments" in other else None
        answer = other["resps"][0][0] if isinstance(other["resps"][0], list) else other["resps"][0]
        same_prompt += prompt == row["prompt"]
        same_answer += answer.strip() == row["answer"].strip()
        a, b = answer.strip(), row["answer"].strip()
        n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        prefixes.append(n / max(len(a), len(b), 1))
    print(json.dumps({"compared": len(prefixes), "identical_prompts": same_prompt, "identical_answers": same_answer,
                      "mean_shared_prefix_fraction": round(sum(prefixes) / max(len(prefixes), 1), 3)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("weights")
    w.add_argument("merged", type=Path)
    w.add_argument("base", type=Path)
    w.add_argument("adapter", type=Path)
    e = sub.add_parser("engine")
    e.add_argument("out", type=Path)
    e.add_argument("--model-id", required=True)
    e.add_argument("--revision", required=True)
    e.add_argument("--loader", choices=["causal", "multimodal"], required=True)
    e.add_argument("--merge-adapter", type=Path, action="append", required=True)
    e.add_argument("--adapter", type=Path, required=True)
    e.add_argument("--limit", type=int, default=20)
    e.add_argument("--max-new-tokens", type=int, default=1280)
    c = sub.add_parser("compare")
    c.add_argument("ours", type=Path)
    c.add_argument("vllm", type=Path)
    args = parser.parse_args()
    {"weights": check_weights, "engine": check_engine, "compare": compare}[args.cmd](args)


if __name__ == "__main__":
    main()
