"""Model loading shared by DPO sampling, DPO training and val generation.

* model_class: the transformers class for a config's "loader" ("causal" for text-only models such
  as Qwen3, the default; "multimodal" for Gemma 4, whose LoRA modules sit under
  model.language_model like in SFT training).
* load_adapter: PeftModel.from_pretrained, refusing an adapter that did not fully load. PEFT only
  warns when adapter keys do not match the model's module names and then leaves those LoRA B
  matrices at their zero init, which would silently drop (part of) the SFT or DPO update.
"""

from pathlib import Path


def model_class(spec):
    import transformers
    config = transformers.AutoConfig.from_pretrained(spec["model_id"], revision=spec["revision"])
    loader = spec.get("loader", "causal")
    auto = {"causal": transformers.AutoModelForCausalLM, "multimodal": transformers.AutoModelForMultimodalLM}
    if loader not in auto:
        raise ValueError(f"Unknown loader {loader!r}")
    return auto[loader]._model_mapping[type(config)]


def adapter_modules(path):
    """Module names (PEFT prefix included) that the adapter file holds LoRA weights for."""
    from safetensors import safe_open
    with safe_open(str(Path(path) / "adapter_model.safetensors"), "pt") as f:
        return {k.split(".lora_A")[0] for k in f.keys() if ".lora_A" in k}


def load_adapter(model, path, merge=False):
    """Load the LoRA adapter at `path` onto `model`; with merge=True, merge it into the weights.

    Raises unless the wrapped modules are exactly the adapter file's modules and every one of them
    has a nonzero B matrix after loading."""
    from peft import PeftModel
    expected = adapter_modules(path)
    if not expected:
        raise RuntimeError(f"{path}: adapter file has no LoRA weights")
    model = PeftModel.from_pretrained(model, str(path))
    nonzero = {}
    for name, param in model.named_parameters():
        if ".lora_B." in name:
            module = name.split(".lora_B")[0]
            nonzero[module] = nonzero.get(module, False) or bool(param.detach().abs().sum().item() > 0)
    missing, extra = expected - set(nonzero), set(nonzero) - expected
    zero = sorted(m for m, ok in nonzero.items() if not ok)
    if missing or extra or zero:
        raise RuntimeError(
            f"{path}: adapter did not load cleanly: {len(missing)} of its {len(expected)} modules not in the model "
            f"(e.g. {sorted(missing)[:2]}), {len(extra)} wrapped modules without weights (e.g. {sorted(extra)[:2]}), "
            f"{len(zero)} with an all-zero B matrix (e.g. {zero[:2]})")
    print(f"Adapter {path}: {len(expected)} LoRA modules loaded{', merged' if merge else ''}", flush=True)
    return model.merge_and_unload() if merge else model
