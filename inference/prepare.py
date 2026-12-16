"""Download pinned HF snapshots on a CPU allocation, before allocating GPUs."""

import argparse
import json
import os
from pathlib import Path
import shutil

from .common import ROOT, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/inference.json")
    parser.add_argument("--models", nargs="+", help="Aliases; defaults to the config's default_models (the two 8B models)")
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    from huggingface_hub import HfApi, snapshot_download
    config = load_config(args.config)
    cache = Path(os.environ["HF_HUB_CACHE"])
    cache.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    errors = []
    # Independent models continue if Llama access is missing.
    for alias in args.models or config["default_models"]:
        spec = config["models"][alias]
        try:
            info = api.model_info(spec["model_id"], revision=spec["revision"], files_metadata=True)
            weights = [s for s in info.siblings if s.rfilename.endswith(".safetensors")]
            size = sum(s.size or 0 for s in weights)
            print(f"{alias}: {info.sha}, weights={size / 1e9:.2f} GB", flush=True)
            # Check authorization with a small file before any expensive transfer.
            from huggingface_hub import hf_hub_download
            hf_hub_download(spec["model_id"], "config.json", revision=spec["revision"])
            if args.metadata_only:
                continue
            if not os.environ.get("SLURM_JOB_ID"):
                raise RuntimeError("Weight downloads must run in a CPU Slurm allocation.")
            # Count missing blobs so reruns don't require space for already cached weights.
            missing = sum(s.size or 0 for s in weights if not
                          (cache / ("models--" + spec["model_id"].replace("/", "--")) /
                           "snapshots" / info.sha / s.rfilename).exists())
            if shutil.disk_usage(cache).free < missing + 8 * 1024**3:
                raise RuntimeError("Insufficient free disk space for checkpoint plus 8 GiB headroom.")
            path = snapshot_download(spec["model_id"], revision=spec["revision"], max_workers=2,
                                     allow_patterns=["*.json", "*.jinja", "*.txt", "*.model", "*.safetensors"])
            print(json.dumps({"model": alias, "snapshot": path}), flush=True)
        except Exception as exc:
            print(f"ERROR {alias}: {type(exc).__name__}: {exc}", flush=True)
            errors.append(alias)
    if errors:
        raise SystemExit("Preparation incomplete for: " + ", ".join(errors))


if __name__ == "__main__":
    main()
