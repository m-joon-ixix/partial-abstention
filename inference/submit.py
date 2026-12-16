"""Build a frozen run bundle and submit a throttled Slurm model/seed array."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

from .common import (ROOT, load_config, load_data, load_prompt, recommended_config_path,
                     render_prompt, validate_snapshot_cache)


def plan_arrays(models, seeds, specs, concurrency):
    """Group model/seed tasks by GPU size while respecting total concurrency."""
    groups = {}
    for model_index, model in enumerate(models):
        gpu = specs[model]["gpu_type"]
        groups.setdefault(gpu, []).extend(
            model_index * len(seeds) + seed_index for seed_index in range(len(seeds)))
    plans = []
    for group_index, (gpu, indices) in enumerate(groups.items()):
        slots = max(1, concurrency // len(groups) + (group_index < concurrency % len(groups)))
        plans.append({"gpu_type": gpu, "indices": indices,
                      "concurrency": min(slots, len(indices)),
                      "sequential": concurrency < len(groups)})
    return plans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--config", type=Path,
                        help="Explicit shared/custom config; default is each model's recommended config")
    parser.add_argument("--prompt", type=Path, default=ROOT / "prompts/evaluation/naive_prompt.txt")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--time", default="08:00:00")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    if args.execute:
        task = json.loads(args.execute.read_text())[args.index]
        # Run frozen code from the bundle, even if source is later edited or re-synced.
        os.chdir(task["code_root"])
        os.execv(sys.executable, [sys.executable, "-u", "-m", "inference.run", *task["args"]])
    if not args.data:
        parser.error("--data is required")
    project = Path(os.environ["PARTIAL_ABSTENTION_ROOT"])
    registry_config = load_config(ROOT / "configs/inference.json")
    rows = load_data(args.data)
    prompt = load_prompt(args.prompt)
    for row in rows[:args.limit] if args.limit is not None else rows:
        render_prompt(prompt, row)
    models = args.models or registry_config["default_models"]
    seeds = args.seeds if args.seeds is not None else registry_config["seeds"]
    if not 1 <= args.concurrency <= 4:
        parser.error("Concurrency must be between one and four (Nexus user GPU limit).")
    if not models or any(m not in registry_config["models"] for m in models) or len(set(models)) != len(models):
        parser.error("Unknown or duplicate model alias")
    if not seeds or any(s not in registry_config["seeds"] for s in seeds) or len(set(seeds)) != len(seeds):
        parser.error("Unknown or duplicate seed")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    config_by_model = {
        model: load_config(args.config or recommended_config_path(model)) for model in models
    }
    for model, config in config_by_model.items():
        if model not in config["models"]:
            parser.error(f"Config does not define model {model}")
        if any(seed not in config["seeds"] for seed in seeds):
            parser.error(f"A requested seed is not in the config for {model}")
    task_count = len(models) * len(seeds)
    specs = {model: config_by_model[model]["models"][model] for model in models}
    plans = plan_arrays(models, seeds, specs, args.concurrency)
    if args.dry_run:
        print(json.dumps({"models": models, "seeds": seeds, "jobs": task_count,
                          "concurrency": args.concurrency, "data": str(args.data.resolve()),
                          "configs": {model: {"file": (args.config or recommended_config_path(model)).name,
                                              "settings_status": config_by_model[model]["settings_status"],
                                              "generation": config_by_model[model]["generation"]}
                                      for model in models}, "arrays": plans}, indent=2))
        return
    cache = Path(os.environ.get("HF_HUB_CACHE", str(project / "models/hub")))
    for model in models:
        validate_snapshot_cache(cache, specs[model])
    label = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    bundle = project / "runs" / label
    code = bundle / "code"
    code.mkdir(parents=True)
    shutil.copytree(ROOT / "inference", code / "inference", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(args.data, bundle / "input.jsonl")
    config_dir = bundle / "configs"
    config_dir.mkdir()
    config_paths = {model: args.config or recommended_config_path(model) for model in models}
    for config_path in set(config_paths.values()):
        shutil.copyfile(config_path, config_dir / config_path.name)
    shutil.copyfile(args.prompt, bundle / "prompt.txt")
    tasks = []
    for model in models:
        for seed in seeds:
            cli = ["--model", model, "--seed", str(seed), "--data", str(bundle / "input.jsonl"),
                   "--config", str(config_dir / config_paths[model].name), "--prompt", str(bundle / "prompt.txt"),
                   "--output", str(bundle / "outputs" / model / f"seed-{seed}.jsonl")]
            if args.limit is not None:
                cli += ["--limit", str(args.limit)]
            tasks.append({"code_root": str(code), "args": cli})
    task_file = bundle / "tasks.json"
    task_file.write_text(json.dumps(tasks, indent=2) + "\n")
    logs = bundle / "logs"
    logs.mkdir()
    submissions = []
    for plan in plans:
        indices = ",".join(map(str, plan["indices"]))
        command = ["sbatch", "--parsable", f"--array={indices}%{plan['concurrency']}",
                   f"--gres=gpu:{plan['gpu_type']}:1", f"--time={args.time}",
                   f"--output={logs}/%A_%a.log"]
        if plan["sequential"] and submissions:
            previous = submissions[-1]["job_id"].split(";")[0]
            command.append(f"--dependency=afterany:{previous}")
        command += [str(ROOT / "jobs/nexus/generate.sbatch"), str(task_file)]
        job_id = subprocess.check_output(command, text=True).strip()
        submissions.append({"job_id": job_id, "command": command, **plan})
        # Preserve any successful submissions if a later group fails to submit.
        (bundle / "submission.json").write_text(json.dumps({"jobs": submissions}, indent=2) + "\n")
    print(json.dumps({"job_ids": [job["job_id"] for job in submissions],
                      "bundle": str(bundle), "tasks": task_count,
                      "configs": {model: {"file": config_paths[model].name,
                                           "settings_status": config_by_model[model]["settings_status"],
                                           "generation": config_by_model[model]["generation"]}
                                  for model in models}}, indent=2))


if __name__ == "__main__":
    main()
