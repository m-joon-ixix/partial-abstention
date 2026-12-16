"""Submit a frozen one-seed prompt/settings matrix for models of one GPU type."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import uuid

from .common import ROOT, load_config, load_data, load_prompt, render_prompt, validate_snapshot_cache

# The two prompt conditions of the report (paths under prompts/).
PROMPTS = {
    'naive': 'evaluation/naive_prompt.txt',
    'abstention': 'evaluation/naive_abstention.txt',
}
DEFAULT_PROMPTS = ('naive', 'abstention')
RECOMMENDED = {
    'qwen3-8b': 'inference_recommended_qwen.json',
    'llama31-8b': 'inference_recommended_llama.json',
    'gemma4-12b': 'inference_recommended_gemma.json',
    'gemma4-31b': 'inference_recommended_gemma.json',
}


def plan(models, profiles, seed, prompts=DEFAULT_PROMPTS):
    tasks = []
    for model in models:
        if model not in RECOMMENDED:
            raise ValueError(f'Unknown model: {model}')
        for profile in profiles:
            if profile not in {'shared', 'recommended'}:
                raise ValueError(f'Unknown profile: {profile}')
            config = ROOT / 'configs' / (RECOMMENDED[model] if profile == 'recommended' else 'inference.json')
            spec = load_config(config)
            if seed not in spec['seeds']:
                raise ValueError('Seed is absent from the config.')
            for prompt in prompts:
                tasks.append({'model': model, 'profile': profile, 'seed': seed,
                              'config': config, 'prompt': ROOT / 'prompts' / PROMPTS[prompt],
                              'prompt_alias': prompt, 'gpu_type': spec['models'][model]['gpu_type']})
    if len({task['gpu_type'] for task in tasks}) != 1:
        raise ValueError('Submit models requiring different GPUs as separate matrices.')
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--profiles', nargs='+', choices=['shared', 'recommended'], required=True)
    parser.add_argument('--prompts', nargs='+', choices=list(PROMPTS), default=list(DEFAULT_PROMPTS))
    parser.add_argument('--bundle', type=Path,
                        help='New bundle directory, relative to the project root; default is runs/LABEL')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--concurrency', type=int, default=2)
    parser.add_argument('--time', default='01:00:00')
    parser.add_argument('--afterok', nargs='+', default=[], help='Submit only after these Slurm jobs succeed')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if (not 1 <= args.concurrency <= 4 or len(set(args.models)) != len(args.models)
            or len(set(args.profiles)) != len(args.profiles) or len(set(args.prompts)) != len(args.prompts)):
        parser.error('Concurrency must be 1–4; models, profiles and prompts must not repeat.')
    rows = load_data(args.data)
    tasks = plan(args.models, args.profiles, args.seed, args.prompts)
    for task in tasks:
        prompt = load_prompt(task['prompt'])
        for row in rows:
            render_prompt(prompt, row)
    preview = {'models': args.models, 'profiles': args.profiles, 'prompts': args.prompts,
               'seed': args.seed, 'tasks': len(tasks), 'responses': len(tasks) * len(rows),
               'gpu_type': tasks[0]['gpu_type'], 'concurrency': args.concurrency, 'time': args.time}
    if args.dry_run:
        print(json.dumps(preview, indent=2))
        return
    project = Path(os.environ['PARTIAL_ABSTENTION_ROOT'])
    cache = Path(os.environ.get('HF_HUB_CACHE', project / 'models/hub'))
    for model in args.models:
        validate_snapshot_cache(cache, load_config(ROOT / 'configs/inference.json')['models'][model])
    label = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-matrix-' + uuid.uuid4().hex[:8]
    bundle = project / (args.bundle or Path('runs') / label)
    if bundle.exists():
        parser.error(f'Bundle already exists: {bundle}')
    code = bundle / 'code'
    code.mkdir(parents=True)
    shutil.copytree(ROOT / 'inference', code / 'inference', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(args.data, bundle / 'input.jsonl')
    (bundle / 'configs').mkdir()
    (bundle / 'prompts').mkdir()
    (bundle / 'logs').mkdir()
    for path in {task['config'] for task in tasks}:
        shutil.copyfile(path, bundle / 'configs' / path.name)
    for path in {task['prompt'] for task in tasks}:
        shutil.copyfile(path, bundle / 'prompts' / path.name)
    frozen = []
    for task in tasks:
        out = bundle / 'outputs' / f"{task['model']}__{task['profile']}__{task['prompt_alias']}" / f"seed-{args.seed}.jsonl"
        cli = ['--model', task['model'], '--seed', str(args.seed), '--data', str(bundle / 'input.jsonl'),
               '--config', str(bundle / 'configs' / task['config'].name),
               '--prompt', str(bundle / 'prompts' / task['prompt'].name), '--output', str(out)]
        frozen.append({'code_root': str(code), 'args': cli, 'model': task['model'],
                       'profile': task['profile'], 'prompt': task['prompt_alias']})
    task_file = bundle / 'tasks.json'
    task_file.write_text(json.dumps(frozen, indent=2) + '\n')
    command = ['sbatch', '--parsable', f'--array=0-{len(frozen)-1}%{args.concurrency}',
               f'--gres=gpu:{tasks[0]["gpu_type"]}:1', f'--time={args.time}',
               f'--output={bundle}/logs/%A_%a.log']
    if args.afterok:
        if any(not job.isdecimal() for job in args.afterok):
            parser.error('Dependency job IDs must contain only digits.')
        command += [f'--dependency=afterok:{":".join(args.afterok)}', '--kill-on-invalid-dep=yes']
    command += [str(ROOT / 'jobs/nexus/generate.sbatch'), str(task_file)]
    (bundle / 'submission.json').write_text(json.dumps({'state': 'prepared', 'command': command, **preview}, indent=2) + '\n')
    job = subprocess.check_output(command, text=True).strip()
    (bundle / 'submission.json').write_text(json.dumps({'state': 'submitted', 'job_id': job,
                                                        'command': command, **preview}, indent=2) + '\n')
    print(json.dumps({'job_id': job, 'bundle': str(bundle), **preview}, indent=2))


if __name__ == '__main__':
    main()
