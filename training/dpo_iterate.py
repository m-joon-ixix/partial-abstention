"""Run DPO iterations end to end, without a human between them (driver for the Mac; Nexus does the
GPU work over ssh, Terra runs here in Docker).

Iteration k (policy k = SFT adapter merged, DPO-1..k-1 merged, DPO-k on top):
  1. train DPO-k on its pairs (iteration 1's job is already submitted; pass --iter1-job/--iter1-run)
  2. val answers from policy k (all 3,000 val questions, three generation jobs)
  3. Gemma 4 31B judges them (v3 rubric); score_v3 gives the val metrics
  4. stop rule, against the previous policy (SFT for k=1): stop when whole-question strict success
     improves by less than 1 point, or over-abstention or fabrication rises by more than 1 point and
     ends above the SFT model's rate, or after --max-iterations. (Until 2026-11-29 a 1-point rise
     stopped the loop even below the SFT rate; iteration 1 stopped under that rule and the user chose
     to continue: --continue-after 1 records that decision.)
  5. otherwise: sample 8 answers per question from policy k on that iteration's fresh train questions
     (a half of the questions no earlier iteration used; the last iteration also takes the halves no
     later iteration will use), Gemma labels every sample, and with --resample-k the questions whose
     samples show over-abstention or fabrication but no strictly correct answer get that many new
     samples (new seed, own bundle; such a question's pairs come only from them). Pairs are built and
     mixed (ratio from the fresh sets' error rates, kept exactly; at most --target-pairs), Terra confirms
     every chosen answer Gemma labeled, and DPO-(k+1) is trained with DPO-1..k merged under it.
When it stops, the final model is the policy with the best Gemma whole-question strict success; Terra
judges its answers on the fixed 1,000-question val subset (like the SFT baseline) and the report is
written to WORKDIR/report.md.

--policy picks the SFT model (default qwen3-8b, the run above). --policy gemma4-12b runs the same
loop from the Gemma 4 12B SFT adapter with its own configs and folders (outputs/dpo-gemma4-12b here,
$SFT_ROOT/dpo-gemma4-12b on Nexus), normally from its own Nexus checkout (--remote-source). Without
--iter1-job the driver also does iteration 1 itself: SFT val answers (when no --sft-val-terra is
given), then sample/label/pair/train from the SFT policy on the first of three fresh question parts.
--no-terra skips every Terra step (chosen answers keep their Gemma labels; no Terra val).

All-Terra recipe (user decision 2026-12-02; the flags below, defaults keep the older behavior):
  --pool all --pool-parts 4   every iteration samples all train questions (the same pool each round, new
                              answers from the current policy), split into category-balanced parts that
                              each get their own sampling jobs, bundle and Gemma job
  --ratio 3:2                 a fixed over_abstention:fabrication ratio every round (kept exactly; a
                              shortage cuts the larger kind), instead of one from the error rates
  --terra-both                Terra labels both answers of every pair; Gemma only screens candidates
  --fresh-pair-questions      (user decision 2026-12-04) iteration k's pairs leave out the questions earlier
                              iterations' pairs used; without --ratio the ratio is then the over-abstention:
                              fabrication error rates of the current policy's samples on the remaining questions
  --val-judge terra           the stop rule and the final choice use Terra on the fixed 1,000-question val
                              subset (as the SFT baseline) instead of Gemma on all 3,000
  --codex-homes A B --terra-tasks RUN_A RUN_B   Terra on several Codex logins at once (one task copy each;
                              copies need their own Docker subnets, e.g. outputs/harbor-tasks/judge2)
  --codex-fallback A B        Terra on one login at a time, in this order: when A stops on its usage limit, B
                              takes over; A is tried again an hour later (user's choice 2026-12-03: ~/.codex,
                              then ~/.codex-work)
  --name TAG                  prefix for this run's folders, pairs, runs and setups (TAG-iter2, ...)
  --iter1-terra-val BUNDLE    iteration 1's Terra val bundle, so its val answers are not generated again
  --objective errors          (user's goal, 2026-12-02: lower over-abstention and fabrication together) the
                              stop rule uses over_abstention + fabrication instead of strict success: stop
                              when the sum falls by less than 1 point (the rise check below is unchanged);
                              the final model is the policy with the lowest sum among those with neither rate
                              above SFT's (SFT itself if none), ties to higher strict success

State lives in WORKDIR/state.json, so rerunning the same command resumes where it stopped. Stop
gracefully: touch WORKDIR/STOP. If ssh to Nexus fails, the driver waits and retries every 5 minutes
(log in again with `ssh -fN <host>`).

Two ways to run it:
  * on the Mac (default): Nexus steps go over ssh, Terra runs here.
  * on Nexus (--on-cluster, as a CPU Slurm job: jobs/nexus/dpo/iterate.sbatch): everything runs there
    with no ssh, so a dropped Mac connection never stalls the GPU work. For each Terra step the driver
    writes TERRA_REQUEST in the bundle folder and waits for TERRA_DONE; the Mac side
    (`--terra-helper`) polls for requests over ssh, copies the bundle to the same path under its
    checkout, runs Terra, copies judge-v3/ back and writes TERRA_DONE. When the Nexus driver writes
    WORKDIR/FINISHED the helper copies the report back and exits.

    python -m training.dpo_iterate --remote-root /fs/nexus-scratch/$USER/sft \\
        --sft-val-terra outputs/dpo/eval/qwen3-8b-sft-val1000 \\
        --iter1-job 8630848 --iter1-run iter1-20261128-190326 --iter1-pairs outputs/dpo/pairs/iter1-3000.jsonl
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
GEMMA = ("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475")
# PREEMPTED is not final here: scavenger jobs are submitted with --requeue and come back.
FINAL_STATES = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "DEADLINE"}
DATA = ROOT / "outputs/dpo/data"  # pinned train/val splits, shared by every policy
# Per SFT model: configs, the SFT adapter under $SFT_ROOT, the output folder here and the folder under
# $SFT_ROOT on Nexus, extra Slurm options for its GPU jobs, and the sampling profile name for exports.
POLICIES = {
    "qwen3-8b": {"title": "Qwen3-8B", "sample_config": "configs/dpo_sample_qwen3_8b.json",
                 "train_config": "configs/dpo_lora_qwen3_8b.json",
                 "sft_adapter": "adapters/qwen3-8b-partial-abstention-lora", "out": "outputs/dpo", "remote": "dpo",
                 "slurm": {}, "profile": "dpo-t1p095"},
    "gemma4-12b": {"title": "Gemma 4 12B", "sample_config": "configs/dpo_sample_gemma4_12b.json",
                   "train_config": "configs/dpo_lora_gemma4_12b.json",
                   "sft_adapter": "adapters/gemma-4-12b-it-lora-sft", "out": "outputs/dpo-gemma4-12b",
                   "remote": "dpo-gemma4-12b", "profile": "dpo-t1p095k64",
                   # 12B in bf16 does not fit an A5000 (24 GB). Host RSS reached 27 GiB in the A6000 smoke test,
                   # over what qos=default allows (32G per job), so these jobs use qos=medium (64G, 2-day wall).
                   "slurm": {"sample": "--qos=medium --gres=gpu:rtxa6000:1 --mem=48G --time=24:00:00",
                             "generate": "--qos=medium --gres=gpu:rtxa6000:1 --mem=48G --time=12:00:00",
                             "train": "--qos=medium --gres=gpu:rtxa6000:1 --mem=64G --time=24:00:00"}},
}


class NeedsHuman(Exception):
    pass


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


class Driver:
    def __init__(self, args):
        self.a = args
        self.work = args.workdir.resolve()
        self.work.mkdir(parents=True, exist_ok=True)
        self.state_path = self.work / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"steps": {}}
        self.R = args.remote_root.rstrip("/")
        self.ssh_down_logged = False
        self.limited_at = {}  # --codex-fallback: login -> time of its last usage-limit stop
        self.P = POLICIES[args.policy]
        self.alias = args.policy
        self.out = ROOT / self.P["out"]  # samples/, bundles/, pairs/, eval/ of this policy
        self.RD = f"{self.R}/{self.P['remote']}"  # the same on Nexus (runs/, samples/, iterative/, ...)
        self.src = str(ROOT) if args.on_cluster else (args.remote_source or f"{self.R}/source")
        self.sample_config = ROOT / self.P["sample_config"]
        # Iteration 1 is either an outside run (--iter1-job) or done here like later iterations.
        self.first = 2 if args.iter1_job else 1
        self.tag = args.name or ""

    def it(self, k):
        """Name of iteration k in folders, pairs, runs and setups: iterK, or TAG-iterK with --name."""
        return f"{self.tag}-iter{k}" if self.tag else f"iter{k}"

    def remote_ids_dir(self):
        return f"{self.RD}/iterative" + (f"/{self.tag}" if self.tag else "")

    def setup(self, name):
        return f"{self.alias}-{name}__recommended__naive"

    def slurm(self, kind):
        return self.P["slurm"].get(kind, "")

    # ---------- plumbing ----------
    def log(self, msg):
        print(f"[dpo-iterate {datetime.now():%F %T}] {msg}", flush=True)

    def save(self):
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2) + "\n")
        tmp.replace(self.state_path)

    def step(self, name):
        return self.state["steps"].setdefault(name, {})

    def done(self, name):
        return self.state["steps"].get(name, {}).get("done", False)

    def mark(self, name, **info):
        self.step(name).update(info, done=True)
        self.save()

    def check_stop(self):
        if (self.work / "STOP").exists():
            self.log("STOP file found; exiting (rerun the same command to resume).")
            sys.exit(0)

    def nap(self, seconds):
        for _ in range(int(seconds // 30)):
            self.check_stop()
            time.sleep(30)

    def local(self, *cmd, out=None):
        """Run a repository command locally; stdout to `out` (a file) if given. Raises on failure."""
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        if out:
            Path(out).parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") if out else open(os.devnull, "w") as f:
            proc = subprocess.run([str(c) for c in cmd], cwd=ROOT, env=env, stdout=f, stderr=subprocess.PIPE, text=True)
        if proc.returncode:
            raise NeedsHuman(f"{' '.join(map(str, cmd))} failed: {proc.stderr[-2000:]}")

    def ssh(self, command):
        """Run a command on the Nexus login node; retries while ssh itself fails. Returns (code, stdout)."""
        if self.a.on_cluster:  # already on Nexus; keep the driver job's Slurm settings out of child jobs
            env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "SBATCH_", "SRUN_"))}
            proc = subprocess.run(["bash", "-c", command], capture_output=True, text=True, env=env)
            return proc.returncode, proc.stdout, proc.stderr
        while True:
            self.check_stop()
            proc = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", self.a.host, command],
                                  capture_output=True, text=True)
            if proc.returncode != 255:
                if self.ssh_down_logged:
                    self.log("ssh works again")
                self.ssh_down_logged = False
                return proc.returncode, proc.stdout, proc.stderr
            if not self.ssh_down_logged:
                self.log(f"ssh to {self.a.host} failed ({proc.stderr.strip()[-200:]}); retrying every 5 min. "
                         f"Log in again with: ssh -fN {self.a.host}")
                self.ssh_down_logged = True
            self.nap(300)

    def rsync(self, *args):
        if self.a.on_cluster:
            args = [str(a).removeprefix(f"{self.a.host}:") for a in args]
            dest = args[-1]
            Path(dest.rstrip("/") if dest.endswith("/") else dest.rsplit("/", 1)[0]).mkdir(parents=True, exist_ok=True)
        dest = str(args[-1])
        if dest.startswith(f"{self.a.host}:"):  # rsync creates only the last folder level
            path = dest.split(":", 1)[1]
            folder = path.rstrip("/") if path.endswith("/") else path.rsplit("/", 1)[0]
            code, _, err = self.ssh(f"mkdir -p {shlex.quote(folder)}")
            if code:
                raise NeedsHuman(f"mkdir -p {folder} on {self.a.host} failed: {err.strip()[-300:]}")
        while True:
            self.check_stop()
            proc = subprocess.run(["rsync", "-a", *map(str, args)], capture_output=True, text=True)
            if proc.returncode == 0:
                return
            self.log(f"rsync {' '.join(map(str, args))} failed ({proc.stderr.strip()[-200:]}); retrying in 5 min")
            self.nap(300)

    def remote(self, path):
        return str(path) if self.a.on_cluster else f"{self.a.host}:{path}"

    def sbatch(self, args, env=""):
        cmd = (f"export SFT_ROOT={shlex.quote(self.R)} SFT_SOURCE={shlex.quote(self.src)}; {env} "
               f"cd {shlex.quote(self.src)} && sbatch --parsable {args}")
        code, out, err = self.ssh(cmd)
        if code:
            raise NeedsHuman(f"sbatch failed: {err.strip()[-500:]}")
        return out.strip().split(";")[0]

    def job_states(self, jobs):
        code, out, _ = self.ssh(f"sacct -j {','.join(jobs)} -X -n -P -o JobID,State")
        states = {}
        for line in out.splitlines():
            if "|" in line:
                job, state = line.split("|", 1)
                states[job] = state.split()[0] if state.strip() else "UNKNOWN"
        return states

    def run_jobs(self, name, submit, retries=2):
        """Submit (once) and wait; resubmits failed jobs up to `retries` times (the steps resume)."""
        if self.done(name):
            return
        st = self.step(name)
        while True:
            if not st.get("jobs"):
                st["jobs"] = submit()
                st.setdefault("history", []).append(st["jobs"])
                self.save()
                self.log(f"{name}: submitted {', '.join(st['jobs'])}")
            while True:
                states = self.job_states(st["jobs"])
                # Array tasks still pending show up as one "JOB_[1-2]" row, which is not final.
                tasks = {j: s for j, s in states.items() if j.split("_")[0] in st["jobs"]}
                if tasks and all(s in FINAL_STATES for s in tasks.values()):
                    break
                self.nap(300)
            bad = {j: s for j, s in tasks.items() if s != "COMPLETED"}
            if not bad:
                self.mark(name)
                self.log(f"{name}: done")
                return
            st["attempts"] = st.get("attempts", 0) + 1
            if st["attempts"] > retries:
                raise NeedsHuman(f"{name}: jobs ended {bad} after {retries} resubmissions")
            self.log(f"{name}: jobs ended {bad}; resubmitting (attempt {st['attempts']} of {retries})")
            st["jobs"] = []
            self.save()

    # ---------- policies ----------
    def adapters(self, k):
        """(merged, top) remote adapter paths for policy k (k >= 1)."""
        runs = [self.state["iters"][str(i)]["run"] for i in range(1, k + 1)]
        finals = [f"{self.RD}/runs/{r}/final_adapter" for r in runs]
        return [f"{self.R}/{self.P['sft_adapter']}"] + finals[:-1], finals[-1]

    def stack_args(self, k, include_sft):
        if k == 0:  # the SFT policy: the sampler loads the config's SFT adapter by itself
            return f"--adapter {self.R}/{self.P['sft_adapter']}" if include_sft else ""
        merged, top = self.adapters(k)
        merged = merged if include_sft else merged[1:]
        return " ".join(f"--merge-adapter {m}" for m in merged) + f" --adapter {top}"

    # ---------- Gemma ----------
    def gemma(self, name, input_dir, remote_dir, dest):
        self.gemma_many([(name, input_dir, remote_dir, dest)])

    def gemma_many(self, items):
        """Gemma 4 31B labels staged judge inputs [(name, input_dir, remote_dir, dest)], one job each, all at
        once; judgments.jsonl/profile.json/failed.jsonl -> dest."""
        items = [it for it in items if not self.done(f"gemma:{it[0]}")]
        if not items:
            return
        for _, input_dir, remote_dir, _ in items:
            self.rsync("--delete", f"{input_dir}/", self.remote(f"{remote_dir}/input/"))
        env = f"export JUDGE_HF_HUB_CACHE={self.a.judge_hf_cache};"
        self.run_jobs("gemma-job:" + "+".join(it[0] for it in items), lambda: [self.sbatch(
            f"{self.a.judge_slurm} --gres={self.a.judge_gres} --requeue "
            f"--time={self.a.judge_time} --output=$SFT_ROOT/logs/open-judge-%j.log jobs/nexus/judge/judge.sbatch "
            f"{remote_dir}/input --model {GEMMA[0]} --revision {GEMMA[1]} --output {remote_dir}/gemma31 "
            f"--tensor-parallel {self.a.judge_tp}", env) for _, _, remote_dir, _ in items])
        for name, _, remote_dir, dest in items:
            dest.mkdir(parents=True, exist_ok=True)
            self.rsync("--exclude", "raw.jsonl", self.remote(f"{remote_dir}/gemma31/"), f"{dest}/")
            profile = json.loads((dest / "profile.json").read_text())
            if profile["judged"] + profile["failed"] != profile["cases"] or profile["failed"] > 0.01 * profile["cases"]:
                raise NeedsHuman(f"Gemma {name}: {profile['judged']} judged, {profile['failed']} failed of {profile['cases']}")
            self.mark(f"gemma:{name}", judged=profile["judged"], failed=profile["failed"])
            self.log(f"Gemma {name}: {profile['judged']} judged, {profile['failed']} failed")

    # ---------- Terra ----------
    def terra(self, bundle):
        if self.a.on_cluster:
            return self.terra_on_mac(bundle)
        manifest = json.loads((bundle / "judge-v3/input/manifest.json").read_text())
        total = len(manifest["batches"])
        results = bundle / "judge-v3/results"
        is_complete = lambda b: (results / b["name"].removesuffix(".jsonl") / "complete.json").exists()
        accepted = lambda: len(list(results.glob("*/cases/*/accepted.json")))
        # One worker per Codex login, each with its own copy of the Harbor task (own Docker subnets).
        homes = self.a.codex_homes or [None]
        tasks = self.a.terra_tasks[:len(homes)]
        fallback = self.a.codex_fallback
        idle_since, run = time.time(), len(list(bundle.glob("judge-v3/run-*.log")))
        lock = ROOT / "outputs/dpo/scripts/judge.lock"
        while sum(map(is_complete, manifest["batches"])) < total:
            self.check_stop()
            if fallback:  # one login at a time: the first one not stopped by its usage limit in the last hour
                ready = [h for h in fallback if time.time() - self.limited_at.get(str(h), 0) > 3600]
                if not ready:
                    if time.time() - idle_since > 86400:
                        raise NeedsHuman("Terra: no progress for 24 h")
                    self.log("Terra: every login hit its usage limit in the last hour; waiting 30 min")
                    self.nap(1800)
                    continue
                homes, tasks = [ready[0]], self.a.terra_tasks[:1]
                self.log(f"Terra {bundle.name}: login {ready[0]}")
            while True:  # one Terra job at a time on this machine (shared with the shell drivers)
                try:
                    lock.mkdir(parents=True)
                    (lock / "pid").write_text(str(os.getpid()))
                    break
                except FileExistsError:
                    holder = (lock / "pid").read_text().strip() if (lock / "pid").exists() else ""
                    if holder:
                        try:
                            os.kill(int(holder), 0)
                        except (OSError, ValueError):
                            shutil.rmtree(lock, ignore_errors=True)
                            continue
                    self.nap(60)
            run += 1
            before = accepted()
            pending = [b for b in manifest["batches"] if not is_complete(b)]
            n = min(len(homes), len(pending))
            parts = [pending[i::n] for i in range(n)]
            procs = []
            for w, (home, task, part) in enumerate(zip(homes, tasks, parts)):
                if n == 1 and len(homes) == 1:
                    inp = bundle / "judge-v3/input"
                else:  # this worker's share of the pending batches, as its own manifest
                    inp = bundle / f"judge-v3/input-{w}"
                    shutil.rmtree(inp, ignore_errors=True)
                    (inp / "batches").mkdir(parents=True)
                    for b in part:
                        shutil.copy(bundle / "judge-v3/input/batches" / b["name"], inp / "batches" / b["name"])
                    (inp / "manifest.json").write_text(json.dumps({**manifest, "batches": part}, indent=2) + "\n")
                env = dict(os.environ, PART_ABS_JUDGE_INPUT=str(inp), PART_ABS_JUDGE_OUTPUT=str(results),
                           PART_ABS_JUDGE_WORKERS=str(self.a.terra_workers))
                if home:
                    env["CODEX_HOME"] = str(Path(home).expanduser())
                log_path = bundle / f"judge-v3/run-{run}-{w}.log"
                if w:
                    time.sleep(90)  # let the first task build and start its containers first
                procs.append((log_path, subprocess.Popen(["bash", task], cwd=ROOT, env=env, stdout=open(log_path, "a"),
                                                         stderr=subprocess.STDOUT)))
            stops = []
            for log_path, proc in procs:
                code = proc.wait()
                # The judge's own "Stopped: ..." line is in the job's verifier stdout, named in the run log.
                jobs = re.findall(r"outputs/harbor-judge/(closed-judge-[0-9T]+)", log_path.read_text(errors="ignore"))
                last = ""
                if jobs:
                    for out in (ROOT / "outputs/harbor-judge" / jobs[-1]).glob("closed-judge__*/verifier/test-stdout.txt"):
                        lines = [l for l in out.read_text(errors="ignore").splitlines() if l.startswith("Stopped:")]
                        last = lines[-1] if lines else last
                stops.append(last)
                self.log(f"Terra {bundle.name} run {run} worker {log_path.stem.rsplit('-', 1)[1]} (exit {code}). {last}")
            shutil.rmtree(lock, ignore_errors=True)
            after = accepted()
            done = sum(map(is_complete, manifest["batches"]))
            self.log(f"Terra {bundle.name} run {run}: +{after - before} judgments, {done}/{total} batches")
            if done == total:
                break
            if fallback and any("usage limit" in s for s in stops):
                self.limited_at[str(homes[0])] = time.time()
                self.log(f"Terra: usage limit on {homes[0]}; switching to the next login")
                if after > before:
                    idle_since = time.time()
                continue
            if after > before:
                idle_since = time.time()
                continue
            if any("usage limit" in s for s in stops):
                if time.time() - idle_since > 86400:
                    raise NeedsHuman("Terra: no progress for 24 h")
                self.nap(1800)
                continue
            raise NeedsHuman(f"Terra stopped for a reason other than the usage limit (see {bundle}/judge-v3/run-{run}-*.log)")
        self.local(PY, "-m", "evaluation.collect_judgments_v3", bundle / "judge-v3/input", out=bundle / "collect.log")

    def terra_on_mac(self, bundle):
        """On Nexus: ask the Mac helper to run Terra on `bundle` (a folder under ROOT) and wait for it."""
        rel = bundle.relative_to(ROOT)
        done = bundle / "TERRA_DONE"
        if not done.exists():
            (bundle / "TERRA_REQUEST").write_text(json.dumps({"bundle": str(rel), "requested": f"{datetime.now():%F %T}"}) + "\n")
            self.log(f"Terra needed for {rel}; waiting for the Mac helper (training.dpo_iterate --terra-helper)")
            while not done.exists():
                self.nap(60)
        if not (bundle / "judge-v3/judgments-v3").is_dir():
            raise NeedsHuman(f"TERRA_DONE in {rel} but no judge-v3/judgments-v3")
        self.log(f"Terra done for {rel}")

    def terra_helper(self):
        """On the Mac: run Terra for each TERRA_REQUEST the Nexus driver writes, until it writes FINISHED."""
        src = self.src
        work_rel = self.work.relative_to(ROOT)
        self.log(f"Terra helper: watching {self.a.host}:{src}/{self.P['out']} for TERRA_REQUEST files")
        while True:
            self.check_stop()
            code, out, err = self.ssh(
                f"cd {src} && for r in $(find {self.P['out']} -name TERRA_REQUEST 2>/dev/null); do "
                f"d=$(dirname $r); [ -e $d/TERRA_DONE ] || echo $d; done; "
                f"if [ -e {work_rel}/FINISHED ]; then echo FINISHED; fi")
            if code:
                raise NeedsHuman(f"listing Terra requests failed: {err.strip()[-300:]}")
            lines = out.split()
            for rel in sorted(l for l in lines if l != "FINISHED"):
                local = ROOT / rel
                self.log(f"Terra request: {rel}")
                self.rsync(self.remote(f"{src}/{rel}/"), f"{local}/")
                self.terra(local)
                self.rsync(f"{local}/judge-v3/", self.remote(f"{src}/{rel}/judge-v3/"))
                self.rsync(f"{local}/collect.log", self.remote(f"{src}/{rel}/"))
                code, _, err = self.ssh(f"touch {src}/{rel}/TERRA_DONE")
                if code:
                    raise NeedsHuman(f"could not write TERRA_DONE for {rel}: {err.strip()[-300:]}")
                self.log(f"Terra done for {rel}; judgments sent back")
            if "FINISHED" in lines:
                for rel in (work_rel, Path(self.P["out"]) / "eval"):
                    self.rsync(self.remote(f"{src}/{rel}/"), f"{ROOT / rel}/")
                self.log(f"Nexus driver finished; report copied to {self.work / 'report.md'}")
                return
            self.nap(120)

    # ---------- val ----------
    def val_bundle(self, bundle, setup, rows, ids_order=None):
        """A judge bundle for val answers (all, or `ids_order` in that order), staged for judging."""
        if (bundle / "judge-v3/input/manifest.json").exists():
            return
        by_id = {r["id"]: r for r in rows}
        rows = [by_id[i] for i in ids_order] if ids_order else rows
        write_jsonl(bundle / f"outputs/{setup}/seed-0.jsonl", rows)
        write_jsonl(bundle / "input.jsonl", [r["input"] for r in rows])
        self.local(PY, "-m", "evaluation.prepare_closed_judge_batches", bundle, out=bundle / "prepare.log")

    def score(self, gold, judgments, out):
        self.local(PY, "-m", "evaluation.score_v3", "--gold", gold, "--judgments", *judgments, "--out", out,
                   out=Path(str(out) + ".log"))
        summaries = {}
        for f in sorted(Path(out).glob("*.summary.json")):
            o = json.loads(f.read_text())["overall"]
            summaries[f.name.removesuffix(".summary.json")] = {
                "strict": o["question_success_strict"]["rate"], "over_abstention": o["over_abstention"]["rate"],
                "fabrication": o["fabrication"]["rate"], "answer_accuracy": o["answer_accuracy"]["rate"]}
        return summaries

    def gemma_val(self, name, rows):
        """Gemma val metrics for one policy (all 3,000 val answers)."""
        key = f"gemma-val:{name}"
        if self.done(key):
            return self.step(key)["metrics"]
        setup = self.setup(name)
        bundle = self.work / f"val-gemma/{name}"
        self.val_bundle(bundle, setup, rows)
        self.gemma(f"val-{name}", bundle / "judge-v3/input", f"{self.RD}/iterative/val-{name}", bundle / "gemma31")
        metrics = self.score(bundle / "input.jsonl", [bundle / "gemma31/judgments.jsonl"], bundle / "scores")[setup]
        self.mark(key, metrics=metrics)
        self.log(f"Gemma val {name}: " + ", ".join(f"{k} {v:.1%}" for k, v in metrics.items()))
        return metrics

    def terra_val(self, k):
        """Terra val metrics of policy k (0 = SFT) on the fixed 1,000-question subset of --sft-val-terra.
        Iteration 1 can bring its judged bundle (--iter1-terra-val); later policies are generated and judged."""
        key = f"terra-val:{k}"
        if self.done(key):
            return self.step(key)["metrics"]
        sft = self.a.sft_val_terra
        sft_judgments = sft / f"judge-v3/judgments-v3/{self.setup('sft')}.jsonl"
        if k == 0:
            bundle, judgments = sft, [sft_judgments]
        else:
            if k == 1 and self.a.iter1_terra_val:
                bundle = self.a.iter1_terra_val
            else:
                bundle = self.out / f"eval/{self.alias}-dpo-{self.it(k)}-val1000"
                ids = [r["id"] for r in read_jsonl(sft / "input.jsonl")]
                self.val_bundle(bundle, self.setup(f"dpo-{self.it(k)}"), self.generate_val(k), ids)
                if not (bundle / "judge-v3/judgments-v3").is_dir():
                    self.terra(bundle)
            judgments = [sft_judgments, *sorted((bundle / "judge-v3/judgments-v3").glob("*.jsonl"))]
        scores = self.score(sft / "input.jsonl", judgments, self.work / f"terra-val/{self.it(k)}")
        name = self.setup("sft") if k == 0 else next(s for s in scores if s != self.setup("sft"))
        metrics = scores[name]
        self.mark(key, metrics=metrics, setup=name, bundle=str(bundle))
        self.log(f"Terra val {'SFT' if k == 0 else self.it(k)}: " + ", ".join(f"{m} {v:.1%}" for m, v in metrics.items()))
        return metrics

    def policy_val(self, k):
        if self.a.val_judge == "terra":
            return self.terra_val(k)
        if k == 0:
            rows = read_jsonl(self.a.sft_val_terra / "val-all.jsonl") if self.a.sft_val_terra else self.generate_val(0)
            return self.gemma_val("sft", rows)
        return self.gemma_val(f"dpo-{self.it(k)}", self.generate_val(k))

    def generate_val(self, k):
        """Val answers of policy k (0 = SFT; three jobs of 1,000 questions), concatenated in val order."""
        out = self.work / f"iter{k}/val.jsonl"
        if self.done(f"val-gen:{k}"):
            return read_jsonl(out)
        parts_remote = f"{self.RD}/iterative/val-parts"
        if not self.done("val-parts"):
            val = read_jsonl(DATA / "val.jsonl")
            n = -(-len(val) // 3)
            for i in range(3):
                write_jsonl(self.work / f"val-parts/part-{i}.jsonl", val[i * n:(i + 1) * n])
            self.rsync(f"{self.work}/val-parts/", self.remote(f"{parts_remote}/"))
            self.mark("val-parts")
        remote_out = f"{self.RD}/eval/{self.it(k)}"
        stack = self.stack_args(k, include_sft=True)
        self.run_jobs(f"val-gen-jobs:{k}", lambda: [self.sbatch(
            f"{self.slurm('generate')} --output=$SFT_ROOT/logs/generate-%j.log jobs/nexus/sft/generate.sbatch "
            f"{parts_remote}/part-{i}.jsonl {remote_out}/val-part-{i}.jsonl {stack}",
            env=f"export GEN_MODEL={self.alias};") for i in range(3)])
        local = self.work / f"iter{k}/val-parts"
        local.mkdir(parents=True, exist_ok=True)
        self.rsync("--exclude", "*.lock", self.remote(f"{remote_out}/"), f"{local}/")
        rows = [r for i in range(3) for r in read_jsonl(local / f"val-part-{i}.jsonl")]
        val_ids = [r["id"] for r in read_jsonl(DATA / "val.jsonl")]
        if [r["id"] for r in rows] != val_ids:
            raise NeedsHuman(f"iteration {k} val answers: {len(rows)} rows, not the val split in order")
        write_jsonl(out, rows)
        reasons = Counter(r["finish_reason"] for r in rows)
        self.mark(f"val-gen:{k}", finish_reasons=reasons)
        self.log(f"iteration {k} val answers: {len(rows)}, finish reasons {dict(reasons)}")
        return rows

    # ---------- fresh questions, sampling, labels, pairs ----------
    def question_halves(self):
        """Train questions no earlier bundle used, split into category-balanced parts (seed 0), one per
        iteration still to sample: halves for iterations 2-3 after an outside iteration 1, thirds for
        iterations 1-3 otherwise. (Keyed "halves" in the state for both.)"""
        if "halves" in self.state:
            return self.state["halves"]
        used = set()
        for f in self.a.used_ids:
            used |= set(Path(f).read_text().split())
        by_cat = defaultdict(list)
        for r in read_jsonl(DATA / "train.jsonl"):
            if r["id"] not in used:
                by_cat[r["category"]].append(r["id"])
        names = [str(j) for j in range(self.first, 4)]
        halves = {n: [] for n in names}
        rng = random.Random(0)
        for cat in sorted(by_cat):
            ids = sorted(by_cat[cat])
            rng.shuffle(ids)
            for i, n in enumerate(names):
                halves[n] += ids[i::len(names)]
        for k, ids in halves.items():
            (self.work / f"iter{k}.ids").write_text("\n".join(sorted(ids)) + "\n")
        self.state["halves"] = {k: len(v) for k, v in halves.items()}
        self.save()
        self.log(f"fresh train questions: {len(used)} used, halves {self.state['halves']}")
        return self.state["halves"]

    # Iteration k's pairs come from "sample sets", each with its own samples folder, judge bundle and
    # Gemma labels: "all" (the iteration's own fresh half), "half3" (the other fresh half, used when k is
    # the last iteration), and with --resample-k, "resample-<set>" (that set's questions that showed
    # over-abstention or fabrication but no strictly correct sample, sampled again with a new seed).
    def key(self, step, k, name):
        return f"{step}:{k}" if name == "all" else f"{step}:{k}:{name}"

    def samples_name(self, k, name):
        return f"{self.alias}-{self.it(k)}" + ("" if name == "all" else f"-{name}")

    def bundle(self, k, name):
        return self.out / f"bundles/{self.it(k)}/{name}"

    def sampled_policy(self, k):
        """Model name in judge bundles of iteration k's samples (they come from policy k-1)."""
        return f"{self.alias}-sft" if k == 1 else f"{self.alias}-dpo-{self.it(k - 1)}"

    def pool_parts(self):
        """--pool all: every train question, split into --pool-parts category-balanced parts (seed 0),
        the same parts every iteration. [(name, ids file)]."""
        files = [(f"p{j}", self.work / f"pool-p{j}.ids") for j in range(1, self.a.pool_parts + 1)]
        if not all(f.exists() for _, f in files):
            by_cat = defaultdict(list)
            for r in read_jsonl(DATA / "train.jsonl"):
                by_cat[r["category"]].append(r["id"])
            parts = [[] for _ in files]
            rng = random.Random(0)
            for cat in sorted(by_cat):
                ids = sorted(by_cat[cat])
                rng.shuffle(ids)
                for i, part in enumerate(parts):
                    part += ids[i::len(parts)]
            for (_, f), part in zip(files, parts):
                f.write_text("\n".join(sorted(part)) + "\n")
            self.log(f"question pool: all {sum(map(len, parts))} train questions in parts of {[len(p) for p in parts]}")
        return files

    def fresh_sets(self, k):
        """[(name, ids file)]: iteration k's half, plus the later halves when k is the last iteration.
        With --pool all: the parts of the whole train set."""
        if self.a.pool == "all":
            return self.pool_parts()
        self.question_halves()
        sets = [("all", self.work / f"iter{k}.ids")]
        if k == self.a.max_iterations:
            part = "half" if self.first == 2 else "part"
            sets += [(f"{part}{j}", self.work / f"iter{j}.ids") for j in range(k + 1, 4)]
        return sets

    def resample_config(self):
        cfg = json.loads(self.sample_config.read_text())
        cfg["sampling"].update(seed=self.a.resample_seed, num_samples=self.a.resample_k)
        path = self.work / f"dpo_sample_resample_k{self.a.resample_k}_seed{self.a.resample_seed}.json"
        if not path.exists():
            path.write_text(json.dumps(cfg, indent=2) + "\n")
        return path

    def sample_sets(self, k, specs):
        """Sample {name: (ids file, config, shards)} from policy k-1; all sets' jobs run at once."""
        todo = {n: s for n, s in specs.items() if not self.done(self.key("sample", k, n))}
        if not todo:
            return
        remote = self.remote_ids_dir()
        stack = self.stack_args(k - 1, include_sft=False)  # the sampler merges the config's SFT adapter itself
        cmds = []
        for n, (ids, config, shards) in todo.items():
            self.rsync(ids, self.remote(f"{remote}/"))
            if config == self.sample_config:
                cfg = self.P["sample_config"]
            else:
                self.rsync(config, self.remote(f"{remote}/"))
                cfg = f"{remote}/{config.name}"
            cmds.append(f"{self.slurm('sample')} --array=0-{shards - 1} --output=$SFT_ROOT/logs/dpo-sample-%A_%a.log "
                        f"jobs/nexus/dpo/sample.sbatch "
                        f"{cfg} {self.RD}/samples/{self.samples_name(k, n)} --split train --num-shards {shards} "
                        f"--only-ids {remote}/{ids.name} {stack}")
        step = self.key("sample-jobs", k, "+".join(todo))
        self.run_jobs(step, lambda: [self.sbatch(c) for c in cmds])
        for n, (ids, _, _) in todo.items():
            local = self.out / f"samples/{self.samples_name(k, n)}"
            self.rsync("--exclude", "*.lock", self.remote(f"{self.RD}/samples/{self.samples_name(k, n)}/"), f"{local}/")
            rows = sum(len(read_jsonl(f)) for f in local.glob("shard-*.jsonl"))
            expected = len(ids.read_text().split())
            if rows != expected:
                raise NeedsHuman(f"iteration {k} samples {n}: {rows} questions, expected {expected}")
            self.mark(self.key("sample", k, n), questions=rows)
            self.log(f"iteration {k} samples {n}: {rows} questions")

    def label_sets(self, k, names):
        """Export each set's samples to a judge bundle; Gemma labels all of them at once."""
        todo = [n for n in names if not self.done(self.key("label", k, n))]
        items = []
        for n in todo:
            bundle, samples = self.bundle(k, n), self.out / f"samples/{self.samples_name(k, n)}"
            if not (bundle / "judge-v3/input/manifest.json").exists():
                if bundle.exists():
                    shutil.rmtree(bundle)
                self.local(PY, "-m", "training.dpo_export", samples, "--data", DATA / "train.jsonl",
                           "--output", bundle, "--model", self.sampled_policy(k), "--profile", self.P["profile"],
                           out=Path(f"{bundle}.export.log"))
                self.local(PY, "-m", "evaluation.prepare_closed_judge_batches", bundle,
                           out=Path(f"{bundle}.prepare.log"))
            items.append((f"train-{self.it(k)}" + ("" if n == "all" else f"-{n}"), bundle / "judge-v3/input",
                          f"{self.RD}/{self.it(k)}/{n}", bundle / "gemma31"))
        self.gemma_many(items)
        for n in todo:
            self.mark(self.key("label", k, n))

    def terra_args(self, k):
        terra = []
        for c in sorted(self.out.glob(f"bundles/{self.it(k)}/confirm-*/")):
            if (c / "judge-v3/judgments-v3").is_dir():
                terra += ["--terra", c / "judge-v3/judgments-v3"]
        return terra

    def merge_labels(self, k, name):
        bundle = self.bundle(k, name)
        self.local(PY, "-m", "training.dpo_labels", "merge", bundle, "--proxy", bundle / "gemma31/judgments.jsonl",
                   *self.terra_args(k), out=bundle / "merge.log")

    def select_resample(self, k, name):
        """Ids file of set `name`'s questions with an over-abstention or fabrication sample but no strictly
        correct one (they can give no pair as sampled), or None if there are none."""
        key = self.key("select", k, f"resample-{name}")
        ids_file = self.work / f"{self.it(k)}-resample-{name}.ids"
        if not self.done(key):
            from training.dpo_pairs import PAIR_KINDS, load_labels, question_view
            self.merge_labels(k, name)
            bundle = self.bundle(k, name)
            gold, labels = load_labels(bundle, True, bundle / "labels")
            ids = sorted(q for q, samples in question_view(gold, labels).items()
                         if not any(kind == "chosen" for _, kind in samples.values())
                         and any(kind in PAIR_KINDS for _, kind in samples.values()))
            ids_file.write_text("".join(i + "\n" for i in ids))
            self.mark(key, questions=len(ids))
            self.log(f"iteration {k}: {len(ids)} questions of {name} have errors but no correct sample; "
                     f"{self.a.resample_k} new samples each" if ids else f"iteration {k}: nothing to resample in {name}")
        return ids_file if self.step(key)["questions"] else None

    def earlier_pair_questions(self, k):
        """Question ids in the pairs of iterations 1..k-1 (--fresh-pair-questions), also written to
        WORKDIR/<TAG-iterK>-excluded.ids."""
        ids = set()
        for j in range(1, k):
            path = Path(self.state["iters"][str(j)]["pairs"])
            ids |= {r["id"] for r in read_jsonl(path if path.is_absolute() else ROOT / path)}
        (self.work / f"{self.it(k)}-excluded.ids").write_text("".join(f"{i}\n" for i in sorted(ids)))
        self.log(f"iteration {k}: {len(ids)} questions from earlier iterations' pairs are left out of its pairs and ratio")
        return ids

    def iteration_sets(self, k):
        """Sample and label every set of iteration k; returns the set names (fresh sets first)."""
        fresh = self.fresh_sets(k)
        specs = {n: (ids, self.sample_config, 3) for n, ids in fresh}
        while True:
            labeled = {n for n in specs if self.done(self.key("label", k, n))}
            if self.a.resample_k:
                for n, _ in fresh:
                    if n in labeled and f"resample-{n}" not in specs:
                        ids = self.select_resample(k, n)
                        if ids:
                            specs[f"resample-{n}"] = (ids, self.resample_config(), 1)
            pending = [n for n in specs if n not in labeled]
            if not pending:
                return list(specs), [n for n, _ in fresh]
            self.sample_sets(k, {n: specs[n] for n in pending})
            self.label_sets(k, pending)

    def pairs(self, k):
        """Pairs for iteration k from all its sets, with every chosen answer (with --terra-both, every
        answer) confirmed by Terra. Each round sends the selected pairs' answers that only Gemma labeled to
        Terra; pairs Terra disagrees with drop out and the next candidates take their place."""
        out = self.out / f"pairs/{self.it(k)}-{self.a.target_pairs}.jsonl"
        summary_path = Path(f"{out}".replace(".jsonl", ".summary.json"))
        if self.done(f"pairs:{k}"):
            return out
        names, fresh = self.iteration_sets(k)
        I = self.out / f"bundles/{self.it(k)}"
        excluded = self.earlier_pair_questions(k) if self.a.fresh_pair_questions else None
        for rnd in range(1, 21):
            self.check_stop()
            for c in sorted(I.glob("confirm-*/")):  # finish Terra bundles a restart interrupted
                if (c / "judge-v3/input/manifest.json").exists() and not (c / "judge-v3/judgments-v3").is_dir():
                    self.terra(c)
            candidates, owner = {}, {}
            for n in names:
                if n.startswith("resample-"):
                    owner.update((q, n) for q in (self.work / f"{self.it(k)}-{n}.ids").read_text().split())
            for n in names:
                bundle = self.bundle(k, n)
                self.merge_labels(k, n)
                self.local(PY, "-m", "training.dpo_pairs", "build", bundle, "--samples",
                           self.out / f"samples/{self.samples_name(k, n)}", "--judgments", bundle / "labels",
                           "--allow-partial", "--keep-all", "--output", bundle / "candidates.jsonl",
                           out=bundle / "candidates-summary.json")
                # A resampled question gives pairs only from its new samples (one source per question).
                rows = [r for r in read_jsonl(bundle / "candidates.jsonl") if owner.get(r["id"], n) == n]
                if excluded:  # --fresh-pair-questions: no question an earlier iteration trained on
                    rows = [r for r in rows if r["id"] not in excluded]
                write_jsonl(bundle / "candidates.jsonl", rows)
                candidates[n] = rows
            ratio_log = I / f"ratio-{rnd}.log"  # error rates of the fresh sets only (resampled ones are selected)
            if self.a.ratio:
                ratio_log.write_text(f"{self.a.ratio}  (fixed, --ratio)\n")
            else:
                self.local(PY, "-m", "training.dpo_labels", "ratio", *[self.bundle(k, n) for n in fresh],
                           *(["--exclude-ids", self.work / f"{self.it(k)}-excluded.ids"] if excluded else []),
                           out=ratio_log)
            ratio = ratio_log.read_text().split()[0]
            mix = [PY, "-m", "training.dpo_pairs", "mix", *[self.bundle(k, n) / "candidates.jsonl" for n in names],
                   "--ratio", ratio, "--output", out]
            self.local(*mix, out=summary_path)  # as many pairs as the ratio allows ...
            if json.loads(summary_path.read_text())["pairs"] > self.a.target_pairs:  # ... at most the target
                self.local(*mix, "--target-pairs", self.a.target_pairs, out=summary_path)
            kept = read_jsonl(out)
            by_set = {n: [p for p in kept if p["id"] in {r["id"] for r in candidates[n]}] for n in names}
            need = {}
            for n in names:
                write_jsonl(I / f"pairs-{rnd}-{n}.jsonl", by_set[n])
                unconfirmed = I / f"unconfirmed-{rnd}-{n}.jsonl"
                self.local(PY, "-m", "training.dpo_labels", "unconfirmed", I / f"pairs-{rnd}-{n}.jsonl", "--bundle",
                           self.bundle(k, n), "--output", unconfirmed, *(["--rejected"] if self.a.terra_both else []),
                           out=I / f"unconfirmed-{rnd}-{n}.log")
                need[n] = json.loads((I / f"unconfirmed-{rnd}-{n}.log").read_text())["samples_to_confirm"]
            side = "answers" if self.a.terra_both else "chosen answers"
            self.log(f"iteration {k} pairs round {rnd}: ratio {ratio_log.read_text().strip()}; {len(kept)} pairs "
                     f"({', '.join(f'{n} {len(by_set[n])}' for n in names)}); {side} to confirm with Terra: {need}")
            if self.a.no_terra and any(need.values()):
                self.log(f"iteration {k}: --no-terra, so {sum(need.values())} {side} keep their Gemma labels")
            if self.a.no_terra or not any(need.values()):
                summary = json.loads(summary_path.read_text())
                sources = Counter((p.get("chosen_label_source"), p.get("rejected_label_source")) for p in kept)
                if self.a.terra_both and not self.a.no_terra and set(sources) - {("terra", "terra")}:
                    raise NeedsHuman(f"iteration {k}: pairs not all Terra-labeled on both sides: {dict(sources)}")
                self.mark(f"pairs:{k}", pairs=summary["pairs"], by_type=summary["by_type"], ratio=ratio,
                          candidates=summary.get("candidates_by_type"), by_set={n: len(by_set[n]) for n in names},
                          label_sources={f"{c}/{r}": v for (c, r), v in sources.items()},
                          not_terra_confirmed=sum(need.values()))
                self.log(f"iteration {k} pairs: {summary['pairs']} {summary['by_type']} "
                         f"(candidates {summary.get('candidates_by_type')})")
                if summary["pairs"] < 500:
                    raise NeedsHuman(f"iteration {k}: only {summary['pairs']} pairs")
                return out
            for n in names:
                if not need[n]:
                    continue
                # Never reuse a confirm folder: it may hold Terra judgments from before a restart.
                used = [int(c.name.split("-")[1]) for c in I.glob("confirm-*/") if c.name.split("-")[1].isdigit()]
                confirm = I / f"confirm-{max(used, default=0) + 1}-{n}"
                self.local(PY, "-m", "training.dpo_export", self.out / f"samples/{self.samples_name(k, n)}",
                           "--data", DATA / "train.jsonl", "--output", confirm, "--model", self.sampled_policy(k),
                           "--profile", self.P["profile"], "--only-samples", I / f"unconfirmed-{rnd}-{n}.jsonl",
                           out=Path(f"{confirm}.export.log"))
                self.local(PY, "-m", "evaluation.prepare_closed_judge_batches", confirm,
                           out=Path(f"{confirm}.prepare.log"))
                self.terra(confirm)
        raise NeedsHuman(f"iteration {k}: answers still unconfirmed after 20 rounds")

    def train(self, k, pairs):
        it = self.state["iters"].setdefault(str(k), {})
        if not it.get("run"):
            it["run"] = f"{self.it(k)}-{datetime.now():%Y%m%d-%H%M%S}"
            self.save()
        self.rsync(pairs, self.remote(f"{self.RD}/pairs/"))
        merged = " ".join(f"--merge-adapter {self.RD}/runs/{self.state['iters'][str(i)]['run']}/final_adapter"
                          for i in range(1, k))
        self.run_jobs(f"train:{k}", lambda: [self.sbatch(
            f"{self.slurm('train')} --output=$SFT_ROOT/logs/dpo-train-%j.log jobs/nexus/dpo/train.sbatch "
            f"{self.P['train_config']} {self.RD}/pairs/{pairs.name} {self.RD}/runs/{it['run']} {merged}")],
            retries=1)

    def check_trained(self, k):
        code, _, _ = self.ssh(f"test -f {self.RD}/runs/{self.state['iters'][str(k)]['run']}/final_adapter/adapter_model.safetensors")
        if code:
            raise NeedsHuman(f"iteration {k}: training finished without final_adapter")

    # ---------- main loop ----------
    def run(self):
        self.state.setdefault("iters", {})
        if self.a.iter1_job:
            it1 = self.state["iters"].setdefault("1", {})
            if not it1.get("run"):
                it1.update(run=self.a.iter1_run, pairs=str(self.a.iter1_pairs))
                self.state["steps"].setdefault("train:1", {"jobs": [self.a.iter1_job]})
                self.save()
        # Baseline: the SFT model (Gemma on all 3,000 val answers, or Terra on the 1,000 subset).
        history = {0: self.policy_val(0)}
        final = 0
        for k in range(1, self.a.max_iterations + 1):
            self.check_stop()
            if k >= self.first:
                pairs = self.pairs(k)
                self.state["iters"].setdefault(str(k), {})["pairs"] = str(pairs)
                self.save()
                self.train(k, pairs)
            else:
                def no_resubmit():
                    raise NeedsHuman("iteration 1 training failed; resubmit it by hand")
                self.run_jobs("train:1", no_resubmit)
            self.check_trained(k)
            history[k] = self.policy_val(k)
            prev, cur = history[k - 1], history[k]
            errors = lambda m: m["over_abstention"] + m["fabrication"]
            if self.a.objective == "errors":
                gain = errors(prev) - errors(cur)
                ok = [i for i in history if all(history[i][m] <= history[0][m]
                                                for m in ("over_abstention", "fabrication"))]
                final = min(ok, key=lambda i: (errors(history[i]), -history[i]["strict"], -i))
            else:
                gain = cur["strict"] - prev["strict"]
                final = max(history, key=lambda i: (history[i]["strict"], i))
            worse = [m for m in ("over_abstention", "fabrication")
                     if cur[m] - prev[m] > 0.01 and cur[m] > history[0][m]]
            reason = None
            if worse:
                reason = f"{' and '.join(worse)} rose by more than 1 point, above SFT"
            elif gain < 0.01:
                reason = (f"over_abstention + fabrication fell by only {gain:+.1%}" if self.a.objective == "errors"
                          else f"strict success improved by only {gain:+.1%}")
            elif k == self.a.max_iterations:
                reason = f"reached {k} iterations"
            if reason and k in self.a.continue_after and k < self.a.max_iterations:
                self.log(f"iteration {k}: stop rule says '{reason}'; continuing (--continue-after {k}, user decision)")
                reason, decision = None, f"continue (user decision; stop rule said: {reason})"
            else:
                decision = reason or "continue"
            self.state["iters"][str(k)]["decision"] = decision
            self.save()
            self.log(f"iteration {k}: strict {prev['strict']:.1%} -> {cur['strict']:.1%}, "
                     f"over_abstention + fabrication {errors(prev):.1%} -> {errors(cur):.1%}; "
                     f"{'stop: ' + reason if reason else 'continue'}")
            if reason:
                break
        self.state["final"] = final
        self.save()
        self.finish(final, history)

    def finish(self, final, history):
        if self.a.val_judge == "terra":
            return self.finish_terra(final, history)
        terra = None
        sft_bundle = self.a.sft_val_terra
        if final > 0 and sft_bundle and not self.a.no_terra:
            sft_judgments = sft_bundle / f"judge-v3/judgments-v3/{self.setup('sft')}.jsonl"
            ids = [r["id"] for r in read_jsonl(sft_bundle / "input.jsonl")]
            bundle = self.out / f"eval/{self.alias}-dpo-iter{final}-val1000"
            setup = self.setup(f"dpo-iter{final}")
            self.val_bundle(bundle, setup, read_jsonl(self.work / f"iter{final}/val.jsonl"), ids)
            if not self.done(f"terra-val:{final}"):
                self.terra(bundle)
                self.mark(f"terra-val:{final}")
            terra = self.score(sft_bundle / "input.jsonl",
                               [sft_judgments, bundle / f"judge-v3/judgments-v3/{setup}.jsonl"], self.work / "final-terra")
        lines = [f"# Iterative DPO from the {self.P['title']} SFT model", "",
                 "Gemma 4 31B (v3 rubric) on all 3,000 val answers:", "",
                 "| Policy | Strict success | Over-abstention | Fabrication | Answer accuracy | Pairs | Decision |",
                 "|---|---|---|---|---|---|---|"]
        for k, m in sorted(history.items()):
            it = self.state["iters"].get(str(k), {})
            pairs = self.state["steps"].get(f"pairs:{k}", {})
            lines.append(f"| {'SFT' if k == 0 else f'DPO iteration {k}'} | {m['strict']:.1%} | {m['over_abstention']:.1%} | "
                         f"{m['fabrication']:.1%} | {m['answer_accuracy']:.1%} | "
                         f"{pairs.get('pairs', '3000' if k == 1 and self.first == 2 else '')} | {it.get('decision', '')} |")
        lines += ["", f"Final model: {'SFT (no DPO iteration beat it)' if final == 0 else f'DPO iteration {final}'}"
                  f" (run {self.state['iters'].get(str(final), {}).get('run', '-')})."]
        if self.a.no_terra:
            lines += ["", "No Terra steps (--no-terra): chosen answers carry Gemma labels only, and there is no Terra val."]
        if terra:
            lines += ["", "Terra v3 on the fixed 1,000-question val subset (full table with paired CIs: "
                      f"{self.work / 'final-terra/summary.md'}):", "",
                      "| Model | Strict success | Over-abstention | Fabrication | Answer accuracy |", "|---|---|---|---|---|"]
            for setup, m in terra.items():
                lines.append(f"| `{setup}` | {m['strict']:.1%} | {m['over_abstention']:.1%} | {m['fabrication']:.1%} | "
                             f"{m['answer_accuracy']:.1%} |")
        (self.work / "report.md").write_text("\n".join(lines) + "\n")
        (self.work / "FINISHED").write_text(f"{datetime.now():%F %T}\n")
        self.log(f"finished; report in {self.work / 'report.md'}")

    def finish_terra(self, final, history):
        """Report for --val-judge terra: every policy was judged by Terra on the same 1,000 val questions;
        one table with paired CIs for all of them."""
        sft = self.a.sft_val_terra
        judgments = [sft / f"judge-v3/judgments-v3/{self.setup('sft')}.jsonl"]
        for k in sorted(history):
            if k:
                b = Path(self.step(f"terra-val:{k}")["bundle"])
                judgments += sorted((b / "judge-v3/judgments-v3").glob("*.jsonl"))
        self.score(sft / "input.jsonl", judgments, self.work / "final-terra")
        lines = [f"# Iterative DPO from the {self.P['title']} SFT model", "",
                 f"Terra v3 on the fixed 1,000-question val subset (paired CIs: {self.work / 'final-terra/summary.md'}). "
                 f"Pairs: ratio {self.a.ratio or 'from error rates'}, "
                 f"{'both answers' if self.a.terra_both else 'chosen answers'} Terra-labeled.", "",
                 "| Policy | Run | Strict success | Over-abstention | Fabrication | Answer accuracy | Pairs | Decision |",
                 "|---|---|---|---|---|---|---|---|"]
        for k, m in sorted(history.items()):
            it = self.state["iters"].get(str(k), {})
            pairs = self.state["steps"].get(f"pairs:{k}", {})
            n = pairs.get("pairs", "") if k >= self.first else ("(outside run)" if k else "")
            lines.append(f"| {'SFT' if k == 0 else f'DPO iteration {k}'} | {it.get('run', '-')} | {m['strict']:.1%} | "
                         f"{m['over_abstention']:.1%} | {m['fabrication']:.1%} | {m['answer_accuracy']:.1%} | {n} | "
                         f"{it.get('decision', '')} |")
        lines += ["", f"Final model: {'SFT (no DPO iteration beat it)' if final == 0 else f'DPO iteration {final}'}"
                  f" (run {self.state['iters'].get(str(final), {}).get('run', '-')}). It still needs the untouched test split."]
        (self.work / "report.md").write_text("\n".join(lines) + "\n")
        (self.work / "FINISHED").write_text(f"{datetime.now():%F %T}\n")
        self.log(f"finished; report in {self.work / 'report.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--remote-root", required=True, help="$SFT_ROOT on Nexus")
    parser.add_argument("--host", default="nexus")
    parser.add_argument("--policy", choices=sorted(POLICIES), default="qwen3-8b", help="SFT model to run DPO from")
    parser.add_argument("--remote-source", help="Checkout on Nexus that GPU jobs run from (default $SFT_ROOT/source; "
                                                "the Gemma run uses its own, e.g. $SFT_ROOT/source-gemma)")
    parser.add_argument("--workdir", type=Path, help="default: <policy output folder>/iterative")
    parser.add_argument("--no-terra", action="store_true",
                        help="Skip all Terra steps: no confirmation of chosen answers, no final Terra val")
    parser.add_argument("--on-cluster", action="store_true",
                        help="Run on Nexus (jobs/nexus/dpo/iterate.sbatch): no ssh; Terra steps go to the Mac helper")
    parser.add_argument("--terra-helper", action="store_true",
                        help="On the Mac: run Terra for the Nexus driver's requests (needs only --remote-root)")
    parser.add_argument("--sft-val-terra", type=Path,
                        help="The SFT val bundle judged by Terra (val-all.jsonl, input.jsonl = the fixed subset)")
    parser.add_argument("--iter1-job", help="Slurm job of iteration 1's DPO training")
    parser.add_argument("--iter1-run", help="Its run folder name under $SFT_ROOT/dpo/runs")
    parser.add_argument("--iter1-pairs", type=Path)
    parser.add_argument("--used-ids", nargs="*", type=Path,
                        help="Train question ids already used; the rest are split for the iterations still to sample. "
                             "Default with --iter1-job: the Qwen iteration-1 bundles; without: none")
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--objective", choices=("strict", "errors"), default="strict",
                        help="What the stop rule and the final choice use: strict whole-question success, or "
                             "errors = over-abstention + fabrication (neither above SFT for the final choice)")
    parser.add_argument("--continue-after", type=int, nargs="*", default=[],
                        help="Iterations after which to continue even if the stop rule says stop (a human decision)")
    parser.add_argument("--target-pairs", type=int, default=3000)
    parser.add_argument("--resample-k", type=int, default=0,
                        help="Sample this many more answers (new seed) for fresh questions whose samples show "
                             "over-abstention or fabrication but no strictly correct answer; 0 = off")
    parser.add_argument("--resample-seed", type=int, default=1)
    parser.add_argument("--pool", choices=("fresh", "all"), default="fresh",
                        help="fresh: each iteration samples its own share of the train questions no earlier "
                             "iteration used; all: every iteration samples all train questions")
    parser.add_argument("--pool-parts", type=int, default=4,
                        help="With --pool all: parts of the train set (one sampling/Gemma bundle each)")
    parser.add_argument("--ratio", help="Fixed over_abstention:fabrication pair ratio, e.g. 3:2 "
                                        "(default: from the fresh samples' error rates)")
    parser.add_argument("--fresh-pair-questions", action="store_true",
                        help="Iteration k's pairs (and its ratio's error rates) leave out every question in the "
                             "pairs of iterations 1..k-1")
    parser.add_argument("--terra-both", action="store_true",
                        help="Terra labels both answers of every pair (Gemma only screens candidates)")
    parser.add_argument("--val-judge", choices=("gemma", "terra"), default="gemma",
                        help="Judge for the stop rule and the final choice: gemma (all 3,000 val answers) or "
                             "terra (the fixed 1,000-question subset of --sft-val-terra)")
    parser.add_argument("--iter1-terra-val", type=Path,
                        help="With --val-judge terra: iteration 1's Terra val bundle (no new val answers for it)")
    parser.add_argument("--name", help="Prefix for this run's folders, pairs, runs and setups (TAG-iterK)")
    parser.add_argument("--codex-homes", nargs="+", type=Path,
                        help="Codex logins for Terra (CODEX_HOME), one worker each, run at once")
    parser.add_argument("--codex-fallback", nargs="+", type=Path,
                        help="Codex logins for Terra in order of preference, one at a time: a login that stops on "
                             "its usage limit is skipped for an hour and the next one is used (instead of --codex-homes)")
    parser.add_argument("--terra-tasks", nargs="+", default=["harbor/closed-judge/run.sh",
                                                             "outputs/harbor-tasks/judge2/closed-judge/run.sh"],
                        help="Harbor task run.sh per Codex login (each copy needs its own Docker subnets)")
    parser.add_argument("--terra-workers", type=int, default=16)
    parser.add_argument("--judge-hf-cache", default="/fs/clip-scratch/$USER/hf-hub")
    parser.add_argument("--judge-gres", default="gpu:h200-sxm:1",
                        help="GPUs for the Gemma 31B judge (e.g. gpu:rtxa6000:2 with --judge-tp 2 when H200s are busy)")
    parser.add_argument("--judge-slurm", default="--account=scavenger --partition=scavenger --qos=scavenger",
                        help="Slurm account/partition/QoS for Gemma judge jobs (scavenger waits behind everyone; "
                             "'--account=nexus --partition=tron --qos=default' counts against the per-user GPU limit)")
    parser.add_argument("--judge-tp", type=int, default=1, help="tensor-parallel size for the Gemma judge")
    parser.add_argument("--judge-time", default="06:00:00", help="time limit for each Gemma judge job")
    args = parser.parse_args()
    if args.workdir is None:
        args.workdir = ROOT / POLICIES[args.policy]["out"] / "iterative"
    if args.used_ids is None:
        args.used_ids = ([ROOT / f"outputs/dpo/bundles/iter1/{g}.ids" for g in ("pilot", "r1", "s23")]
                         if args.iter1_job else [])
    if args.max_iterations > 3 and args.pool == "fresh":
        parser.error("the fresh train questions are split for at most three iterations")
    if args.codex_homes and args.codex_fallback:
        parser.error("--codex-homes (logins at once) and --codex-fallback (one at a time) exclude each other")
    if args.codex_homes and len(args.terra_tasks) < len(args.codex_homes):
        parser.error("--terra-tasks needs one Harbor task per --codex-homes login")
    if args.val_judge == "terra" and (args.no_terra or not args.sft_val_terra):
        parser.error("--val-judge terra needs Terra and --sft-val-terra")
    if args.iter1_terra_val and not args.iter1_job:
        parser.error("--iter1-terra-val goes with --iter1-job")
    if args.ratio:
        from training.dpo_pairs import parse_ratio
        parse_ratio(args.ratio)
    if args.on_cluster and args.terra_helper:
        parser.error("--on-cluster and --terra-helper are separate processes")
    iter1 = [args.iter1_job, args.iter1_run, args.iter1_pairs]
    if any(iter1) and not all(iter1):
        parser.error("--iter1-job, --iter1-run and --iter1-pairs go together")
    if not args.terra_helper and not args.sft_val_terra and not args.no_terra:
        parser.error("without --sft-val-terra (the SFT model's Terra val bundle) the run needs --no-terra")
    handed = args.workdir / "HANDED_OVER"
    if not args.on_cluster and not args.terra_helper and handed.exists():
        parser.error(f"{handed} exists: the driver now runs on Nexus; run the Mac side with --terra-helper")
    driver = Driver(args)
    try:
        driver.terra_helper() if args.terra_helper else driver.run()
    except NeedsHuman as exc:
        driver.log(f"STOPPED, needs a human: {exc}")
        sys.exit(1)
    except Exception as exc:
        driver.log(f"STOPPED, needs a human: crashed with {type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
