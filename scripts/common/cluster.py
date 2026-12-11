"""
Look previews, renders and splats on the Maxwell GPU cluster (SLURM) instead of this machine.

The launcher submits one array job per run: one task per scan, each on a GPU node of its own (at most
cluster_parallel at a time), each task runs the same splat_batch.py as a local run, for its scan. The jobs are
listed in processed/ambcat_cluster_jobs.json (shared: every launcher of the beamtime shows them), the launcher asks
squeue for their state and scancel stops them.

Settings (shared, launcher Settings -> Visualization): cluster_partition, cluster_constraint (GPU type, Maxwell
chooses GPUs by node features, not by --gres), cluster_time, cluster_memory, cluster_parallel.

Logs: <beamtime>/scratch_cc/_ambcat_logs/slurm/<job name>-<job>_<task>.out (not the home folder: its quota is small).
Modelled on mobato's execution/slurm.py.
"""

from pathlib import Path

import os
import json
import shlex
import getpass
import datetime
import subprocess

import mesh_status as ms

# ============================================================
# CONFIG
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent

# shared list of the scans with a cluster job (processed/)
JOBS_NAME = "ambcat_cluster_jobs.json"

# logs and job scripts (scratch_cc of the beamtime)
LOG_DIR = Path("_ambcat_logs") / "slurm"
SUBMIT_DIR = Path("_ambcat_queues") / "cluster"

# job names: inclusio-<step>
JOB_PREFIX = "inclusio"

# a job submitted less than this long ago counts as queued even if squeue does not list it yet
SUBMIT_GRACE_SECONDS = 120

# ============================================================
# JOB LIST (shared file)
# ============================================================

def jobs_path(base_path):

    return Path(base_path) / "processed" / JOBS_NAME


def read_jobs(base_path):
    """{scan: {job, task, step, by, host, at, log}} of the scans with a cluster job."""

    try:
        return json.loads(jobs_path(base_path).read_text())
    except (OSError, ValueError):
        return {}


def write_jobs(base_path, change):
    """Re-reads the file, applies change(jobs) and writes it atomically (several launchers share it)."""

    jobs = read_jobs(base_path)
    change(jobs)

    path = jobs_path(base_path)
    tmp = path.with_name(path.name + f".{os.getpid()}.part")
    tmp.write_text(json.dumps(jobs, indent=1, sort_keys=True))
    tmp.replace(path)

    return jobs

# ============================================================
# SUBMIT
# ============================================================

def build_script(base_path, step, scans_file, n, s, job_name, log_dir):
    """sbatch script: array 0..n-1, task i runs splat_batch.py step=<step> for line i+1 of scans_file."""

    constraint = f"#SBATCH --constraint {s['cluster_constraint']}\n" if str(s["cluster_constraint"]).strip() else ""
    parallel = int(s["cluster_parallel"])

    return f"""#!/bin/bash
#SBATCH --job-name  {job_name}
#SBATCH --partition {s['cluster_partition']}
#SBATCH --time      {s['cluster_time']}
#SBATCH --mem       {s['cluster_memory']}
#SBATCH --nodes     1
#SBATCH --array     0-{n - 1}%{max(1, parallel)}
#SBATCH --requeue
{constraint}#SBATCH --output={log_dir}/%x-%A_%a.out

echo "host        $(hostname)"
echo "job         ${{SLURM_ARRAY_JOB_ID:-}}_${{SLURM_ARRAY_TASK_ID:-}}"
nvidia-smi -L 2>/dev/null

# from a display node the job would carry VirtualGL's LD_PRELOAD (missing on the compute node: every command
# warns, module load fails), another PYTHONPATH and the DISPLAY (Spirula's Vulkan driver crashes with one)
unset LD_PRELOAD PYTHONPATH DISPLAY
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export AMBCAT_BEAMTIME={shlex.quote(str(base_path))}
# all GPUs of the node for the splats; no VirtualGL
export AMBCAT_SPLAT_GPUS=auto AMBCAT_VGL=0

SCAN=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" {shlex.quote(str(scans_file))})
echo "scan        $SCAN"
echo "step        {step}"

# the same environment as the launcher (activate_environment.sh is zsh)
exec zsh -c 'source "$1/activate_environment.sh" && cd "$1/scripts/splats" && exec python -u splat_batch.py step="$2" scans="$3" beamtime="$4"' \\
    _ {shlex.quote(str(REPO_DIR))} {shlex.quote(step)} "$SCAN" {shlex.quote(str(base_path))}
"""


def submit(base_path, step, scans, s):
    """Submits step (look / render / splat / both) for these scans; returns the job id. Raises RuntimeError with
    sbatch's message if it refuses."""

    base_path = Path(base_path)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    folder = base_path / "scratch_cc" / SUBMIT_DIR / f"{stamp}_{step}"
    folder.mkdir(parents=True, exist_ok=True)

    log_dir = base_path / "scratch_cc" / LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)

    scans_file = folder / "scans.txt"
    scans_file.write_text("\n".join(scans) + "\n")

    job_name = f"{JOB_PREFIX}-{step}"

    script = folder / "submit.sh"
    script.write_text(build_script(base_path, step, scans_file, len(scans), s, job_name, log_dir))
    script.chmod(0o755)

    result = subprocess.run(["sbatch", str(script)], capture_output=True, text=True)
    out = (result.stdout + result.stderr).strip()

    words = result.stdout.split()
    if result.returncode != 0 or "Submitted batch job" not in result.stdout or not words[-1].isdigit():
        raise RuntimeError(f"sbatch refused the job: {out or result.returncode}")

    job = words[-1]
    now = datetime.datetime.now().isoformat(timespec="seconds")

    def add(jobs):
        for i, scan in enumerate(scans):
            jobs[scan] = dict(job=job, task=i, step=step, by=getpass.getuser(), host=ms.this_host(), at=now,
                              log=str(log_dir / f"{job_name}-{job}_{i}.out"))

    write_jobs(base_path, add)

    return job

# ============================================================
# STATE / CANCEL
# ============================================================

def running(base_path):
    """{scan: entry + state (PENDING, RUNNING, ...)} of the listed jobs still in the queue. Entries whose task left
    the queue (done, failed, cancelled) are removed from the file. squeue not working: the entries as they are,
    state "unknown"."""

    jobs = read_jobs(base_path)

    if not jobs:
        return {}

    ids = sorted({e["job"] for e in jobs.values()})

    try:
        result = subprocess.run(["squeue", "-h", "-r", "-j", ",".join(ids), "-o", "%i %T"],
                                capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return {scan: dict(e, state="unknown") for scan, e in jobs.items()}

    # a job squeue no longer knows makes it fail ("Invalid job id"): then each one alone
    if result.returncode != 0 and len(ids) > 1:
        lines = []
        for i in ids:
            r = subprocess.run(["squeue", "-h", "-r", "-j", i, "-o", "%i %T"], capture_output=True, text=True)
            lines += r.stdout.splitlines()
    else:
        lines = result.stdout.splitlines()

    states = {}
    for line in lines:
        parts = line.split()
        if len(parts) == 2:
            states[parts[0]] = parts[1]

    out = {}
    gone = []

    now = datetime.datetime.now()

    for scan, e in jobs.items():
        state = states.get(f"{e['job']}_{e['task']}")
        if state:
            out[scan] = dict(e, state=state)
        elif (now - datetime.datetime.fromisoformat(e["at"])).total_seconds() < SUBMIT_GRACE_SECONDS:
            out[scan] = dict(e, state="PENDING")
        else:
            gone.append(scan)

    if gone:
        write_jobs(base_path, lambda j: [j.pop(scan, None) for scan in gone
                                         if j.get(scan, {}).get("job") == jobs[scan]["job"]])

    return out


def cancel(base_path, scans):
    """scancel of these scans' tasks; they leave the list. Returns the scancel messages."""

    jobs = read_jobs(base_path)
    targets = [f"{jobs[s]['job']}_{jobs[s]['task']}" for s in scans if s in jobs]

    if not targets:
        return ""

    result = subprocess.run(["scancel"] + targets, capture_output=True, text=True)

    write_jobs(base_path, lambda j: [j.pop(s, None) for s in scans])

    return (result.stdout + result.stderr).strip()
