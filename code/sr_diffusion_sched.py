#!/usr/bin/env python
"""sr_diffusion_sched.py -- tiny first-fit job scheduler that keeps the total VRAM of all running
run_sr_diffusion.py processes (also those started elsewhere) under a budget (brief: <= ~20 GiB per agent).

Jobs are started strictly in list order (no back-filling: a job that does not fit yet blocks the ones behind it, so
the long SeeSR jobs are never starved by small ones); a job is launched when (sum of the VRAM estimates of the running
run_sr_diffusion.py processes) + (its estimate) <= budget.  Everything is resumable (finished images are skipped),
so the scheduler can simply be restarted.  Usage:
    CUDA_VISIBLE_DEVICES=1 $PY -I -B sr_diffusion_sched.py [--budget 22] [--dry-run]
"""
import sys, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import argparse
import os
import subprocess
import time

HERE = pathlib.Path(__file__).resolve().parent
LOGS = HERE.parent / "logs"
PY = os.environ.get("PY", sys.executable)
RUN = str(HERE / "run_sr_diffusion.py")
# nvidia-smi footprint measured for one process (MiB -> GiB, rounded up), incl. CUDA context
VRAM = {"ldm_sr": 3.5, "sd_x4": 5.0, "seesr": 8.0, "osediff": 6.5, "resshift": 3.5}

CORE = ["set5", "set14", "bsd100", "urban100", "div2k_val"]
# (tag, model, datasets, subset, extra args)  -- in priority order
JOBS = [
    # Phase 1: every model on the first 300 text-probe images (common prefix); SeeSR (the slow one) in two shards.
    # (tp1_seesr_0/1 and s2_resshift were already running when this list was last edited)
    ("tp1_osediff", "osediff", ["textprobe"], "all", ["--limit", "300"]),
    ("s2_osediff", "osediff_s2", CORE, "core", []),
    ("tp1_ldm_sr", "ldm_sr", ["textprobe"], "all", ["--limit", "300"]),
    ("tp1_sd_x4", "sd_x4", ["textprobe"], "all", ["--limit", "300"]),
    # Phase 2: the remaining text-probe images, then the rest of the benchmarks / second seed of SeeSR
    ("tp2_seesr_0", "seesr", ["textprobe"], "all", ["--shard", "0/2"]),
    ("tp2_seesr_1", "seesr", ["textprobe"], "all", ["--shard", "1/2"]),
    ("tp2_osediff", "osediff", ["textprobe"], "all", []),
    ("tp2_ldm_sr", "ldm_sr", ["textprobe"], "all", []),
    ("tp2_sd_x4", "sd_x4", ["textprobe"], "all", []),
    ("rest_osediff", "osediff", CORE, "all", []),
    ("rest_ldm_sr", "ldm_sr", CORE, "all", []),
    ("rest_sd_x4", "sd_x4", CORE, "all", []),
    ("s2_seesr_0", "seesr_s2", CORE, "core", ["--shard", "0/2"]),
    ("s2_seesr_1", "seesr_s2", CORE, "core", ["--shard", "1/2"]),
    ("rest_seesr_0", "seesr", CORE, "all", ["--shard", "0/2"]),
    ("rest_seesr_1", "seesr", CORE, "all", ["--shard", "1/2"]),
]


def running_runs():
    """[(pid, model)] of live run_sr_diffusion.py python processes."""
    out = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout.splitlines()
    res = []
    for ln in out:
        if "run_sr_diffusion.py" in ln and "--model" in ln and "sr_diffusion_sched" not in ln and "bash" not in ln.split()[1]:
            parts = ln.split()
            m = parts[parts.index("--model") + 1]
            res.append((int(parts[0]), m))
    return res


def est(model):
    base = model.rsplit("_s", 1)[0] if model.rsplit("_s", 1)[-1].isdigit() else model
    return VRAM.get(base, 8.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=23.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    pending = list(JOBS)
    procs = {}
    env = dict(os.environ, OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
    env.setdefault("CUDA_VISIBLE_DEVICES", "1")
    print("[sched] %s start, budget %.1f GiB, %d jobs" % (time.strftime("%T"), a.budget, len(pending)), flush=True)
    while pending or any(p.poll() is None for p in procs.values()):
        used = sum(est(m) for _, m in running_runs())
        for job in list(pending):
            tag, model, dsets, subset, extra = job
            if used + est(model) <= a.budget:
                cmd = [PY, "-I", "-B", RUN, "--model", model, "--dataset"] + dsets + ["--subset", subset, "--threads", "4"] + extra
                print("[sched] %s launch %-13s (used %.1f + %.1f GiB): %s" % (time.strftime("%T"), tag, used, est(model), " ".join(cmd[3:])), flush=True)
                if not a.dry_run:
                    lf = open(LOGS / ("sr_diffusion_%s.log" % tag), "a")
                    procs[tag] = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
                    time.sleep(25)  # let it allocate before the next decision
                pending.remove(job)
                used = sum(est(m) for _, m in running_runs()) if not a.dry_run else used + est(model)
            else:
                break  # strict priority: do not back-fill with later (smaller) jobs
        if a.dry_run:
            break
        for tag, p in list(procs.items()):
            if p.poll() is not None:
                print("[sched] %s %s exit=%s" % (time.strftime("%T"), tag, p.returncode), flush=True)
                del procs[tag]
        time.sleep(10)
    print("[sched] %s all jobs finished" % time.strftime("%T"), flush=True)


if __name__ == "__main__":
    main()
