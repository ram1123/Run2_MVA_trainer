#!/usr/bin/env python3
"""
Run the ggH BDT training (my_trainer_withWeight_gpu.py, unchanged logic) on one Purdue AF Ray GPU.

The trainer picks XGBoost device="cuda" by itself when it sees a GPU (modules/workflow.py
get_xgb_device), and runs the 4 folds (and the optional Optuna search) sequentially in one process,
so one GPU is the optimum. This wrapper submits it as a Ray job with entrypoint_num_gpus=1 (a T4 by
default: XGBoost "hist" keeps the whole training matrix on the GPU). The job runs this checkout in
place from /work (outputs land in MVA_training/ggH_BDT/output/ as in a local run) and tees the
trainer log to output/ray_logs/, since Ray deletes job logs 15 min after the job ends.
The worker has at most 16 CPUs / 64 GB, so the trainer's local Dask client is sized down
(--dask-workers/--dask-memory-limit, default 8 x 6GiB); an existing cached_training_df skips loading.

Sub-commands:
  submit  (AF session WITHOUT a GPU) submit the job; everything after "--" goes to the trainer.
  status  job status + log tail.
  stop    stop the job.
  run     the job entrypoint on the GPU worker (not called by hand).

How to run (from MVA_training/ggH_BDT; Ray is only in the AF global env, the trainer itself runs
with --train-python, by default the copperheadV2 CVMFS pixi env that hpo_ray.py also uses;
--load_path must be on /work or /depot, which the Ray cluster sees):
    /work/pixi/global/.pixi/envs/default/bin/python ray_train_bdt.py submit [--min-gpu-memory-gb 16] \
        [--cpus 16] [--ram-gb 64] [--dask-workers 8] [--dask-memory-limit 6GiB] [--dry-run] -- <trainer args>
    /work/pixi/global/.pixi/envs/default/bin/python ray_train_bdt.py status --job <job id>

Example (the train.sh settings on the Nov21 Run-3 ntuples, all years):
    cd MVA_training/ggH_BDT
    /work/pixi/global/.pixi/envs/default/bin/python ray_train_bdt.py submit -- \
        --name Nov21_2026_FlatDist_ReWgtNormalized --year all \
        -load /work/projects/hmm/shar1172/hmm_ntuples/copperheadV1clean/Run3_nanoAODv15_FilterEvents_Nov21_Final_Syst_LumiSplit/stage1_output \
        -param_search 0 --massDeCorrStrat flatDist --negWgtHandling takeAbsWgts
    /work/pixi/global/.pixi/envs/default/bin/python ray_train_bdt.py status --job raysubmit_XXXX
"""

import argparse
import os
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RAY_GATEWAY = "http://ray-train-gateway:8265"
TRAINER = "my_trainer_withWeight_gpu.py"
DEFAULT_TRAIN_PYTHON = "/cvmfs/cms-af.opensciencegrid.org/paf/pixi/copperheadV2/.pixi/envs/default/bin/python3.11"


def trainer_name(trainer_args):
    """--name/-n value of the trainer args, for the log file name."""
    for flag in ("--name", "-n"):
        if flag in trainer_args and trainer_args.index(flag) + 1 < len(trainer_args):
            return trainer_args[trainer_args.index(flag) + 1]
    return "test"


def submit(args, trainer_args):
    if "--dask-workers" not in trainer_args:
        trainer_args += ["--dask-workers", str(args.dask_workers)]
    if "--dask-memory-limit" not in trainer_args:
        trainer_args += ["--dask-memory-limit", args.dask_memory_limit]
    log = os.path.join(HERE, "output", "ray_logs", f"{trainer_name(trainer_args)}_{time.strftime('%Y%m%dT%H%M%S')}.log")
    run_cmd = [
        "python", os.path.join(HERE, "ray_train_bdt.py"), "run",
        "--train-python", args.train_python, "--log", log, "--", *trainer_args,
    ]
    entrypoint = f"cd {shlex.quote(HERE)} && {shlex.join(run_cmd)}"
    headers = {
        "af-max-workers": "1",
        "af-gpus-per-worker": "1",
        "af-cpus-per-worker": str(args.cpus),
        "af-ram-per-worker-gb": str(args.ram_gb),
    }
    if args.min_gpu_memory_gb:
        headers["af-min-gpu-memory-gb"] = str(args.min_gpu_memory_gb)
    print(f"headers: {headers}\nentrypoint: {entrypoint}\nlog: {log}")
    if args.dry_run:
        return
    from ray.job_submission import JobSubmissionClient

    job_id = JobSubmissionClient(RAY_GATEWAY, headers=headers).submit_job(
        entrypoint=entrypoint, entrypoint_num_gpus=1, runtime_env={"env_vars": {"PYTHONUNBUFFERED": "1"}},
    )
    print(job_id)


def run(args, trainer_args):
    """On the GPU worker: run the trainer with --train-python, stream its output to stdout and --log."""
    os.makedirs(os.path.dirname(args.log), exist_ok=True)
    cmd = [args.train_python, "-u", TRAINER, *trainer_args]
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}\n{shlex.join(cmd)}", flush=True)
    with open(args.log, "w") as log:
        proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
        code = proc.wait()
    print(f"trainer exit code {code}; log {args.log}", flush=True)
    sys.exit(code)


def main():
    argv = sys.argv[1:]
    trainer_args = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[: argv.index("--")] if "--" in argv else argv

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p_submit = sub.add_parser("submit")
    p_submit.add_argument("--min-gpu-memory-gb", type=int, default=16, help="16 = T4; 0 = any GPU (5 GB A100 slices too)")
    p_submit.add_argument("--cpus", type=int, default=16)
    p_submit.add_argument("--ram-gb", type=int, default=64)
    p_submit.add_argument("--dask-workers", type=int, default=8, help="trainer's local Dask workers (loading)")
    p_submit.add_argument("--dask-memory-limit", default="6GiB", help="per Dask worker")
    p_submit.add_argument("--train-python", default=DEFAULT_TRAIN_PYTHON)
    p_submit.add_argument("--dry-run", action="store_true", help="print the job, don't submit")
    p_run = sub.add_parser("run")
    p_run.add_argument("--train-python", required=True)
    p_run.add_argument("--log", required=True)
    for name in ("status", "stop"):
        sub.add_parser(name).add_argument("--job", required=True)
    args = parser.parse_args(argv)

    if args.command == "submit":
        submit(args, trainer_args)
    elif args.command == "run":
        run(args, trainer_args)
    else:
        from ray.job_submission import JobSubmissionClient

        client = JobSubmissionClient(RAY_GATEWAY)
        if args.command == "stop":
            print(client.stop_job(args.job))
        else:
            print(client.get_job_status(args.job))
            print(client.get_job_logs(args.job)[-5000:])


if __name__ == "__main__":
    main()
