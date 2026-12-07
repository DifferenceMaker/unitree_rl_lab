"""dump a task's RESOLVED env cfg the way train.py writes params/env.yaml (isaaclab.utils.io.dump_yaml of the env cfg), WITHOUT a
simulation, a runner or a log dir: the lineage proof of the stick-friction change (2026-12-07). The cfg is loaded from the gym registry
(load_cfg_from_registry = what hydra_task_config starts from); a job's edit_raw lines are applied by the task's own __post_init__ through
QUEUE_JOB_JSON, exactly as on the queue.

    PYTHONPATH=<worktree>/source/unitree_rl_lab python scripts/stick/dump_env_cfg.py --task Unitree-H1_2-LM7U \
        --edit '__import__("unitree_rl_lab.tasks.locomotion.robots.h1_2.s8_env_cfg", fromlist=["x"]).study_s8(self)' --out /tmp/x/env.yaml

One cfg per process (a gene may mutate shared module-level cfg objects; a fresh process keeps every dump independent).
"""
import argparse
import json
import os
import sys
import tempfile

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True)
ap.add_argument("--edit", action="append", default=[], help="an edit_raw line (repeatable); none = the task's base cfg")
ap.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app

if args.edit:
    fd, path = tempfile.mkstemp(suffix=".json", prefix="dump_env_cfg_")
    with os.fdopen(fd, "w") as f:
        json.dump({"job": "dump_env_cfg", "edit_raw": list(args.edit)}, f)
    os.environ["QUEUE_JOB_JSON"] = path
else:
    os.environ.pop("QUEUE_JOB_JSON", None)

import isaaclab_tasks  # noqa: E402,F401
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import unitree_rl_lab  # noqa: E402
import unitree_rl_lab.tasks  # noqa: E402,F401

print(f"[dump_env_cfg] unitree_rl_lab from {list(unitree_rl_lab.__path__)}", flush=True)
cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
if args.edit:
    os.unlink(path)                                       # the job json is read in the cfg's __post_init__: no longer needed
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
dump_yaml(args.out, cfg)
print(f"[dump_env_cfg] {args.task} ({len(args.edit)} edit line(s)) -> {args.out}", flush=True)
app.close()
sys.exit(0)
