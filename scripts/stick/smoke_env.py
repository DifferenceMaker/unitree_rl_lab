"""smoke of the stick gene in the REAL task (2026-12-07): Unitree-H1_2-LM7U + study_s8_stick (the s8 parent + the stick friction
band), <= 64 envs, zero actions (the default pose targets), no runner, no training, no logging. Checks: the startup event ran inside
the env (its proof line), the PhysX friction read back per env per joint lies inside each joint's band and differs between envs and
between left and right, the env steps without NaN, and how long one friction write takes (the cost of event_mode "reset").

    ROBOT_ASSETS_DIR=<aspired-isaac-lab>/assets PYTHONPATH=<wt>/source/unitree_rl_lab python scripts/stick/smoke_env.py [--num_envs 64]
"""
import argparse
import json
import os
import sys
import tempfile
import time

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--num_envs", type=int, default=64)
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--edit", default='__import__("unitree_rl_lab.tasks.locomotion.robots.h1_2.stick_env_cfg", fromlist=["x"]).study_s8_stick(self)')
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app

fd, path = tempfile.mkstemp(suffix=".json", prefix="stick_smoke_")
with os.fdopen(fd, "w") as f:
    json.dump({"job": "stick_smoke", "edit_raw": [args.edit]}, f)
os.environ["QUEUE_JOB_JSON"] = path

import gymnasium as gym  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401
import torch  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import unitree_rl_lab  # noqa: E402
import unitree_rl_lab.tasks  # noqa: E402,F401
from unitree_rl_lab.tasks.locomotion.mdp import stick as ST  # noqa: E402

TASK = "Unitree-H1_2-LM7U"


def main():
    print(f"[smoke] unitree_rl_lab from {list(unitree_rl_lab.__path__)}", flush=True)
    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    cfg.scene.num_envs = args.num_envs
    cfg.seed = 1
    ev = cfg.events.stick_friction
    table = ev.params["fs_range_per_joint"]
    env = gym.make(TASK, cfg=cfg)
    base = env.unwrapped
    robot = base.scene["robot"]
    jids = [robot.find_joints(f"^{n}$")[0][0] for n in table]
    live = ST.stick_live_fs(robot, jids)                                   # (N, 13, 3)
    lo = torch.tensor([v[0] for v in table.values()])
    hi = torch.tensor([v[1] for v in table.values()])
    inside = bool(((live[:, :, 1] >= lo - 1e-5) & (live[:, :, 1] <= hi + 1e-5)).all())
    static_eq = bool(torch.allclose(live[:, :, 0], live[:, :, 1] * float(ev.params["static_ratio"]), atol=1e-6))
    others = [j for j in range(robot.num_joints) if j not in jids]
    rest_zero = float(ST.stick_live_fs(robot)[:, others].abs().max())
    spread = float(live[:, :, 1].std(dim=0).min())
    li, ri = list(table).index("left_ankle_pitch_joint"), list(table).index("right_ankle_pitch_joint")
    lr_diff = float((live[:, li, 1] - live[:, ri, 1]).abs().mean())
    print(f"[smoke] PhysX friction after startup: inside every joint's band {inside}; static = {ev.params['static_ratio']} x dynamic {static_eq}; "
          f"joints outside the table max {rest_zero:.2e}; smallest per-joint spread over envs {spread:.3f} Nm; mean |L - R| ankle pitch "
          f"{lr_diff:.3f} Nm", flush=True)
    obs, _ = env.reset()
    act = torch.zeros(base.num_envs, base.action_manager.total_action_dim, device=base.device)
    t0 = time.perf_counter()
    bad = 0
    for k in range(args.steps):
        obs, rew, term, trunc, extras = env.step(act)
        bad += int(not torch.isfinite(robot.data.joint_pos).all())
    dt_step = (time.perf_counter() - t0) / args.steps
    after = ST.stick_live_fs(robot, jids)
    kept = bool(torch.equal(after, live))
    # the cost of one write over all envs (= event_mode reset's per-call price; dominated by the full-tensor PhysX get / set)
    t1 = time.perf_counter()
    ST.write_stick_friction(robot, torch.arange(base.num_envs), jids, after[:, :, 1].clone(), float(ev.params["static_ratio"]))
    t_w = (time.perf_counter() - t1) * 1e3
    print(f"[smoke] {args.steps} env steps with zero actions: non-finite joint states in {bad} steps; {dt_step * 1e3:.1f} ms per env step; "
          f"friction unchanged through the steps and resets {kept}; one write of all {base.num_envs} envs {t_w:.1f} ms", flush=True)
    ok = inside and static_eq and rest_zero == 0.0 and spread > 0.0 and bad == 0 and kept
    print("[smoke] " + ("PASS" if ok else "FAIL"), flush=True)


main()
os.unlink(path)
sys.stdout.flush()
os._exit(0)
