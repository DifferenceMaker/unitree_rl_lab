"""speed of the LOAD-DEPENDENT friction term (2026-12-10, mdp/stick_load.py): simulation steps per second of the walk task
(Unitree-H1_2-LM7U) built by the stick + ADR recipe of scripts/adr/smoke_gate_rule.py (sr1_stick_hist_adr's line, stick centre "side",
ADR over the stick group, history 5) with the load term OFF, at every PHYSICS step, or once per CONTROL step. One variant per process
(run the three one after the other, never in parallel: they share the GPU). No training run, no checkpoint, no queue, no wandb.

  phase A  env.step with zero actions (the default pose targets): --warmup steps, then --steps timed steps (CUDA synchronised at both
           ends) -> env steps / s, physics steps / s (x decimation), ms per env step; the hook's writes in the timed window (expected:
           steps x decimation for physics, steps for control, 0 off) and its own ms per write (an upper bound: the write's device ->
           host copy waits for the queued GPU work, so part of that time is the physics', not the hook's; the wall-clock difference
           between the variants is the real price); the PhysX friction minus the base buffers on the four hip joints (0 when off).
  phase B  --iterations N (default 0, at most 50): PPO FROM SCRATCH through OnPolicyRunner(log_dir=None) = no writer, no tensorboard,
           no wandb; per iteration the runner's collection / learning time -> the collection phase's env steps / s as a training log
           shows it (a fresh policy falls: resets, and with them the load term's draw, are in the price).
  -> <out>/<variant>/env.yaml (the resolved cfg: off vs physics differ ONLY by events.stick_load), <out>/speed.jsonl (one line per
     run), and when an 'off' line of the same num_envs is there, the slowdown against it.

    ROBOT_ASSETS_DIR=<aspired-isaac-lab>/assets PYTHONPATH=<checkout>/source/unitree_rl_lab python scripts/stick/speed_load.py \
        --variant off|physics|control --num_envs 4096 --out <dir> [--steps 200] [--iterations 30] --no-wandb
"""
import argparse
import json
import os
import statistics
import sys
import time

from isaaclab.app import AppLauncher

TASK = "Unitree-H1_2-LM7U"
# = scripts/adr/smoke_gate_rule.py S8_T41 / RECIPES["stick"] / BANK / GENE (sr1_stick_hist_adr's line, stick centre "side")
S8_T41 = ('walk_nominal_y=0.1107, width_target=0.317, width_std=0.0505, near_walk=0.24, lin_cref=0.1099, ang_cref=0.0878, lin_l1_w=-1.1708, '
          'pose_legs_w=2.5747, torso_dev_w=-1.8805, stance_anchor="hold", dr_gain={g}, dr_fric=0.07, dr_delay={d}, dr_com={c}, '
          'dr_enc_ankle={e}, dr_misc={m}, stop_place_w=46.0521, feet_step_price_w=-3.4692, vy_roll_w=-0.9802, yaw_l1_w=-35.0771, '
          'stand_roll_w=-0.5, enc_ap_top=0.0323, enc_floor=0.0232')
RECIPE = S8_T41.format(g=0.8636, d=0.3521, c=0.5693, m=0.7825, e=0.55) + (', stick=True, stick_centre="side", history_length=5, adr=True, '
                                                                          'adr_groups=("stick",)')
LOAD = {"off": "", "physics": ', stick_load=True, stick_load_period="physics"', "control": ', stick_load=True, stick_load_period="control"'}
BANK = 'self.events.reset_pose_bank.params.__setitem__("bank", "balance_p16c_sw_enc01_2026-10-22_ff_2026-12-08.pt")'
GENE = '__import__("unitree_rl_lab.tasks.locomotion.robots.h1_2.sr_env_cfg", fromlist=["x"]).study_s8_sr(self, {})'
MAX_ITERATIONS = 50                                                     # a smoke, never a training

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--variant", choices=sorted(LOAD), required=True)
ap.add_argument("--num_envs", type=int, default=4096)
ap.add_argument("--warmup", type=int, default=20, help="untimed env steps first (compilation, the first resets)")
ap.add_argument("--steps", type=int, default=200, help="timed env steps, zero actions")
ap.add_argument("--iterations", type=int, default=0, help=f"PPO iterations from scratch after phase A (0 = none, at most {MAX_ITERATIONS})")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", required=True)
ap.add_argument("--no-wandb", action="store_true", help="accepted for the smoke-test rule: this script never logs anywhere (no runner writer)")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
assert 0 <= args.iterations <= MAX_ITERATIONS, f"--iterations {args.iterations}: a smoke is at most {MAX_ITERATIONS} iterations"
args.headless = True
os.environ["WANDB_MODE"] = "disabled"
app = AppLauncher(args).app

out_dir = os.path.join(args.out, args.variant)
os.makedirs(out_dir, exist_ok=True)
EDITS = [GENE.format(RECIPE + LOAD[args.variant]), BANK]
job = os.path.join(out_dir, "job_edits.json")
with open(job, "w") as f:
    json.dump({"job": f"speed_load_{args.variant}", "edit_raw": EDITS}, f, indent=1)
os.environ["QUEUE_JOB_JSON"] = job

import importlib.metadata as metadata  # noqa: E402

import gymnasium as gym  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401
import torch  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import unitree_rl_lab  # noqa: E402
import unitree_rl_lab.tasks  # noqa: E402,F401
from unitree_rl_lab.tasks.locomotion.robots.h1_2 import stick_load_ranges as RL  # noqa: E402


def sync(dev):
    if torch.device(dev).type == "cuda":
        torch.cuda.synchronize()


def hip_added(robot, jids):
    """PhysX dynamic friction minus the base buffer on the four hip joints, (N, 4) Nm: the load term's mu |tau_m| (0 when off)"""
    live = robot.root_physx_view.get_dof_friction_properties()[:, jids, 1]           # CPU
    return live - robot.data.joint_dynamic_friction_coeff[:, jids].cpu()


def main():
    print(f"[speed] unitree_rl_lab from {list(unitree_rl_lab.__path__)}; variant {args.variant}, {args.num_envs} envs; edits:\n  "
          + "\n  ".join(EDITS), flush=True)
    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    cfg.scene.num_envs, cfg.seed = args.num_envs, args.seed
    has_event = getattr(cfg.events, "stick_load", None) is not None
    assert has_event == (args.variant != "off"), f"events.stick_load present {has_event} with variant {args.variant}"
    if has_event:
        assert cfg.events.stick_load.params["period"] == args.variant, cfg.events.stick_load.params
    env = gym.make(TASK, cfg=cfg)
    base = env.unwrapped
    robot = base.scene["robot"]
    dev = base.device
    dec = int(base.cfg.decimation)
    dump_yaml(os.path.join(out_dir, "env.yaml"), base.cfg)
    jids = [int(robot.find_joints(f"^{n}$")[0][0]) for n in RL.JOINTS]

    # ── phase A: env.step, zero actions ──
    env.reset()
    sl = getattr(base, "_stick_load", None)
    assert (sl is None) == (args.variant == "off"), f"the hook installed: {sl is not None}, variant {args.variant}"
    act = torch.zeros(base.num_envs, base.action_manager.total_action_dim, device=dev)
    for _ in range(args.warmup):
        env.step(act)
    sync(dev)
    w0, tw0 = (sl.writes, sl.t_write) if sl is not None else (0, 0.0)
    t0 = time.perf_counter()
    for _ in range(args.steps):
        env.step(act)
    sync(dev)
    wall = time.perf_counter() - t0
    writes, t_hook = (sl.writes - w0, sl.t_write - tw0) if sl is not None else (0, 0.0)
    want = {"off": 0, "physics": args.steps * dec, "control": args.steps}[args.variant]
    added = hip_added(robot, jids)
    a = {"variant": args.variant, "num_envs": base.num_envs, "decimation": dec, "steps": args.steps, "wall_s": wall,
         "env_steps_per_s": base.num_envs * args.steps / wall, "physics_steps_per_s": base.num_envs * args.steps * dec / wall,
         "ms_per_env_step": wall / args.steps * 1e3, "hook_writes": writes, "hook_writes_expected": want,
         "hook_ms_per_write": t_hook / writes * 1e3 if writes else None, "hook_share_of_wall": t_hook / wall,
         "hip_added_mean_nm": {n: float(added[:, i].mean()) for i, n in enumerate(RL.JOINTS)},
         "hip_added_max_nm": float(added.abs().max()), "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
         "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    print(f"[speed] phase A ({args.variant}): {args.steps} env steps x {base.num_envs} envs in {wall:.2f} s = {a['env_steps_per_s']:.0f} env "
          f"steps/s, {a['physics_steps_per_s']:.0f} physics steps/s, {a['ms_per_env_step']:.1f} ms per env step; hook writes {writes} "
          f"(expected {want}{' OK' if writes == want else ' CHECK'}), "
          + (f"{a['hook_ms_per_write']:.2f} ms per write = {a['hook_share_of_wall']:.0%} of the wall (upper bound); " if writes else "")
          + "PhysX - base friction on the hips, mean Nm: " + ", ".join(f"{n.replace('_joint', '')} {v:.3f}" for n, v in
                                                                      a["hip_added_mean_nm"].items())
          + f" (max |.| {a['hip_added_max_nm']:.3f})", flush=True)

    # ── phase B: a few PPO iterations from scratch, the collection speed a training log shows ──
    if args.iterations:
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
        from rsl_rl.runners import OnPolicyRunner
        agent_cfg = handle_deprecated_rsl_rl_cfg(load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point"), metadata.version("rsl-rl-lib"))
        agent_cfg.seed = args.seed
        venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(venv, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)   # no writer: nothing logged
        rows = []
        log_orig = runner.logger.log

        def log(**kw):
            rows.append((float(kw["collect_time"]), float(kw["learn_time"])))
            return log_orig(**kw)
        runner.logger.log = log
        t1 = time.perf_counter()
        runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
        per_it = base.num_envs * int(agent_cfg.num_steps_per_env)
        use = rows[2:] if len(rows) > 4 else rows                       # the first two iterations: warm-up
        col = statistics.median(r[0] for r in use)
        a.update(ppo_iterations=len(rows), ppo_wall_s=time.perf_counter() - t1, ppo_steps_per_iteration=per_it,
                 ppo_collect_s_median=col, ppo_learn_s_median=statistics.median(r[1] for r in use),
                 ppo_collect_env_steps_per_s=per_it / col)
        print(f"[speed] phase B ({args.variant}): {len(rows)} PPO iterations from scratch, {per_it} env steps each; median collection "
              f"{col:.2f} s = {a['ppo_collect_env_steps_per_s']:.0f} env steps/s, median learning {a['ppo_learn_s_median']:.2f} s"
              + (f"; hook writes {sl.writes}" if sl is not None else ""), flush=True)

    with open(os.path.join(args.out, "speed.jsonl"), "a") as f:
        f.write(json.dumps(a) + "\n")
    ref = None
    for line in open(os.path.join(args.out, "speed.jsonl")):
        r = json.loads(line)
        if r["variant"] == "off" and r["num_envs"] == a["num_envs"] and r["steps"] == a["steps"]:
            ref = r                                                      # the latest 'off' run of the same size
    if ref is not None and args.variant != "off":
        msg = f"[speed] vs off ({ref['made']}): env steps/s {a['env_steps_per_s'] / ref['env_steps_per_s'] - 1:+.1%}"
        if "ppo_collect_env_steps_per_s" in a and "ppo_collect_env_steps_per_s" in ref:
            msg += f", PPO collection {a['ppo_collect_env_steps_per_s'] / ref['ppo_collect_env_steps_per_s'] - 1:+.1%}"
        print(msg, flush=True)
    print(f"[speed] RESULT {json.dumps(a)}", flush=True)


main()
sys.stdout.flush()
os._exit(0)
