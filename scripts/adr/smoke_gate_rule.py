"""smoke of the ADR gate's pass rule in TRAINING (2026-12-09): the real task (Unitree-H1_2-LM7U) built by a next-wave recipe's edit line,
warm-started from a milestone (default sr1_stick_hist_adr @196946) and trained with PPO for --iterations, at the run's END-OF-TRAINING
curriculum levels. No wandb, no queue, no tensorboard: one JSON line per iteration (out/iters.jsonl) and a summary (out/summary.json).

How the parent's state is set (train.py's warm start, plus what measure_gate.py does for the performance-gated ladders):
  - the job edits via QUEUE_JOB_JSON (the queue's path); runner.load(checkpoint) (actor, critic, optimizer; a history checkpoint loads as
    is); the agent override of the sr1 jobs (use_clipped_value_loss False); no critic warm-up unless --critic_warmup_iters (the actor
    trains from iteration 1: the harder test of "training carries on");
  - step-based curricula: common_step_counter = checkpoint iteration x num_steps_per_env, CurriculumManager.compute(None)
    (= --resume_curriculum); ADR: mdp.adr.attach_to_runner (train.py's call: the checkpoint's widths, its ring if it has one);
  - tracking-std ladder and encoder ladder: set to --track_std_level / --enc_ladder_level (default -1 = the last rung) through their own
    state, as measure_gate.py does (a warm start restarts them at rung 0; the run's log shows the last rung, 0.0817 / 0.042).
The levels reached are printed and written to the summary next to the training log's last values (--train_log, read, never written).

    recipes  stick  sr1_stick_hist_adr's line, stick centre "side" (per-side friction, the default since 2026-12-09), ADR over stick only
             all5   sr1_stick_hist_adr5's line, stick centre "side", ADR over all five groups with adr_plant="n3best" (its delay centre
                    replaces the row's 9.0 ms; t41's dr_gain / dr_delay / dr_com / dr_misc 0 as in that row)
             n3x / g3x  the extended plants n3best_x / g3_x: all five groups + enc (passive damping in the stick group, the 12 encoder
                    centres), dr_enc_ankle 0 as well; the trunk's encoder ladder is absent, so --enc_ladder_level does nothing
    --rule rho | quantile   the pass rule (adr_rule; rho = the default, writes no keyword)

    ROBOT_ASSETS_DIR=<aspired-isaac-lab>/assets PYTHONPATH=<checkout>/source/unitree_rl_lab python scripts/adr/smoke_gate_rule.py \
        --recipe stick --rule quantile --num_envs 4096 --iterations 400 --out <scratch dir>
At the end: the state through runner.save (attach_to_runner's wrapper) -> torch.load -> restore_from_infos (the ring and the widths back).
"""
import argparse
import json
import os
import statistics
import sys
import time

from isaaclab.app import AppLauncher

TASK = "Unitree-H1_2-LM7U"
AIL = "/home/aspired-comp-2/Projects/robot_projects/repos/aspired-isaac-lab"
PARENT = f"{AIL}/milestone_checkpoints/sr1_stick_hist_adr_2026-12-08/model_196946.pt"
S8_T41 = ('walk_nominal_y=0.1107, width_target=0.317, width_std=0.0505, near_walk=0.24, lin_cref=0.1099, ang_cref=0.0878, lin_l1_w=-1.1708, '
          'pose_legs_w=2.5747, torso_dev_w=-1.8805, stance_anchor="hold", dr_gain={g}, dr_fric=0.07, dr_delay={d}, dr_com={c}, '
          'dr_enc_ankle={e}, dr_misc={m}, stop_place_w=46.0521, feet_step_price_w=-3.4692, vy_roll_w=-0.9802, yaw_l1_w=-35.0771, '
          'stand_roll_w=-0.5, enc_ap_top=0.0323, enc_floor=0.0232')
RECIPES = {
    "stick": S8_T41.format(g=0.8636, d=0.3521, c=0.5693, m=0.7825, e=0.55) + ', stick=True, stick_centre="side", history_length=5, adr=True, '
             'adr_groups=("stick",)',
    "all5": S8_T41.format(g=0, d=0, c=0, m=0, e=0.55) + ', stick=True, stick_centre="side", history_length=5, adr=True, adr_plant="n3best"',
    **{k: S8_T41.format(g=0, d=0, c=0, m=0, e=0) + ', stick=True, stick_centre="side", history_length=5, adr=True, '
          f'adr_groups=("stick", "gain", "delay", "com", "misc", "enc"), adr_plant="{p}"' for k, p in (("n3x", "n3best_x"), ("g3x", "g3_x"))},
}
BANK = 'self.events.reset_pose_bank.params.__setitem__("bank", "balance_p16c_sw_enc01_2026-10-22_ff_2026-12-08.pt")'
GENE = '__import__("unitree_rl_lab.tasks.locomotion.robots.h1_2.sr_env_cfg", fromlist=["x"]).study_s8_sr(self, {})'

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--recipe", choices=sorted(RECIPES))
ap.add_argument("--rule", choices=("rho", "quantile"))
ap.add_argument("--edit", action="append", default=[], help="(2026-12-10, study s9) the job's edit_raw lines given whole (repeatable) "
                "instead of --recipe / --rule; the env's own ADR rule is used and reported")
ap.add_argument("--num_envs", type=int, default=4096)
ap.add_argument("--iterations", type=int, default=400)
ap.add_argument("--out", required=True)
ap.add_argument("--checkpoint", default=PARENT)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--track_std_level", type=int, default=-1)
ap.add_argument("--enc_ladder_level", type=int, default=-1)
ap.add_argument("--critic_warmup_iters", type=int, default=0)
ap.add_argument("--train_log", default="/tmp/claude-1000/s/961237048141/scratchpad/adr_gate/train_log/output.log",
                help="the parent run's training log (its last iteration's Curriculum/* values are compared with the levels set here)")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
assert args.edit or (args.recipe and args.rule), "give --recipe and --rule, or --edit"
args.headless = True
app = AppLauncher(args).app

os.makedirs(args.out, exist_ok=True)
EDITS = list(args.edit) or [GENE.format(RECIPES[args.recipe] + (', adr_rule="quantile"' if args.rule == "quantile" else "")), BANK]
job = os.path.join(args.out, "job_edits.json")
with open(job, "w") as f:
    json.dump({"job": f"smoke_gate_rule_{args.recipe}_{args.rule}", "edit_raw": EDITS}, f, indent=1)
os.environ["QUEUE_JOB_JSON"] = job

import importlib.metadata as metadata  # noqa: E402

import gymnasium as gym  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401
import torch  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import unitree_rl_lab  # noqa: E402
import unitree_rl_lab.tasks  # noqa: E402,F401
from unitree_rl_lab.tasks.locomotion.mdp import adr as ADR  # noqa: E402
from unitree_rl_lab.tasks.locomotion.mdp import lm7m  # noqa: E402
from unitree_rl_lab.tasks.locomotion.mdp.adr_state import SIDES  # noqa: E402


def last_log_values(path: str) -> dict:
    """Curriculum/* of the LAST iteration block of an rsl_rl console log (the run's end-of-training levels), {} if not readable"""
    if not path or not os.path.isfile(path):
        return {}
    with open(path, "rb") as fh:
        fh.seek(max(0, os.path.getsize(path) - 200_000))
        tail = fh.read().decode("utf-8", "replace").splitlines()
    i = max((k for k, ln in enumerate(tail) if "Learning iteration" in ln), default=None)
    out = {}
    for ln in tail[i:] if i is not None else []:
        if ":" in ln and any(s in ln for s in ("Curriculum/", "Mean reward", "Mean episode length", "Mean action std", "track_lin_vel_xy")):
            k, v = ln.rsplit(":", 1)
            try:
                out[k.strip()] = float(v)
            except ValueError:
                pass
    return out


def set_levels(base, cm, agent_cfg, it: int) -> dict:
    """train.py's --resume_curriculum (step counter + compute(None)) then the two performance-gated ladders at their set rung (module doc)"""
    base.common_step_counter = it * int(agent_cfg.num_steps_per_env)
    cm.compute(env_ids=None)
    term = lambda name: cm._term_cfgs[cm._term_names.index(name)]
    ts = term("track_std").params
    lv = list(ts["levels"])
    base._track_std_level = args.track_std_level % len(lv)
    for n_ in ts["reward_terms"]:
        base.reward_manager.get_term_cfg(n_).params["std"] = lv[base._track_std_level]
    has_enc = "enc_ladder" in cm._term_names          # absent with the ADR enc group (the extended plants: the group owns env.encoder_offset)
    if has_enc:
        el = term("enc_ladder").params
        base._enc_ladder["level"] = args.enc_ladder_level % len(el["levels"])
        lm7m._set_rung(base, el["event_term_name"], el["levels"][base._enc_ladder["level"]])
    cm.compute(env_ids=None)
    cmd = base.command_manager.get_term("base_velocity").cfg
    return {"common_step_counter": int(base.common_step_counter), "track_std_level": base._track_std_level,
            "track_std": {n_: base.reward_manager.get_term_cfg(n_).params["std"] for n_ in ts["reward_terms"]},
            "enc_ladder_level": base._enc_ladder["level"] if has_enc else None,
            "push_robot_velocity_range": base.event_manager.get_term_cfg("push_robot").params["velocity_range"],
            "sustained_push": {k: base.event_manager.get_term_cfg("sustained_push_apply").params[k] for k in ("force_magnitude_range", "duration_range_s")},
            "slew_dec": list(cmd.slew_dec), "cmd_ranges": {k: list(getattr(cmd.ranges, k)) for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")},
            "curriculum_state": {k: (v.item() if hasattr(v, "item") else v) for k, v in cm._curriculum_state.items() if not isinstance(v, dict)}}


class FsProbe:
    """quantile rule: an INDEPENDENT f_s per episode, counted at reward time from the command the tracking reward just scored (an
    instance hook on reward_manager.compute, as measure_gate.py's), compared at every adr_gate call with adr_count's f_s of the same
    valid episodes (the curriculum term wrapped; adr_gate itself unchanged). maxdiff = 0 means adr_count counts exactly the reward's gate."""

    def __init__(self, base, a):
        self.base, self.a = base, a
        self.n = torch.zeros(base.num_envs, device=base.device)
        self.s = torch.zeros(base.num_envs, device=base.device)
        self.maxdiff, self.checked = 0.0, 0
        rm, cm = base.reward_manager, base.curriculum_manager
        p = rm.get_term_cfg(a.track_term).params
        orig = rm.compute

        def compute(dt):
            out = orig(dt=dt)
            cmd = base.command_manager.get_command(p.get("command_name", "base_velocity"))
            self.s += (torch.linalg.norm(cmd, dim=1) < float(p["cmd_thr"])).float()
            self.n += 1.0
            return out
        rm.compute = compute
        tc = cm._term_cfgs[cm._term_names.index("adr")]
        og = tc.func

        def gate(env, env_ids, **kw):
            if env_ids is not None and not isinstance(env_ids, slice) and len(env_ids):
                ids = torch.as_tensor(env_ids, device=base.device, dtype=torch.long)
                v = a.env_valid[ids]
                if bool(v.any()):
                    fc = a.env_stand[ids] / a.env_steps[ids].clamp(min=1.0)
                    fp = self.s[ids] / self.n[ids].clamp(min=1.0)
                    self.maxdiff = max(self.maxdiff, float((fc - fp).abs()[v].max()))
                    self.checked += int(v.sum())
                self.s[ids], self.n[ids] = 0.0, 0.0
            return og(env, env_ids, **kw)
        tc.func = gate


class EpisodeBook:
    """rsl_rl 5's Logger fills rewbuffer / lenbuffer / ep_extras only when it has a writer (log_dir=None here: none). The same bookkeeping,
    writer-free: the mean return and length of the last 100 finished episodes (the console's "Mean reward" / "Mean episode length") and
    the per-iteration mean of Episode_Reward/track_lin_vel_xy over the steps where an episode ended."""

    def __init__(self, n: int, device):
        from collections import deque
        self.cur, self.len = torch.zeros(n, device=device), torch.zeros(n, device=device)
        self.rew, self.lens = deque(maxlen=100), deque(maxlen=100)
        self.track, self.done = [], 0

    def step(self, rewards, dones, extras, intrinsic_rewards=None):
        self.cur += rewards.view(-1)
        self.len += 1.0
        ids = (dones.view(-1) > 0).nonzero(as_tuple=False).squeeze(-1)
        if ids.numel():
            self.rew.extend(self.cur[ids].tolist())
            self.lens.extend(self.len[ids].tolist())
            self.cur[ids], self.len[ids] = 0.0, 0.0
            self.done += int(ids.numel())
            v = extras.get("log", {}).get("Episode_Reward/track_lin_vel_xy")
            if v is not None:
                self.track.append(float(v))

    def take(self) -> dict:
        out = {"reward": statistics.mean(self.rew) if self.rew else None, "ep_len": statistics.mean(self.lens) if self.lens else None,
               "track_lin": sum(self.track) / len(self.track) if self.track else None, "episodes_done": self.done}
        self.track, self.done = [], 0
        return out


def adr_record(a) -> dict:
    out = {"w": dict(a.w), "n_widen": dict(a.n_widen), "n_shrink": dict(a.n_shrink), "n_decisions": a.n_decisions, "skipped": a.skipped,
           "nominal_q": a.nominal_q, "nominal_pass_ema": a.nominal_pass,
           "buf": {f"{g}:{sd}": [a.buf_n[2 * i + j], a.buf_s[2 * i + j]] for i, g in enumerate(a.groups) for j, sd in enumerate(SIDES)}}
    if a.rule == "quantile":
        out.update(ref_count=a.ref.count, ref_a=a.ref.a, ref_b=a.ref.b, ref_r05=a.ref.r05, ref_line=a.ref.line, kernel_changes=a.kernel_changes,
                   count_mismatch=a.count_mismatch, score_n=list(a.score_n), score_s=list(a.score_s), edge_pass_ema=list(a.edge_pass))
    return out


def main():
    print(f"[gate] unitree_rl_lab from {list(unitree_rl_lab.__path__)}; recipe {args.recipe}, rule {args.rule}, {args.num_envs} envs, "
          f"{args.iterations} iterations; edits:\n  " + "\n  ".join(EDITS), flush=True)
    t_start = time.time()
    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    cfg.scene.num_envs, cfg.seed = args.num_envs, args.seed
    agent_cfg = handle_deprecated_rsl_rl_cfg(load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point"), metadata.version("rsl-rl-lib"))
    agent_cfg.seed = args.seed
    agent_cfg.algorithm.use_clipped_value_loss = False          # the sr1 jobs' TRAIN_ARGS
    env = RslRlVecEnvWrapper(gym.make(TASK, cfg=cfg), clip_actions=agent_cfg.clip_actions)
    base = env.unwrapped
    a = base.adr
    if args.edit:
        args.rule = a.rule
    assert a.rule == args.rule, f"the env's ADR rule {a.rule} != --rule {args.rule}"
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)   # no writer: no tensorboard, no wandb
    infos = runner.load(args.checkpoint)
    it0 = int(runner.current_learning_iteration)
    if args.critic_warmup_iters:
        runner.alg.critic_warmup_updates = int(args.critic_warmup_iters)
    cm = base.curriculum_manager
    levels = set_levels(base, cm, agent_cfg, it0)
    msg = ADR.attach_to_runner(base, runner, infos, True)
    parent = last_log_values(args.train_log)
    print(f"[gate] checkpoint @{it0}; ADR: {msg}\n[gate] levels set: {json.dumps(levels, default=str)}\n[gate] the parent's training log, "
          f"last iteration: {json.dumps(parent)}", flush=True)
    dump_yaml(os.path.join(args.out, "env.yaml"), base.cfg)

    rec = open(os.path.join(args.out, "iters.jsonl"), "w")
    log_orig = runner.logger.log
    first_widen = {"it": None}

    book = EpisodeBook(base.num_envs, runner.device)
    step_orig = runner.logger.process_env_step

    def process_env_step(rewards, dones, extras, intrinsic_rewards=None):
        book.step(rewards, dones, extras, intrinsic_rewards)
        return step_orig(rewards, dones, extras, intrinsic_rewards)
    runner.logger.process_env_step = process_env_step

    def log(**kw):
        it = kw["it"]
        ex = base.extras.get("log", {})
        row = {"it": it - it0, **book.take(), "action_std": float(kw["action_std"].mean()),
               "collect_s": kw["collect_time"], "learn_s": kw["learn_time"], "adr": adr_record(a),
               "curr": {k[len("Curriculum/"):]: float(v) for k, v in ex.items() if k.startswith("Curriculum/") and "/adr/" not in k},
               "loss": {k: float(v) for k, v in kw["loss_dict"].items()},
               "rew": {k[len("Episode_Reward/"):]: float(v) for k, v in ex.items() if k.startswith("Episode_Reward/")}}   # the last step's
        #                                                             finished episodes, per term per second (the reward manager's log)
        if probe is not None:
            row["fs_probe"] = [probe.checked, probe.maxdiff]
        if first_widen["it"] is None and sum(a.n_widen.values()):
            first_widen["it"] = it - it0
        rec.write(json.dumps(row, default=str) + "\n")
        rec.flush()
        q = row["adr"]
        extra = (f", ring {q['ref_count']}/{a.ref_n} a {q['ref_a']} b {q['ref_b']} r05 {q['ref_r05']}, scored nominal {q['score_s'][-1]}/"
                 f"{q['score_n'][-1]}, edges " + " ".join(f"{q['score_s'][c]}/{q['score_n'][c]}" for c in range(2 * len(a.groups)))
                 if a.rule == "quantile" else "")
        fmt = lambda x, n: "None" if x is None else f"{x:.{n}f}"
        print(f"[gate] it {it - it0}: reward {fmt(row['reward'], 1)}, ep_len {fmt(row['ep_len'], 0)}, track_lin {fmt(row['track_lin'], 3)}, "
              f"done {row['episodes_done']}, std {row['action_std']:.3f}, widths {a.w}, decisions {a.n_decisions} "
              f"(widen {sum(a.n_widen.values())}, shrink {sum(a.n_shrink.values())}), skipped {a.skipped}, nominal pass {a.nominal_pass}"
              f"{extra}", flush=True)
        return log_orig(**kw)

    runner.logger.log = log
    probe = FsProbe(base, a) if a.rule == "quantile" else None
    t0 = time.time()
    runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
    wall = time.time() - t0
    rec.close()

    # the state through the checkpoint: runner.save (wrapped by attach_to_runner) -> torch.load -> restore_from_infos
    path = os.path.join(args.out, "model_end.pt")
    runner.save(path)
    back = torch.load(path, map_location="cpu", weights_only=False)["infos"]["adr"]
    before = adr_record(a)
    q_before = a.ref.entries() if a.rule == "quantile" else None
    for g in a.groups:
        a.w[g] = 0.0
    rmsg = ADR.restore_from_infos(base, {"adr": back})
    after = adr_record(a)
    ck = {"widths_back": after["w"] == before["w"], "msg": rmsg}
    if a.rule == "quantile":
        q_after = a.ref.entries()
        ck.update(ring_entries=len(back["ref"]["q"]), ring_equal=bool(torch.equal(q_before[0], q_after[0]) and torch.equal(q_before[1], q_after[1])),
                  ref_maxdiff=max(abs(after[k] - before[k]) for k in ("ref_a", "ref_b", "ref_r05")))   # refit on the restored ring: the
                  # same entries in another summation order -> equal to ~1e-16, not bit for bit
    print(f"[gate] checkpoint round trip: {ck}", flush=True)
    summary = {"recipe": args.recipe, "rule": args.rule, "num_envs": args.num_envs, "iterations": args.iterations, "seed": args.seed,
               "checkpoint": args.checkpoint, "checkpoint_iteration": it0, "edits": EDITS, "wall_learn_s": wall,
               "wall_total_s": time.time() - t_start, "s_per_iteration": wall / max(args.iterations, 1), "levels": levels,
               "parent_log_last": parent, "adr_restore_msg": msg, "first_widen_it": first_widen["it"], "end": before,
               "decisions": [list(d) for d in a.decisions], "checkpoint_round_trip": ck,
               "fs_probe": None if probe is None else {"episodes_checked": probe.checked, "max_abs_diff": probe.maxdiff}}
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=str)
    print(f"[gate] DONE {args.recipe} / {args.rule}: {args.iterations} iterations x {args.num_envs} envs in {wall / 60:.1f} min; first widen "
          f"at iteration {first_widen['it']}; widths {a.w}", flush=True)


main()
sys.stdout.flush()
os._exit(0)                       # Isaac's shutdown can hang (train.py's exit watchdog); everything is on disk
