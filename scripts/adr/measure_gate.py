"""measure_gate (2026-12-09): a MEASUREMENT of the ADR gate's pass rule on real episodes (no training, no logger, no wandb). The task runs
as a trained run left it (its job edits, its checkpoint acting, its curricula at their END-OF-TRAINING levels) and every ended episode is
written as ONE ROW: boundary tag, time-out, length, q exactly as mdp.adr.adr_gate computes it, the commands the episode drew, the tracking
it achieved, the pushes it took, the stick friction it was drawn. A second section (--analyse, numpy only) scores candidate pass rules.

How the run's state is restored (train.py's warm start, done here by hand):
  - env edits: the run's overrides.json edit_raw -> a job json -> QUEUE_JOB_JSON (the queue's own path);
  - step-based curricula (push, sustained push, slew ramp): env.common_step_counter = checkpoint iteration x num_steps_per_env, then
    CurriculumManager.compute(None) (= train.py --resume_curriculum);
  - ADR: mdp.adr.restore_from_infos(checkpoint infos) (widths, buffers; q_nom re-estimated, as in training); its width DECISIONS are
    frozen afterwards (n_buffer -> 2^62) so every episode is scored at the restored widths;
  - performance-gated ladders (tracking std, encoder offsets) restart at rung 0 on a warm start: set to --track_std_level /
    --enc_ladder_level (default -1 = the last rung) through their own state (env._track_std_level, env._enc_ladder, lm7m._set_rung).
Hooks (instance-level, nothing in the training code changes): reward_manager.compute (per-step accumulators on the GPU, after the reward
of the step), the curriculum term of adr_gate (the row of every ended episode, read BEFORE adr_gate scores it and the reset redraws the
env), the push_robot / sustained_push_apply event functions (push count and size).

  measure: ROBOT_ASSETS_DIR=<assets> PYTHONPATH=<checkout>/source/unitree_rl_lab python scripts/adr/measure_gate.py \
               --checkpoint <milestone>/model_196946.pt --overrides <milestone>/overrides.json --out <dir> [--actions mean|sample]
  analyse: python scripts/adr/measure_gate.py --analyse <dir>/rows.csv   (also run at the end of a measurement)
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

TASK = "Unitree-H1_2-LM7U"
RHO, T_HI, T_LO, N_BUF = 0.85, 0.90, 0.60, 256

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--analyse", default=None, help="rows.csv of a finished measurement: analysis only (numpy, no simulator)")
ap.add_argument("--checkpoint", help="the run's checkpoint (acts; its infos carry the ADR state)")
ap.add_argument("--overrides", help="the run's overrides.json: its edit_raw = the job's env edits")
ap.add_argument("--out", help="output directory (rows.csv, meta.json, env.yaml, analysis)")
ap.add_argument("--num_envs", type=int, default=1024)
ap.add_argument("--steps", type=int, default=15000)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--actions", choices=("mean", "sample"), default="mean",
                help="mean = the inference policy (deterministic); sample = the actor's Gaussian, as the training rollouts act")
ap.add_argument("--track_std_level", type=int, default=-1, help="rung of curriculum.track_std (-1 = last)")
ap.add_argument("--enc_ladder_level", type=int, default=-1, help="rung of curriculum.enc_ladder (-1 = last)")
ap.add_argument("--step_counter", type=int, default=None, help="default: checkpoint iteration x num_steps_per_env")
ap.add_argument("--episode_s", type=float, default=None, help="DEBUG ONLY: shorter episodes (a pipeline test, never a measurement)")
ap.add_argument("--flush_every", type=int, default=250)
if "--analyse" not in sys.argv:
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()

# per-env sums over the running episode (GPU); "stand" = the reward's standing gate |cmd| < cmd_thr, "move" = not stand,
# "walk" = |cmd_xy| >= cmd_thr (a pure turn is move but not walk)
ACC = ("n", "n_stand", "n_walk", "vx", "vy", "wz", "spd", "spd_walk", "err", "err_move", "err_stand", "yerr", "yerr_move",
       "k_stand", "k_move", "prog", "drift", "n_res", "n_push", "push_max", "n_spush")
COLS = ("step", "env", "valid", "group", "side", "timed_out", "cause", "ep_len", "q", "q_check", "q_nom_live", "pass_live", "bank",
        "f_stand", "f_turn", "f_walk", "cmd_vx", "cmd_vy", "cmd_wz", "cmd_spd", "cmd_spd_walk", "n_res", "err", "err_move",
        "err_stand", "yerr", "yerr_move", "q_stand", "q_move", "prog_ratio", "drift_stand", "n_push", "push_max", "n_spush",
        "fric_ratio")


# ══ measurement ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
class Probe:
    """the per-step accumulators and the three hooks; rows stay on the GPU until flush()"""

    def __init__(self, base, a, torch, quat_apply_inverse, yaw_quat, stick_joints):
        self.t, self.base, self.a = torch, base, a
        self.qai, self.yq = quat_apply_inverse, yaw_quat
        self.rm = base.reward_manager
        self.k_idx = self.rm._term_names.index(a.track_term)
        self.w = float(self.rm.get_term_cfg(a.track_term).weight)
        self.thr = float(self.rm.get_term_cfg(a.track_term).params.get("cmd_thr", 0.03))
        self.cmd = base.command_manager.get_term("base_velocity")
        self.robot = base.scene["robot"]
        self.jf = stick_joints
        lo, hi = a.lo0["stick"], a.hi0["stick"]
        self.fric_c = 0.5 * (lo + hi)                                   # the band centre per joint (width 0)
        N, dev = base.num_envs, base.device
        self.acc = {k: torch.zeros(N, device=dev) for k in ACC}
        self.prev_tl = self.cmd.time_left.clone()
        self.fresh = torch.ones(N, dtype=torch.bool, device=dev)
        self.bank = torch.zeros(N, device=dev)
        self.rows = []

    def install(self):
        rm, cm, em = self.rm, self.base.curriculum_manager, self.base.event_manager
        orig_compute = rm.compute

        def compute(dt):
            out = orig_compute(dt=dt)
            self.step()
            return out
        rm.compute = compute
        i = [n for n, tc in zip(cm._term_names, cm._term_cfgs) if getattr(tc.func, "__name__", "") == "adr_gate"]
        assert len(i) == 1, f"one adr_gate curriculum term expected, got {i}"
        tc = cm._term_cfgs[cm._term_names.index(i[0])]
        self.orig_gate, tc.func = tc.func, self.gate
        for name, fn in (("push_robot", self.on_push), ("sustained_push_apply", self.on_spush)):
            e = em.get_term_cfg(name)
            setattr(self, "orig_" + name, e.func)
            e.func = fn

    def step(self):
        """one step, after the reward: the same command / velocity the reward just scored"""
        t, A = self.t, self.acc
        c = self.base.command_manager.get_command("base_velocity")
        d = self.robot.data
        v = self.qai(self.yq(d.root_quat_w), d.root_lin_vel_w)[:, :2]            # yaw frame, as track_lin_vel_xy_split
        cxy, sc = c[:, :2], c[:, :2].norm(dim=1)
        stand = (c.norm(dim=1) < self.thr).float()
        move, walk = 1.0 - stand, (sc >= self.thr).float()
        e = (cxy - v).norm(dim=1)
        ye = (c[:, 2] - d.root_ang_vel_b[:, 2]).abs()
        k = self.rm._step_reward[:, self.k_idx] / self.w                         # the kernel value of this step
        u = cxy / sc.clamp(min=1e-6).unsqueeze(1)
        for key, val in (("n", 1.0), ("n_stand", stand), ("n_walk", walk), ("vx", c[:, 0].abs()), ("vy", c[:, 1].abs()),
                         ("wz", c[:, 2].abs()), ("spd", sc), ("spd_walk", sc * walk), ("err", e), ("err_move", e * move),
                         ("err_stand", e * stand), ("yerr", ye), ("yerr_move", ye * move), ("k_stand", k * stand),
                         ("k_move", k * move), ("prog", (v * u).sum(dim=1) * walk), ("drift", v.norm(dim=1) * stand)):
            A[key] += val
        tl = self.cmd.time_left
        A["n_res"] += ((tl > self.prev_tl + 1e-6) & ~self.fresh).float()     # a resample inside the episode (not its reset draw)
        self.prev_tl.copy_(tl)
        hold = getattr(self.base, "_lm7h_hold", None)
        if hold is not None:
            self.bank = t.where(self.fresh, (hold > 0).float(), self.bank)
        self.fresh[:] = False

    def _ids(self, env_ids):
        return self.t.as_tensor(env_ids, device=self.base.device, dtype=self.t.long)

    def on_push(self, env, env_ids, **kw):
        ids = self._ids(env_ids)
        before = self.robot.data.root_com_vel_w[ids, :2].clone()
        out = self.orig_push_robot(env, env_ids, **kw)
        dv = (self.robot.data.root_com_vel_w[ids, :2] - before).norm(dim=1)
        self.acc["n_push"][ids] += 1.0
        self.acc["push_max"][ids] = self.t.maximum(self.acc["push_max"][ids], dv)
        return out

    def on_spush(self, env, env_ids, **kw):
        self.acc["n_spush"][self._ids(env_ids)] += 1.0
        return self.orig_sustained_push_apply(env, env_ids, **kw)

    def gate(self, env, env_ids, **kw):
        """the adr_gate curriculum term, wrapped: the row of each ended episode first, then adr_gate itself (unchanged)"""
        if env_ids is None or isinstance(env_ids, slice) or len(env_ids) == 0:
            return self.orig_gate(env, env_ids, **kw)
        t, a, A = self.t, self.a, self.acc
        ids = self._ids(env_ids)
        L = env.episode_length_buf[ids].clamp(min=1).float()
        q = env.reward_manager._episode_sums[a.track_term][ids] / (self.w * env.step_dt * L)    # = adr_gate's q
        to = env.termination_manager.time_outs[ids]
        qn = a.nominal_q
        pass_live = (to & (q >= a.rho * qn)).float() if qn is not None else t.full_like(q, -1.0)
        dones = env.termination_manager._term_dones[ids].float()
        cause = t.where(dones.any(dim=1), dones.argmax(dim=1).float(), t.full_like(q, -1.0))
        n = A["n"][ids].clamp(min=1)
        nan = t.full_like(q, float("nan"))
        div = lambda s, c: t.where(c > 0, s / c.clamp(min=1), nan)
        ns, nw = A["n_stand"][ids], A["n_walk"][ids]
        nm = A["n"][ids] - ns
        fr = self.robot.data.joint_dynamic_friction_coeff[ids][:, self.jf]
        cols = [t.full_like(q, float(env.common_step_counter)), ids.float(), a.env_valid[ids].float(), a.env_group[ids].float(),
                a.env_side[ids].float(), to.float(), cause, L, q, (A["k_stand"][ids] + A["k_move"][ids]) / n,
                t.full_like(q, -1.0 if qn is None else qn), pass_live, self.bank[ids],
                ns / n, (nm - nw) / n, nw / n, A["vx"][ids] / n, A["vy"][ids] / n, A["wz"][ids] / n, A["spd"][ids] / n,
                div(A["spd_walk"][ids], nw), A["n_res"][ids], A["err"][ids] / n, div(A["err_move"][ids], nm),
                div(A["err_stand"][ids], ns), A["yerr"][ids] / n, div(A["yerr_move"][ids], nm), div(A["k_stand"][ids], ns),
                div(A["k_move"][ids], nm), t.where(A["spd_walk"][ids] > 0, A["prog"][ids] / A["spd_walk"][ids].clamp(min=1e-6), nan),
                div(A["drift"][ids], ns), A["n_push"][ids], A["push_max"][ids], A["n_spush"][ids], (fr / self.fric_c).mean(dim=1)]
        self.rows.append(t.cat([t.stack(cols, dim=1), fr], dim=1))
        for v in A.values():
            v[ids] = 0.0
        self.fresh[ids] = True
        return self.orig_gate(env, env_ids, **kw)

    def flush(self, f):
        if self.rows:
            np.savetxt(f, self.t.cat(self.rows).cpu().numpy(), delimiter=",", fmt="%.7g")
            f.flush()
            self.rows = []


def measure():
    app = AppLauncher(args).app  # noqa: F841
    assert args.checkpoint and args.overrides and args.out, "--checkpoint, --overrides and --out are required for a measurement"
    os.makedirs(args.out, exist_ok=True)
    with open(args.overrides) as f:
        ov = json.load(f)
    job = os.path.join(args.out, "job_edits.json")
    with open(job, "w") as f:
        json.dump({"job": "measure_gate", "edit_raw": ov["edit_raw"]}, f, indent=1)
    os.environ["QUEUE_JOB_JSON"] = job

    import importlib.metadata as metadata
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    import torch
    from isaaclab.utils.io import dump_yaml
    from isaaclab.utils.math import quat_apply_inverse, yaw_quat
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from rsl_rl.runners import OnPolicyRunner
    import unitree_rl_lab.tasks  # noqa: F401
    from unitree_rl_lab.tasks.locomotion.mdp import adr as ADR
    from unitree_rl_lab.tasks.locomotion.mdp import lm7m

    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    cfg.scene.num_envs, cfg.seed = args.num_envs, args.seed
    if args.episode_s:
        cfg.episode_length_s = float(args.episode_s)
    env = RslRlVecEnvWrapper(gym.make(TASK, cfg=cfg))                     # the initial reset (never scored)
    base = env.unwrapped
    agent_cfg = handle_deprecated_rsl_rl_cfg(load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point"), metadata.version("rsl-rl-lib"))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    infos = runner.load(args.checkpoint, load_cfg={"actor": True, "iteration": True}, strict=True)
    it = int(runner.current_learning_iteration)
    policy = runner.get_inference_policy(device=base.device)
    actor = runner.alg.actor

    # train.py's order: the step counter (+ compute(None)), then ADR's restore; then the two ladders a warm start restarts
    cm = base.curriculum_manager
    base.common_step_counter = args.step_counter if args.step_counter is not None else it * int(agent_cfg.num_steps_per_env)
    cm.compute(env_ids=None)
    adr_msg = ADR.restore_from_infos(base, infos)
    a = base.adr
    a.n_buffer = 1 << 62                                                   # widths frozen at the restored state
    term = lambda name: cm._term_cfgs[cm._term_names.index(name)]
    ts = term("track_std").params
    lv = list(ts["levels"])
    base._track_std_level = args.track_std_level % len(lv)
    for n_ in ts["reward_terms"]:
        base.reward_manager.get_term_cfg(n_).params["std"] = lv[base._track_std_level]
    el = term("enc_ladder").params
    base._enc_ladder["level"] = args.enc_ladder_level % len(el["levels"])
    lm7m._set_rung(base, el["event_term_name"], el["levels"][base._enc_ladder["level"]])
    cm.compute(env_ids=None)
    state = {k: (v.item() if hasattr(v, "item") else v) for k, v in cm._curriculum_state.items()}
    levels = {"common_step_counter": int(base.common_step_counter), "track_std_level": base._track_std_level,
              "track_std": {n_: base.reward_manager.get_term_cfg(n_).params["std"] for n_ in ts["reward_terms"]},
              "enc_ladder_level": base._enc_ladder["level"],
              "enc_offset_range_per_joint": base.event_manager.get_term_cfg(el["event_term_name"]).params.get("offset_range_per_joint"),
              "push_robot_velocity_range": base.event_manager.get_term_cfg("push_robot").params["velocity_range"],
              "sustained_push": {k: base.event_manager.get_term_cfg("sustained_push_apply").params[k]
                                 for k in ("force_magnitude_range", "duration_range_s")},
              "slew_dec": list(base.command_manager.get_term("base_velocity").cfg.slew_dec),
              "cmd_ranges": {k: list(getattr(base.command_manager.get_term("base_velocity").cfg.ranges, k))
                             for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")},
              "adr_widths": dict(a.w), "curriculum_state": state}
    print(f"[measure] checkpoint @{it}; {adr_msg}; levels {json.dumps(levels, default=str)}", flush=True)
    dump_yaml(os.path.join(args.out, "env.yaml"), base.cfg)               # train.py dumps at this point too (lineage diff)

    stick = ADR._cols(a, base.scene["robot"], "stick")["joints"]
    probe = Probe(base, a, torch, quat_apply_inverse, yaw_quat, stick)
    probe.install()
    base.episode_length_buf = torch.randint_like(base.episode_length_buf, high=int(base.max_episode_length))   # rsl_rl's start
    obs = env.get_observations()
    rows = os.path.join(args.out, "rows.csv")
    f = open(rows, "w")
    f.write(",".join(COLS + tuple("fric_" + n_ for n_ in a.params["stick"])) + "\n")
    t0 = time.perf_counter()
    for i in range(1, args.steps + 1):
        with torch.inference_mode():
            act = actor(obs, stochastic_output=True) if args.actions == "sample" else policy(obs)
        obs, _, _, _ = env.step(act)
        if i % args.flush_every == 0 or i == args.steps:
            probe.flush(f)
        if i % 1000 == 0 or i == args.steps:
            dt = time.perf_counter() - t0
            print(f"[measure] step {i}/{args.steps} ({dt / i * 1e3:.1f} ms/step, {dt / 60:.1f} min); live q_nom {a.nominal_q}, "
                  f"nominal_pass {a.nominal_pass}, nominal time-outs {a.nominal_n}", flush=True)
    f.close()
    wall = time.perf_counter() - t0
    with open(args.checkpoint, "rb") as fh:
        md5 = hashlib.md5(fh.read()).hexdigest()
    meta = {"task": TASK, "checkpoint": os.path.basename(args.checkpoint), "checkpoint_md5": md5, "iteration": it,
            "edit_raw": ov["edit_raw"], "num_envs": args.num_envs, "steps": args.steps, "seed": args.seed, "actions": args.actions,
            "episode_s": base.max_episode_length_s, "max_episode_length": int(base.max_episode_length), "step_dt": base.step_dt,
            "debug_short_episodes": bool(args.episode_s), "wall_s": wall, "ms_per_step": wall / args.steps * 1e3,
            "levels": levels, "adr_restore": adr_msg, "termination_terms": list(base.termination_manager._term_names),
            "live_end": {"nominal_q": a.nominal_q, "nominal_pass": a.nominal_pass, "nominal_n": a.nominal_n,
                         "buf_n": a.buf_n, "buf_s": a.buf_s, "widths": dict(a.w)},
            "stick_joints": list(a.params["stick"])}
    with open(os.path.join(args.out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1, default=str)
    print(f"[measure] {args.steps} steps x {args.num_envs} envs in {wall / 60:.1f} min -> {rows}", flush=True)
    analyse(rows)


# ══ analysis (numpy only) ═════════════════════════════════════════════════════════════════════════════════════════════════════════
def rate(m):
    """pass rate, binomial standard error sqrt(p (1 - p) / n), n"""
    n = int(m.size)
    p = float(m.mean()) if n else float("nan")
    return {"p": p, "se": math.sqrt(p * (1 - p) / n) if n else float("nan"), "n": n}


def gate_odds(p):
    """P(a 256-episode buffer mean >= t_hi) and P(<= t_lo) at a true pass rate p (normal approximation)"""
    s = math.sqrt(max(p * (1 - p), 1e-12) / N_BUF)
    phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
    return {"p_widen": phi((p - T_HI) / s), "p_shrink": phi((T_LO - p) / s)}


def design(R, quad=True):
    """the command statistics of each episode as a regression design (NaN -> 0: no walking step)"""
    fs, ft = R["f_stand"], R["f_turn"]
    sw = np.nan_to_num(R["cmd_spd_walk"])
    cols = [np.ones_like(fs), fs, ft, R["cmd_vx"], R["cmd_vy"], R["cmd_wz"], R["cmd_spd"], sw, R["n_res"]]
    if quad:
        cols += [fs * fs, fs * sw, sw * sw, R["cmd_wz"] * R["cmd_wz"], fs * R["cmd_wz"]]
    return np.stack(cols, 1)


def fit(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def r2(y, yh):
    return float(1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2))


def cv_r2(X, y, folds=5, seed=0):
    idx = np.random.default_rng(seed).permutation(len(y))
    yh = np.empty_like(y)
    for k in range(folds):
        te = idx[k::folds]
        tr = np.setdiff1d(idx, te)
        yh[te] = X[te] @ fit(X[tr], y[tr])
    return r2(y, yh)


FS_EDGES = (0.0, 0.05, 0.25, 0.5, 0.75, 1.0001)
SPD_EDGES = (0.2, 0.4)          # m/s, mean commanded |v_xy| over the walk steps
WZ_EDGE = 0.15                  # rad/s, mean commanded |wz| over the episode


def bins(R, kind):
    fs = np.digitize(R["f_stand"], FS_EDGES[1:-1])
    sp = np.digitize(np.nan_to_num(R["cmd_spd_walk"]), SPD_EDGES)
    tz = (R["cmd_wz"] >= WZ_EDGE).astype(int)
    f10 = np.minimum((R["f_stand"] * 10).astype(int), 9)                 # 0.1-wide standing-fraction bins
    return {"fs5": fs, "fs5_spd3": fs * 3 + sp, "fs5_spd3_wz2": (fs * 3 + sp) * 2 + tz, "fs10_spd3": f10 * 3 + sp}[kind]


def bin_ref(R, ref_mask, kind, min_n=30):
    """reference q per bin = mean q of the reference (nominal, timed-out) episodes in it; a bin with < min_n of them falls back to
    its standing-fraction bin (fs5) -> (ref per episode of R, bin stats)"""
    b, b0 = bins(R, kind), bins(R, "fs5")
    ref = np.full(len(b), np.nan)
    fall = 0
    used = {}
    for k in np.unique(b):
        m = ref_mask & (b == k)
        if m.sum() >= min_n:
            ref[b == k] = R["q"][m].mean()
            used[int(k)] = int(m.sum())
        else:
            fall += 1
    for k in np.unique(b0[np.isnan(ref)]):
        m = ref_mask & (b0 == k)
        ref[np.isnan(ref) & (b0 == k)] = R["q"][m].mean() if m.any() else R["q"][ref_mask].mean()
    return ref, {"bins_used": len(used), "bins_fallback": fall, "episodes_per_bin": sorted(used.values())}


def crossfit(R, nom, ref_fn):
    """reference for every episode: nominal episodes get it from the OTHER half of the nominal envs (env parity), boundary episodes
    from all nominal episodes -- no episode is its own reference"""
    to = R["timed_out"] > 0.5
    half = (R["env"].astype(int) % 2) == 0
    out = ref_fn(nom & to)
    for h in (half, ~half):
        r = ref_fn(nom & to & ~h)
        out[nom & h] = r[nom & h]
    return out


def analyse(path):
    raw = np.genfromtxt(path, delimiter=",", names=True)
    meta_p = os.path.join(os.path.dirname(path), "meta.json")
    meta = json.load(open(meta_p)) if os.path.isfile(meta_p) else {}
    R = raw[raw["valid"] > 0.5]
    to = R["timed_out"] > 0.5
    nom = R["group"] < -0.5
    tags = {"nominal": nom, "stick_lo": (R["group"] == 0) & (R["side"] == 0), "stick_hi": (R["group"] == 0) & (R["side"] == 1)}
    q = R["q"]
    out = {"rows_total": int(len(raw)), "rows_valid": int(len(R)), "skipped_initial_partial": int((raw["valid"] < 0.5).sum()),
           "episodes": {k: int(m.sum()) for k, m in tags.items()},
           "q_check_max_abs_diff": float(np.nanmax(np.abs(R["q"] - R["q_check"]))),
           "time_out_rate": {k: rate(to[m]) for k, m in tags.items()}}
    # 1. nominal episodes
    qn = float(q[nom & to].mean())
    thr = RHO * qn
    passA = to & (q >= thr)
    out["item1"] = {"q_quantiles_nominal": {p: float(np.percentile(q[nom], p)) for p in (5, 25, 50, 75, 95)},
                    "q_quantiles_nominal_timed_out": {p: float(np.percentile(q[nom & to], p)) for p in (5, 25, 50, 75, 95)},
                    "q_nom_offline": qn, "threshold": thr, "q_nom_live_end": meta.get("live_end", {}).get("nominal_q"),
                    "nominal_pass_live_end": meta.get("live_end", {}).get("nominal_pass"),
                    "pass_A_offline": rate(passA[nom]),
                    "pass_A_live_reference": rate(R["pass_live"][nom & (R["pass_live"] >= 0)] > 0.5),
                    "fail_by_fall": int((nom & ~to).sum()), "fail_by_q": int((nom & to & (q < thr)).sum())}
    # 2. how much of q the command draw explains (nominal, timed-out)
    m2 = nom & to
    y = q[m2]
    S = {k: R[k][m2] for k in R.dtype.names}
    fsb, spb = bins(S, "fs5"), np.digitize(np.nan_to_num(S["cmd_spd_walk"]), SPD_EDGES)
    table = [{"f_stand": f"{FS_EDGES[i]:.2f}-{min(FS_EDGES[i + 1], 1):.2f}", "spd_walk_class": ("<0.2", "0.2-0.4", ">=0.4")[j],
              "n": int(((fsb == i) & (spb == j)).sum()),
              "mean_q": float(y[(fsb == i) & (spb == j)].mean()) if ((fsb == i) & (spb == j)).any() else None,
              "pass_A": float(((y >= thr))[(fsb == i) & (spb == j)].mean()) if ((fsb == i) & (spb == j)).any() else None}
             for i in range(len(FS_EDGES) - 1) for j in range(3)]
    X1, Xl, Xq = design(S, False)[:, :2], design(S, False), design(S, True)
    ach = np.stack([np.ones_like(y), np.nan_to_num(S["err_move"]), np.nan_to_num(S["yerr_move"]), S["f_stand"]], 1)
    res = y - Xq @ fit(Xq, y)
    corr = {k: float(np.corrcoef(res, np.nan_to_num(S[k]))[0, 1]) for k in ("push_max", "n_push", "n_spush", "fric_ratio", "bank",
                                                                             "err_move", "yerr_move", "drift_stand")}
    cell = fsb * 3 + spb
    cell_mean = np.array([y[cell == c].mean() for c in cell])            # the table as a model: q = its cell's mean
    out["item2"] = {"n": int(m2.sum()), "var_q": float(y.var()), "table": table, "r2_table_cells": r2(y, cell_mean),
                    "r2_f_stand_only": r2(y, X1 @ fit(X1, y)), "r2_commands_linear": r2(y, Xl @ fit(Xl, y)),
                    "r2_commands_quadratic": r2(y, Xq @ fit(Xq, y)), "cv5_r2_commands_quadratic": cv_r2(Xq, y),
                    "r2_achieved_error_plus_f_stand": r2(y, ach @ fit(ach, y)),
                    "residual_corr_after_commands": corr,
                    "q_split_mean": {"q_stand": float(np.nanmean(S["q_stand"])), "q_move": float(np.nanmean(S["q_move"]))}}
    # 3. candidate rules
    beta_all = fit(design(R, True)[nom & to], q[nom & to])
    rules = {"A_rho0.85": passA, "A'_rho0.70": to & (q >= 0.70 * qn), "A'_rho0.50": to & (q >= 0.50 * qn)}
    binfo = {}
    for kind in ("fs5", "fs5_spd3", "fs5_spd3_wz2", "fs10_spd3"):
        ref = crossfit(R, nom, lambda m, kind=kind: bin_ref(R, m, kind)[0])
        binfo[kind] = bin_ref(R, nom & to, kind)[1]
        rules[f"B_{kind}"] = to & (q >= RHO * ref)
    Xall = design(R, True)
    qhat = crossfit(R, nom, lambda m: Xall @ fit(Xall[m], q[m]))
    rules["B2_regression"] = to & (q >= RHO * qhat)
    for r_ in (0.75, 0.70):                                              # extra: the command-conditioned reference at a lower rho
        rules[f"B2_rho{r_:.2f}"] = to & (q >= r_ * qhat)
    rules["C_timeout_only"] = to.copy()
    for X in (0.10, 0.15, 0.20):
        rules[f"D_err<{X:.2f}"] = to & (R["err"] < X)
    # E. the QUANTILE rule (adr_rule="quantile", mdp/adr_state.py): q ~ a f_s + b (1 - f_s) over the nominal time-outs, pass = time-out AND
    #    the residual >= the 5th percentile of the reference's residuals; crossfit as above (no nominal episode is its own reference)
    Xf = np.stack([R["f_stand"], 1.0 - R["f_stand"]], 1)

    def qmargin(m):
        res = q - Xf @ fit(Xf[m], q[m])
        return res - np.percentile(res[m], 5)                                # >= 0 passes
    rules["E_quantile"] = to & (crossfit(R, nom, qmargin) >= 0)
    ab = fit(Xf[nom & to], q[nom & to])
    out["item3"] = {"bins": binfo, "bins_edges": {"f_stand": FS_EDGES, "spd_walk": SPD_EDGES, "wz": WZ_EDGE},
                    "regression_beta_all_nominal": beta_all.tolist(), "rules": {},
                    "quantile_reference_all_nominal": {"a": float(ab[0]), "b": float(ab[1]),
                                                       "r05": float(np.percentile((q - Xf @ ab)[nom & to], 5))}}
    for name, P in rules.items():
        row = {k: rate(P[m]) for k, m in tags.items()}
        for k in ("stick_lo", "stick_hi"):
            row[k].update(gate_odds(row[k]["p"]))
        out["item3"]["rules"][name] = row
    # 4. what each rule lets through (passing episodes a person would not call a success; thresholds fixed before reading the rows)
    moving = (1 - R["f_stand"]) >= 0.2
    flags = {"ignored_walk (f_walk>=0.2, along-command speed < 50 % of command)": (R["f_walk"] >= 0.2) & (np.nan_to_num(R["prog_ratio"], nan=1) < 0.5),
             "walk_error (moving>=20 %, mean |e_xy| while moving > 0.30 m/s)": moving & (np.nan_to_num(R["err_move"]) > 0.30),
             "stop_drift (f_stand>=0.2, mean |v| while standing > 0.15 m/s, push recoveries included)": (R["f_stand"] >= 0.2) & (np.nan_to_num(R["drift_stand"]) > 0.15),
             "yaw_ignored (moving>=20 %, mean |e_wz| while moving > 0.30 rad/s)": moving & (np.nan_to_num(R["yerr_move"]) > 0.30),
             "worst_5pct_q_move (q_move below the nominal 5th percentile)": np.nan_to_num(R["q_move"], nan=1) < np.nanpercentile(R["q_move"][nom & to], 5)}
    out["item4"] = {"base_rate_timed_out": {f: {k: int((F & to & m).sum()) for k, m in tags.items()} for f, F in flags.items()},
                    "passed_and_flagged": {name: {f: {k: int((P & F & m).sum()) for k, m in tags.items()} for f, F in flags.items()}
                                           for name, P in rules.items()},
                    "failed_but_clean": {name: {k: int((~P & to & m & ~np.any(np.stack(list(flags.values())), 0)).sum())
                                                for k, m in tags.items()} for name, P in rules.items()}}
    stem = os.path.splitext(path)[0]
    with open(stem + "_analysis.json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    txt = report(out, meta)
    with open(stem + "_analysis.txt", "w") as fh:
        fh.write(txt)
    print(txt, flush=True)
    return out


def report(o, meta):
    f = lambda r: f"{r['p']:.3f} +- {r['se']:.3f} (n {r['n']})"
    L = [f"rows {o['rows_valid']} valid ({o['skipped_initial_partial']} initial partial skipped); episodes {o['episodes']}; "
         f"max |q - q from the per-step kernel| {o['q_check_max_abs_diff']:.2e}",
         "time-out rate: " + ", ".join(f"{k} {f(v)}" for k, v in o["time_out_rate"].items())]
    i1 = o["item1"]
    L += ["", "1. nominal: q quantiles (all) " + ", ".join(f"p{k} {v:.3f}" for k, v in i1["q_quantiles_nominal"].items()),
          f"   q_nom offline {i1['q_nom_offline']:.4f} (live EMA at the end {i1['q_nom_live_end']}), threshold 0.85 q_nom {i1['threshold']:.4f}",
          f"   pass A offline {f(i1['pass_A_offline'])}; with the live reference {f(i1['pass_A_live_reference'])}; live nominal_pass at the end "
          f"{i1['nominal_pass_live_end']}", f"   failures: {i1['fail_by_fall']} by a fall, {i1['fail_by_q']} by q below the threshold"]
    i2 = o["item2"]
    L += ["", f"2. q vs the command draw (nominal, timed-out, n {i2['n']}): mean q by standing fraction x walk-speed class"]
    L += [f"   f_stand {t['f_stand']}  spd {t['spd_walk_class']:>7}  n {t['n']:5d}  mean q "
          + (f"{t['mean_q']:.3f}  pass A {t['pass_A']:.3f}" if t["mean_q"] is not None else "-") for t in i2["table"]]
    L += [f"   R^2: table cells {i2['r2_table_cells']:.3f}; f_stand only {i2['r2_f_stand_only']:.3f}; commands linear {i2['r2_commands_linear']:.3f}; quadratic "
          f"{i2['r2_commands_quadratic']:.3f} (5-fold CV {i2['cv5_r2_commands_quadratic']:.3f}); achieved error + f_stand "
          f"{i2['r2_achieved_error_plus_f_stand']:.3f}", f"   q split: standing steps {i2['q_split_mean']['q_stand']:.3f}, moving steps "
          f"{i2['q_split_mean']['q_move']:.3f}", "   residual (after commands) correlation: "
          + ", ".join(f"{k} {v:+.2f}" for k, v in i2["residual_corr_after_commands"].items())]
    L += ["", "3. pass rate per rule: nominal | stick_lo | stick_hi   [P(widen) / P(shrink) of a 256-buffer at the boundary rate]"]
    for name, r in o["item3"]["rules"].items():
        L.append(f"   {name:16s} {f(r['nominal'])} | {f(r['stick_lo'])} | {f(r['stick_hi'])}   "
                 f"[lo {r['stick_lo']['p_widen']:.2f}/{r['stick_lo']['p_shrink']:.2f}, hi {r['stick_hi']['p_widen']:.2f}/{r['stick_hi']['p_shrink']:.2f}]")
    L += ["   bins: " + "; ".join(f"{k}: {v['bins_used']} bins used, {v['bins_fallback']} fell back, per bin "
                                  f"{min(v['episodes_per_bin'])}..{max(v['episodes_per_bin'])}" for k, v in o["item3"]["bins"].items())]
    qr = o["item3"]["quantile_reference_all_nominal"]
    L += [f"   E_quantile reference (all nominal time-outs): q ~ {qr['a']:.4f} f_s + {qr['b']:.4f} (1 - f_s), r05 {qr['r05']:+.4f}"]
    L += ["", "4. passed AND flagged (nominal / stick_lo / stick_hi); base rate among timed-out episodes first"]
    for fl, c in o["item4"]["base_rate_timed_out"].items():
        L.append(f"   {fl}: base {c['nominal']}/{c['stick_lo']}/{c['stick_hi']}; "
                 + ", ".join(f"{n} {v[fl]['nominal']}/{v[fl]['stick_lo']}/{v[fl]['stick_hi']}" for n, v in o["item4"]["passed_and_flagged"].items()))
    L.append("   timed out, no flag, yet FAILED by the rule: " + ", ".join(f"{n} {v['nominal']}/{v['stick_lo']}/{v['stick_hi']}"
                                                                         for n, v in o["item4"]["failed_but_clean"].items()))
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    if args.analyse:
        analyse(args.analyse)
        sys.exit(0)
    measure()
    sys.stdout.flush()
    os._exit(0)                     # Isaac's shutdown can hang (train.py's exit watchdog); everything is on disk
