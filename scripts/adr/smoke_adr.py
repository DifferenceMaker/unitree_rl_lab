"""smoke of the ADR gene in the REAL task (2026-12-07): Unitree-H1_2-LM7U + study_s8_adr, <= 64 envs, a few hundred steps, episodes
forced short (--episode_s) so the boundary buffers fill, the parent policy (s7_t27_a @188948, inference only) driving -- or zero actions
with --checkpoint "". No runner training, no logger, no wandb. Checks:
  - after every step with resets: the envs just drawn, read back from the SIMULATOR (PhysX joint friction static / dynamic, CoM, mass,
    armature) and the actuators (stiffness, damping, delay) and the IMU mount buffer: a boundary env's group EXACTLY on the bound of the
    current width (within float32), every other group / env inside [lo, hi];
  - the gate takes decisions: at least one WIDEN and one SHRINK (the default edit sets n_buffer 4, t_hi 1.0, t_lo 0.99: a buffer of four
    all-pass episodes widens, anything less shrinks), the state in extras["log"] as Curriculum/adr/<key>, finite;
  - no non-finite joint state / observation;
  - save -> reload: the state through torch.save / torch.load(weights_only=True), the widths scrambled, restore_from_infos brings them
    back and redraws every env at them (read back again);
  - the COST of the reset event (whole, and per group) for 1 .. num_envs resetting envs, CUDA-synchronised, --reps calls each.
  --cost_only skips the stepping (the cost at another num_envs, for the N-scaling of the full-tensor PhysX reads).

    ROBOT_ASSETS_DIR=<aspired-isaac-lab>/assets PYTHONPATH=<wt>/source/unitree_rl_lab python scripts/adr/smoke_adr.py --out <scratch dir>
"""
import argparse
import json
import os
import sys
import tempfile
import time

from isaaclab.app import AppLauncher

GENE = '__import__("unitree_rl_lab.tasks.locomotion.robots.h1_2.adr_env_cfg", fromlist=["x"]).study_s8_adr'
PARENT = "/home/aspired-comp-2/Projects/robot_projects/repos/aspired-isaac-lab/milestone_checkpoints/s7_t27_a_2026-12-02/model_188948.pt"
ap = argparse.ArgumentParser()
ap.add_argument("--num_envs", type=int, default=64)
ap.add_argument("--steps", type=int, default=400)
ap.add_argument("--episode_s", type=float, default=1.0)
ap.add_argument("--out", required=True, help="a scratch directory (the job json and the saved state go there)")
ap.add_argument("--checkpoint", default=PARENT, help='the policy acting in the smoke; "" = zero actions')
ap.add_argument("--edit", default=GENE + '(self, adr_n_buffer=4, adr_t_hi=1.0, adr_t_lo=0.99, adr_p_boundary=0.5, adr_nominal_window=64, '
                                     'adr_init={"stick": 0.5, "gain": 0.5, "delay": 0.5, "com": 0.5, "misc": 0.5})')
ap.add_argument("--cost_only", action="store_true")
ap.add_argument("--reps", type=int, default=20)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app

os.makedirs(args.out, exist_ok=True)
fd, job = tempfile.mkstemp(suffix=".json", prefix="adr_smoke_", dir=args.out)
with os.fdopen(fd, "w") as f:
    json.dump({"job": "adr_smoke", "edit_raw": [args.edit]}, f)
os.environ["QUEUE_JOB_JSON"] = job

import importlib.metadata as metadata  # noqa: E402

import gymnasium as gym  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import unitree_rl_lab  # noqa: E402
import unitree_rl_lab.tasks  # noqa: E402,F401
from unitree_rl_lab.tasks.locomotion.mdp import adr as ADR  # noqa: E402
from unitree_rl_lab.tasks.locomotion.mdp import stick as ST  # noqa: E402

TASK = "Unitree-H1_2-LM7U"
FAILS = []


def check(c, msg):
    print(("[smoke]  ok  " if c else "[smoke]  FAIL ") + msg, flush=True)
    if not c:
        FAILS.append(msg)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Readback:
    """per (group, side): boundary envs checked, the largest |live - bound| relative to max(1, |bound|); per group: envs checked inside"""

    def __init__(self, a):
        self.a = a
        self.err = {(g, s): 0.0 for g in a.groups for s in range(2)}
        self.n = {(g, s): 0 for g in a.groups for s in range(2)}
        self.inside_bad = {g: 0 for g in a.groups}
        self.inside_n = {g: 0 for g in a.groups}
        self.static_err = 0.0
        self.example = {}
        self.payload, self.rest_mass, self.rest_inertia = [], 0.0, 0.0

    def __call__(self, base, ids):
        a = self.a
        for gi, g in enumerate(a.groups):
            lo, hi = a.bounds(g)
            live = ADR.live_values(base, a, g, ids)
            for s in range(2):
                m = (a.env_group[ids] == gi) & (a.env_side[ids] == s)
                if bool(m.any()):
                    ref = lo if s == 0 else hi
                    e = float(((live[m] - ref).abs() / ref.abs().clamp(min=1.0)).max())
                    self.err[(g, s)] = max(self.err[(g, s)], e)
                    self.n[(g, s)] += int(m.sum())
                    if (g, s) not in self.example:
                        self.example[(g, s)] = (int(ids[m][0]), live[m][0].tolist(), ref.tolist())
            tol = 1e-5 * torch.maximum(lo.abs(), torch.ones_like(lo))
            ok = ((live >= lo - tol) & (live <= hi + tol)).all(dim=1)
            self.inside_bad[g] += int((~ok).sum())
            self.inside_n[g] += len(ids)
        if "stick" in a.groups:                                              # static = ratio x dynamic in PhysX
            jids = ADR._cols(a, base.scene["robot"], "stick")["joints"]
            fp = ST.stick_live_fs(base.scene["robot"], jids)[ids.cpu()]
            self.static_err = max(self.static_err, float((fp[:, :, 0] - a.static_ratio * fp[:, :, 1]).abs().max()))
        if "com" in a.groups:                                                # the mass rows the ADR does NOT own, after the cached writes
            r, ic = base.scene["robot"], ids.cpu()
            dm = r.root_physx_view.get_masses()[ic] - r.data.default_mass[ic].cpu()
            wr = r.find_bodies(".*_wrist_yaw_link")[0]
            tb = ADR._cols(a, r, "com")["body"]
            rest = [b for b in range(r.num_bodies) if b not in wr and b != tb]
            self.payload.append(dm[:, wr])
            self.rest_mass = max(self.rest_mass, float(dm[:, rest].abs().max()))
            di = r.root_physx_view.get_inertias()[ic] - r.data.default_inertia[ic].cpu()
            self.rest_inertia = max(self.rest_inertia, float(di[:, rest].abs().max()))


def load_policy(env):
    if not args.checkpoint:
        return None
    agent_cfg = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args.checkpoint)
    print(f"[smoke] policy: {args.checkpoint} (inference only)", flush=True)
    return runner.get_inference_policy(device=env.unwrapped.device)


def timed(fn, reps):
    sync()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    sync()
    return (time.perf_counter() - t0) / reps * 1e3


def cost(base, a):
    p = base.event_manager.get_term_cfg("adr").params
    sizes = sorted({1, 4, 16, base.num_envs} & set(range(1, base.num_envs + 1)))
    out = {}
    for n in sizes:
        ids = torch.arange(n, device=base.device)
        k, side = a.assign(n)
        vals = {g: a.draw(g, k, side) for g in a.groups}
        row = {"event": timed(lambda: ADR.adr_reset(base, ids, **p), args.reps)}
        for g in a.groups:
            row[g] = timed(lambda: ADR.write_group(base, a, g, ids, vals[g]), args.reps)
        out[n] = row
        print(f"[smoke] cost, {n} resetting envs of {base.num_envs}: whole event {row['event']:.3f} ms; per group "
              + ", ".join(f"{g} {row[g]:.3f}" for g in a.groups) + " ms", flush=True)
    raw = {}
    r = base.scene["robot"]
    raw["get_dof_friction_properties"] = timed(lambda: r.root_physx_view.get_dof_friction_properties(), args.reps)
    raw["get_coms"] = timed(lambda: r.root_physx_view.get_coms(), args.reps)
    raw["get_masses"] = timed(lambda: r.root_physx_view.get_masses(), args.reps)
    raw["get_inertias"] = timed(lambda: r.root_physx_view.get_inertias(), args.reps)
    raw["joint_armature.cpu()"] = timed(lambda: r.data.joint_armature.cpu(), args.reps)
    print("[smoke] cost of the full-tensor reads the event does NOT do (they scale with num_envs): "
          + ", ".join(f"{k} {v:.3f} ms" for k, v in raw.items()), flush=True)
    one = torch.tensor([0])
    v = r.root_physx_view
    sets = {"set_dof_friction_properties": lambda: v.set_dof_friction_properties(a.cache["friction"], indices=one),
            "set_coms": lambda: v.set_coms(a.cache["coms"], one), "set_masses": lambda: v.set_masses(a.cache["masses"], one),
            "set_inertias": lambda: v.set_inertias(a.cache["inertias"], one),
            "set_dof_armatures": lambda: v.set_dof_armatures(a.cache["armature"], indices=one)}
    setc = {k: timed(fn, args.reps) for k, fn in sets.items() if all(c in a.cache for c in ("friction", "coms", "armature"))}
    print("[smoke] cost of the PhysX setters the event DOES call, full-size cached tensor + ONE env index: "
          + ", ".join(f"{k} {v_:.4f} ms" for k, v_ in setc.items()), flush=True)
    with open(os.path.join(args.out, f"cost_{base.num_envs}.json"), "w") as f:
        json.dump({"num_envs": base.num_envs, "rows": out, "raw": raw, "setters_one_env": setc}, f, indent=1)


def main():
    print(f"[smoke] unitree_rl_lab from {list(unitree_rl_lab.__path__)}", flush=True)
    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    cfg.scene.num_envs = args.num_envs
    cfg.seed = 1
    cfg.episode_length_s = float(args.episode_s)
    genv = gym.make(TASK, cfg=cfg)
    env = RslRlVecEnvWrapper(genv)                                  # resets once (the initial draw: not scored)
    base = env.unwrapped
    a = base.adr
    check(a is ADR.find_adr(base) and not bool(a.env_valid.any()), f"env.adr exists after the initial reset; groups {a.groups}, widths {a.w}; "
                                                                     "no episode of the initial reset is scored")
    if args.cost_only:
        cost(base, a)
        return
    policy = load_policy(env)
    rb = Readback(a)
    rb(base, torch.arange(base.num_envs, device=base.device))       # the initial draw
    base.episode_length_buf = torch.randint_like(base.episode_length_buf, high=int(base.max_episode_length))   # rsl_rl's random start
    obs = env.get_observations()
    bad, resets, t0 = 0, 0, time.perf_counter()
    every = torch.arange(base.num_envs, device=base.device)
    untouched_bad, untouched_n = 0, 0
    for _ in range(args.steps):
        before = {g: ADR.live_values(base, a, g, every) for g in a.groups}
        with torch.inference_mode():
            act = policy(obs) if policy is not None else torch.zeros(base.num_envs, base.action_manager.total_action_dim, device=base.device)
        obs, rew, dones, extras = env.step(act)
        bad += int(not torch.isfinite(base.scene["robot"].data.joint_pos).all()) + int(not torch.isfinite(obs["policy"] if hasattr(obs, "keys") else obs).all())
        just = (base.episode_length_buf == 0).nonzero().flatten()
        if len(just):
            resets += len(just)
            rb(base, just)
            keep = torch.ones(base.num_envs, dtype=torch.bool, device=base.device)
            keep[just] = False
            for g in a.groups:                                       # the envs NOT reset this step: every value exactly as before
                untouched_bad += int((ADR.live_values(base, a, g, every)[keep] != before[g][keep]).any(dim=1).sum())
            untouched_n += int(keep.sum())
    dt = (time.perf_counter() - t0) / args.steps * 1e3
    print(f"[smoke] {args.steps} steps ({dt:.1f} ms per env step incl. the smoke's own full read-backs), {resets} env resets read back", flush=True)
    check(untouched_bad == 0, f"envs NOT reset in a step keep every ADR value bit for bit ({untouched_n} env-steps x {len(a.groups)} groups checked)")
    if "com" in a.groups:
        pay = torch.cat(rb.payload) if rb.payload else torch.zeros(0, 2)
        check(len(pay) > 0 and float(pay.min()) >= -1e-5 and float(pay.max()) <= 3.0 + 1e-5 and float(pay.std()) > 0.3
              and rb.rest_mass < 1e-5 and rb.rest_inertia < 1e-6,
              f"add_hand_payload intact after the ADR's cached mass writes: wrist mass - default over {len(pay)} resets "
              f"{float(pay.min()):.2f}..{float(pay.max()):.2f} kg (its U(0, 3)), sd {float(pay.std()):.2f}; every other body's mass / inertia = "
              f"default (max |diff| {rb.rest_mass:.1e} kg / {rb.rest_inertia:.1e})")
    for (g, s), n in rb.n.items():
        if n:
            env_id, live, ref = rb.example[(g, s)]
            ex = ", ".join(f"{x:.5g}" for x in live[:3])
            print(f"[smoke] read-back {g} {'lo' if s == 0 else 'hi'}: {n} boundary envs, max |live - bound| / max(1, |bound|) = {rb.err[(g, s)]:.2e}; "
                  f"e.g. env {env_id}: live {ex} vs bound {', '.join(f'{x:.5g}' for x in ref[:3])}", flush=True)
    check(all(rb.n[k] > 0 for k in rb.n), "every (group, side) had boundary envs drawn and read back: "
          + ", ".join(f"{g}/{'lo' if s == 0 else 'hi'} {rb.n[(g, s)]}" for g, s in rb.n))
    check(max(rb.err.values()) < 1e-5, f"boundary envs ON the bound in the simulator: worst {max(rb.err.values()):.2e} (relative, float32)")
    check(all(v == 0 for v in rb.inside_bad.values()), "every drawn env inside [lo, hi] of every group: "
          + ", ".join(f"{g} {rb.inside_n[g] - rb.inside_bad[g]}/{rb.inside_n[g]}" for g in a.groups))
    check(rb.static_err < 1e-6, f"PhysX static friction = {a.static_ratio} x dynamic (max error {rb.static_err:.1e} Nm)")
    check(bad == 0, f"no non-finite joint state / observation in {args.steps} steps")
    wid = [d for d in a.decisions if d[4] > d[3]]
    shr = [d for d in a.decisions if d[4] < d[3]]
    print(f"[smoke] decisions: {a.n_decisions} ({len(wid)} WIDEN, {len(shr)} SHRINK in the last {len(a.decisions)}); skipped (before q_nom) "
          f"{a.skipped}; q_nom {a.nominal_q}; nominal_pass {a.nominal_pass}; widths now {a.w}", flush=True)
    for d in a.decisions[:12]:
        print(f"[smoke]   {d[0]} {d[1]} mean {d[2]:.2f}: w {d[3]:g} -> {d[4]:g}", flush=True)
    check(len(wid) >= 1 and len(shr) >= 1, f"at least one widening ({len(wid)}) and one narrowing ({len(shr)}) happened")
    log = {k: v for k, v in base.extras.get("log", {}).items() if k.startswith("Curriculum/adr/")}
    fin = all(isinstance(v, float) and v == v and abs(v) != float("inf") for v in log.values())
    n_keys = 5 * len(a.groups) + 2                  # AdrState.log_dict: per group w + 2 sides x (fill, gate), then nominal_q / _pass
    if a.rule == "quantile":                        # + per group 2 sides x edge pass, ref_fill / a / b / r05 / line, kernel_changes, skipped
        n_keys += 2 * len(a.groups) + 7
    check(len(log) == n_keys and fin and all(abs(log[f"Curriculum/adr/{g}_w"] - a.w[g]) < 1e-9 for g in a.groups),
          f"extras['log'] carries {len(log)} of {n_keys} Curriculum/adr/* keys, finite, the widths = the state: "
          + ", ".join(f"{k.split('/')[-1]} {v:.3f}" for k, v in log.items() if k.endswith("_w") or "nominal" in k))
    # save -> reload
    path = os.path.join(args.out, "adr_state_smoke.pt")
    torch.save({"infos": {"adr": a.state_dict()}}, path)
    back = torch.load(path, weights_only=True)["infos"]["adr"]
    want = dict(a.w)
    for g in a.groups:
        a.w[g] = 0.0
    msg = ADR.restore_from_infos(base, {"adr": back})
    rb2 = Readback(a)
    rb2(base, torch.arange(base.num_envs, device=base.device))
    check(a.w == want and max(rb2.err.values()) < 1e-5 and all(v == 0 for v in rb2.inside_bad.values()),
          f"save -> torch.load(weights_only=True) -> widths scrambled to 0 -> restore_from_infos: widths back {a.w}; every env redrawn at them "
          f"and read back (worst boundary error {max(rb2.err.values()):.1e}) [{msg[:70]}...]")
    cost(base, a)


main()
os.unlink(job)
print("[smoke] " + ("PASS" if not FAILS else f"FAIL ({len(FAILS)}): " + " | ".join(FAILS)), flush=True)
sys.stdout.flush()
os._exit(0)
