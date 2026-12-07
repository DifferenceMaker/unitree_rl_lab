"""gantry replay (2026-12-07): the robot's gantry recordings (MovementModule/Utils/joint_excite.py) replayed in the TRAINING simulator,
written back in joint_excite's own npz format so that `joint_excite.py --analyse <file>` reads the simulated run unchanged.

Per recording and friction law, one env: the s8 parent's robot (hang_scene: same URDF, actuator groups, gains, armature, dt, solver),
the pelvis fixed in the air, feet free; every joint starts at and holds the recording's measured pose (the mean of the last 0.25 s of
states before the first command), 2 s of settling, then the recorded 50 Hz targets of the tested joint with zero-order hold on the
recording's own clock. q, dq and the MOTOR torque (the actuator's applied effort; the robot's tau_est is the motor's estimate too) of
the 27 SDK joints are logged at every physics step (200 Hz).

Laws (friction on all 13 leg + torso joints at the measured value of that joint and side, stick_ranges.MEASURED; the arms 0):
    none     the parent: joint friction 0
    s8       s8's actuator law tau_f = clip(Fs tanh(qd / 0.1), +-a |qd| / dt) (mdp/s8.py S8PlantActuator), torso included here
    physx    the stick gene: PhysX joint friction, static = dynamic = Fs (mdp/stick.py, written by its own event function)
    bristle  route (b), not chosen: the elasto-plastic actuator law of scripts/stick/route_b.py
Optional --delay_steps d: s8's fractional command delay on every env (the robot's 6.6-9.2 ms command-to-torque = 1.3-1.8 steps).

    ROBOT_ASSETS_DIR=<aspired-isaac-lab>/assets PYTHONPATH=<wt>/source/unitree_rl_lab \
        python scripts/stick/gantry_replay.py --out <dir> [--laws none s8 physx bristle] [--rec <npz> ...]
-> <dir>/<law>/joint_excite_<joint>_<stamp>.npz (+ replay.json: what ran), then scripts/stick/compare_gantry.py <dir>.
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

from isaaclab.app import AppLauncher

REC_DIR = os.path.expanduser("~/robot_recordings/gantry_2026-12-07")
RECS = ("L_ankle_pitch_2026-12-07_112630", "R_ankle_pitch_2026-12-07_113804", "L_ankle_roll_2026-12-07_113922",
        "R_ankle_roll_2026-12-07_114040", "L_knee_2026-12-07_114159", "R_knee_2026-12-07_114319", "L_hip_yaw_2026-12-07_121402",
        "R_hip_yaw_2026-12-07_121522", "L_hip_pitch_2026-12-07_122049", "R_hip_pitch_2026-12-07_122211", "L_hip_roll_2026-12-07_123202",
        "R_hip_roll_2026-12-07_123321", "torso_2026-12-07_122330")
LAWS = ("none", "s8", "physx", "bristle")

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--laws", nargs="+", default=list(LAWS), choices=LAWS)
ap.add_argument("--rec", nargs="+", default=[os.path.join(REC_DIR, f"joint_excite_{r}.npz") for r in RECS])
ap.add_argument("--fs_scale", type=float, default=1.0, help="every law's Fs = this x the measured value")
ap.add_argument("--static_ratio", type=float, default=1.0, help="physx: static = this x dynamic")
ap.add_argument("--delay_steps", type=float, default=0.0, help="s8's command delay on every env, physics steps (0 = the parent)")
ap.add_argument("--settle_s", type=float, default=2.0)
ap.add_argument("--usd_dir", default=None)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import hang_scene as H  # noqa: E402
import route_b  # noqa: E402
import unitree_rl_lab  # noqa: E402
from unitree_rl_lab.tasks.locomotion.mdp import stick as ST  # noqa: E402
from unitree_rl_lab.tasks.locomotion.robots.h1_2 import stick_ranges as RS  # noqa: E402

LEG_TORSO_GROUPS = ("hip_yaw", "hip_pitch_roll", "knee", "ankle_pitch", "ankle_roll", "torso")


def load_rec(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    c, s = np.asarray(z["cmd"], float), np.asarray(z["state"], float)
    t0 = c[0, 0]
    pre = (s[:, 0] > t0 - 0.25) & (s[:, 0] <= t0)
    q0 = s[pre, 2:29].mean(axis=0) if pre.sum() >= 5 else s[0, 2:29]
    return {"path": path, "meta": meta, "cmd": c, "q0": q0, "j": int(meta["joint"])}


def plant_cfg(rc):
    """every actuator group -> route_b.BristlePDActuatorCfg (= S8PlantActuatorCfg + the bristle law, both per-env tensors at 0 = the
    parent's IdealPD exactly); s8's Coulomb path on for the 13 leg + torso joints (Fs 0 until written)"""
    import dataclasses
    from isaaclab.actuators import IdealPDActuator
    for name, a in list(rc.actuators.items()):
        assert a.class_type is IdealPDActuator, f"{name}: {a.class_type}"
        kw = {f.name: getattr(a, f.name) for f in dataclasses.fields(a) if f.name != "class_type"}
        rc.actuators[name] = route_b.BristlePDActuatorCfg(**kw, physics_dt=0.005, max_delay_steps=float(args.delay_steps),
                                                          coulomb=name in LEG_TORSO_GROUPS, coulomb_va=0.1)
    return rc


def main():
    recs = [load_rec(p) for p in args.rec]
    laws = list(args.laws)
    N = len(recs) * len(laws)
    assert N <= 64, f"{N} envs > 64"
    rc, sc, _ = H.parent_robot_cfg(args.usd_dir)
    rc = plant_cfg(rc)
    sim, scene, robot = H.build(rc, sc, N)
    dt = sim.get_physics_dt()
    assert abs(dt - 0.005) < 1e-12
    dev = robot.device
    sdk = H.sdk_to_isaac(robot)
    sdk_t = torch.tensor(sdk, device=dev)
    print(f"[replay] unitree_rl_lab from {list(unitree_rl_lab.__path__)}; {N} envs = {len(recs)} recordings x laws {laws}; dt {dt}; "
          f"{robot.num_joints} joints; actuators " + ", ".join(f"{k}:{type(a).__name__}" for k, a in robot.actuators.items()), flush=True)
    fp0 = ST.stick_live_fs(robot)
    print(f"[replay] PhysX joint friction before any write: max |static, dynamic, viscous| {fp0.abs().amax(dim=(0, 1)).tolist()}", flush=True)

    env_rec = [r for _ in laws for r in recs]
    env_law = [l for l in laws for _ in recs]
    # ── friction per env ──
    table = {j: (args.fs_scale * f, args.fs_scale * f) for j, f in RS.MEASURED.items()}         # FIXED mode at the measured values
    fixed = RS.ranges("fixed", values={j: v[0] for j, v in table.items()})
    jids, lo, hi = ST._table_ids(robot, fixed)
    fs_row = lo.clone()                                                                         # (13,) Nm, the fixed values
    for law in ("s8", "bristle"):
        e_ids = [e for e, l in enumerate(env_law) if l == law]
        for act in robot.actuators.values():
            cols = act.joint_indices if not isinstance(act.joint_indices, slice) else torch.arange(act.num_joints, device=dev)
            cols = [int(c) for c in cols]
            for ci, c in enumerate(cols):
                if c in jids:
                    for e in e_ids:
                        if law == "s8":
                            assert act.cfg.coulomb, f"s8 law on a group without coulomb: {act.cfg.joint_names_expr}"
                            act.coulomb_fs[e, ci] = float(fs_row[jids.index(c)])
                        else:
                            act.stick_fs[e, ci] = float(fs_row[jids.index(c)])
    e_px = [e for e, l in enumerate(env_law) if l == "physx"]
    if e_px:
        stub = SimpleNamespace(scene={"robot": robot}, num_envs=N)
        t0 = time.perf_counter()
        ST.stick_friction(stub, torch.tensor(e_px), fixed, static_ratio=args.static_ratio)          # the training event, fixed mode
        print(f"[replay] stick_friction event wrote {len(e_px)} envs in {(time.perf_counter() - t0) * 1e3:.1f} ms", flush=True)
    if args.delay_steps > 0:
        for act in robot.actuators.values():
            act.delay_steps[:] = float(args.delay_steps)
    live = ST.stick_live_fs(robot, jids)
    for e in range(N):
        want = fs_row if env_law[e] == "physx" else torch.zeros_like(fs_row)
        assert torch.allclose(live[e, :, 1], want, atol=1e-6) and torch.allclose(live[e, :, 0], want * args.static_ratio, atol=1e-6), \
            f"env {e} ({env_law[e]}): PhysX friction {live[e, :, :2].tolist()} != {want.tolist()}"
    print(f"[replay] PhysX friction read back = the fixed table on the physx envs, 0 elsewhere: OK", flush=True)

    # ── per env: start pose, target track of the tested joint ──
    Q0 = robot.data.default_joint_pos.clone()
    jt = torch.zeros(N, dtype=torch.long, device=dev)
    for e, r in enumerate(env_rec):
        Q0[e, sdk_t] = torch.tensor(r["q0"], device=dev, dtype=torch.float32)
        jt[e] = sdk[r["j"]]
    T_pre = float(args.settle_s)
    dur = max(r["cmd"][-1, 0] - r["cmd"][0, 0] for r in recs) + 0.6
    n_steps = int(round((T_pre + dur) / dt))
    t_grid = -T_pre + dt * np.arange(n_steps)                        # the time at which step k's command is applied
    U = np.zeros((n_steps, N), np.float32)
    for e, r in enumerate(env_rec):
        tc = r["cmd"][:, 0] - r["cmd"][0, 0]
        i = np.clip(np.searchsorted(tc, t_grid + 1e-9, side="right") - 1, 0, len(tc) - 1)
        U[:, e] = np.where(t_grid < 0.0, r["q0"][r["j"]], r["cmd"][i, 1])
    U_t = torch.tensor(U, device=dev)
    robot.write_joint_state_to_sim(Q0, torch.zeros_like(Q0))
    robot.reset()
    rows = torch.arange(N, device=dev)
    log = torch.zeros(n_steps, N, 81, device=dev)
    tw = time.perf_counter()
    for k in range(n_steps):
        tgt = Q0.clone()
        tgt[rows, jt] = U_t[k]
        robot.set_joint_position_target(tgt)
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(dt)
        log[k, :, :27] = robot.data.joint_pos[:, sdk_t]
        log[k, :, 27:54] = robot.data.joint_vel[:, sdk_t]
        log[k, :, 54:81] = robot.data.applied_torque[:, sdk_t]
        if not torch.isfinite(log[k]).all():
            raise SystemExit(f"[replay] non-finite state at step {k}")
    print(f"[replay] {n_steps} physics steps in {time.perf_counter() - tw:.1f} s", flush=True)
    L = log.cpu().numpy().astype(np.float64)
    t_state = t_grid + dt                                           # the state after step k
    out = []
    for e, r in enumerate(env_rec):
        tc0 = r["cmd"][0, 0]
        t_end = r["cmd"][-1, 0] - tc0 + 0.5
        m = (t_state >= -0.5) & (t_state <= t_end)
        t_rx = tc0 + t_state[m]
        st = np.c_[t_rx, (t_rx % 100.0) * 1000.0, L[m, e, :], np.zeros((int(m.sum()), 3))]   # gyro 0: the pelvis is fixed
        meta = dict(r["meta"])
        meta["sim"] = {"law": env_law[e], "fs_nm": float(RS.MEASURED[H.SDK27[r["j"]]] * args.fs_scale),
                       "static_ratio": args.static_ratio, "delay_steps": args.delay_steps, "settle_s": T_pre,
                       "q0": [float(x) for x in r["q0"]], "robot_file": os.path.basename(r["path"]), "dt": dt,
                       "base": "pelvis fixed", "made": time.strftime("%Y-%m-%d %H:%M:%S")}
        d = os.path.join(args.out, env_law[e])
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, os.path.basename(r["path"]))
        np.savez_compressed(p, meta=json.dumps(meta), cmd=r["cmd"], state=st)
        out.append(p)
    with open(os.path.join(args.out, "replay.json"), "w") as f:
        json.dump({"laws": laws, "recs": [os.path.basename(r["path"]) for r in recs], "fs_scale": args.fs_scale,
                   "static_ratio": args.static_ratio, "delay_steps": args.delay_steps, "files": out,
                   "measured_nm": RS.MEASURED}, f, indent=1)
    print(f"[replay] wrote {len(out)} files under {args.out}", flush=True)


main()
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)                                                          # app.close() hangs after a physics run here (2026-12-07)
