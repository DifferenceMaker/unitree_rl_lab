"""route (a) probe (2026-12-07): does PhysX's native articulation joint friction (Isaac Sim 5.x: static / dynamic effort in Nm +
viscous) act on joints driven by Isaac Lab's EXPLICIT actuators (IdealPD -> set_dof_actuation_forces), hold a position error up to
Fs / kp at rest, stay quiet (no chatter) at dt 0.005, and take per-env per-joint values written at run time?

The hanging parent robot (hang_scene), one env per case. The left ankle pitch (kp 40) and the left knee (kp 300) get a step pattern
(hold | +s | 0 | -s | 0 | +2s | 0 | -2s | 0, 1.5 s each); every other joint holds. Printed per env and joint: the position error u - q at
the end of each hold (mrad), the stick bands of the two return pairs, the largest |qd| and the velocity sign flips (|qd| > 1e-3)
during the last 1 s of every hold (chatter), and the PhysX friction read back after the writes. The sliding level (triangle) is
measured on the robot's own recordings by gantry_replay.py.

Result 2026-12-07 (ankle, Fs 1.2, the foot's gravity +0.2 Nm): 0.02 rad (0.8 Nm) does not move the joint; 0.04 rad (1.6 Nm) rests
with kp e + tau_g = 1.2 Nm; 0 flips, |qd| = 0 at rest; the frictionless twin rings at 0.005 rad/s with 15 flips.

    ROBOT_ASSETS_DIR=<aspired-isaac-lab>/assets PYTHONPATH=<wt>/source/unitree_rl_lab python scripts/stick/physx_friction_probe.py \
        [--out probe.npz] [--usd_dir <cache>]
    python scripts/stick/physx_friction_probe.py --analyse probe.npz        (no Isaac: the printout of a saved run)
"""
import argparse
import os
import sys
import time

import numpy as np

# (label, {joint: (static, dynamic, viscous)})
CASES = [
    ("none", {}),
    ("s1.2 d1.2", {"left_ankle_pitch_joint": (1.2, 1.2, 0.0), "left_knee_joint": (2.0, 2.0, 0.0)}),
    ("s1.2 d0.9", {"left_ankle_pitch_joint": (1.2, 0.9, 0.0), "left_knee_joint": (2.0, 1.5, 0.0)}),
    ("s0.6 d0.6", {"left_ankle_pitch_joint": (0.6, 0.6, 0.0), "left_knee_joint": (4.0, 4.0, 0.0)}),
    ("s2.4 d2.4", {"left_ankle_pitch_joint": (2.4, 2.4, 0.0), "left_knee_joint": (1.0, 1.0, 0.0)}),
    ("visc 0.5", {"left_ankle_pitch_joint": (0.0, 0.0, 0.5), "left_knee_joint": (0.0, 0.0, 0.5)}),
]
PROBED = (("left_ankle_pitch_joint", "L ankle pitch", 40.0, 0.02), ("left_knee_joint", "L knee", 300.0, 0.005))
SEQ = (0.0, 1.0, 0.0, -1.0, 0.0, 2.0, 0.0, -2.0, 0.0)               # x step, 1.5 s each after a 1 s hold
HOLD0, HOLD = 1.0, 1.5


def pattern(step, t):
    if t < HOLD0:
        return 0.0
    k = min(int((t - HOLD0) / HOLD) + 1, len(SEQ) - 1)
    return SEQ[k] * step


def analyse(path):
    z = np.load(path)
    t, q, dq, u = z["t"], z["q"], z["dq"], z["u"]
    labels = [str(x) for x in z["labels"]]
    ends = [HOLD0 - 0.05] + [HOLD0 + HOLD * i - 0.05 for i in range(1, len(SEQ))]
    for jn, (jname, name, kp, step) in enumerate(PROBED):
        print(f"\n== {name} (kp {kp:.0f}, steps {step * 1e3:.0f} / {2 * step * 1e3:.0f} mrad): u - q (mrad) at the end of each hold "
              f"[0, +s, 0, -s, 0, +2s, 0, -2s, 0]; stick bands; rest |qd| max, sign flips", flush=True)
        for e, lab in enumerate(labels):
            u0 = u[0, e, jn]
            err = [float(np.interp(te, t, (u - q)[:, e, jn])) * 1e3 for te in ends]
            rest = [float(np.interp(te, t, q[:, e, jn] - u0)) * 1e3 for te in ends]
            flips, vmax = 0, 0.0
            for te in ends[1:]:
                m = (t > te - 1.0) & (t < te)
                v = dq[m, e, jn]
                vmax = max(vmax, float(np.abs(v).max()))
                s = np.sign(v[np.abs(v) > 1e-3])
                flips += int((np.diff(s) != 0).sum())
            fs = dict(CASES)[lab].get(jname, (0.0, 0.0, 0.0))[0] if lab in dict(CASES) else float("nan")
            print(f"  {lab:10s} " + " ".join(f"{x:+6.1f}" for x in err) + f" | bands {(rest[2] - rest[4]) / 2:+5.1f} / "
                  f"{(rest[6] - rest[8]) / 2:+5.1f} (Fs / kp {1e3 * fs / kp:4.1f}) | rest |qd| max {vmax:.4f} rad/s, {flips} flips", flush=True)


def run(args):
    from isaaclab.app import AppLauncher
    args.headless = True
    AppLauncher(args)
    import torch

    import hang_scene as H

    N = len(CASES)
    rc, sc, _ = H.parent_robot_cfg(args.usd_dir)
    sim, scene, robot = H.build(rc, sc, N)
    dt = sim.get_physics_dt()
    print(f"[probe] physics dt {dt}, {robot.num_joints} joints, actuators "
          + ", ".join(f"{k}:{type(a).__name__}" for k, a in robot.actuators.items()), flush=True)
    fp = robot.root_physx_view.get_dof_friction_properties()
    print(f"[probe] PhysX friction at start (static / dynamic / viscous): max {fp.abs().amax(dim=(0, 1)).tolist()} (the trained plant)", flush=True)
    jids = [robot.find_joints(f"^{j}$")[0][0] for j, *_ in PROBED]
    stat = torch.zeros(N, robot.num_joints)
    dyn, vis = torch.zeros_like(stat), torch.zeros_like(stat)
    for e, (_, d) in enumerate(CASES):
        for n, (s, dd, v) in d.items():
            j = robot.find_joints(f"^{n}$")[0][0]
            stat[e, j], dyn[e, j], vis[e, j] = s, dd, v
    t0 = time.perf_counter()
    robot.write_joint_friction_coefficient_to_sim(stat.to(robot.device), dyn.to(robot.device), vis.to(robot.device))
    t_all = (time.perf_counter() - t0) * 1e3
    back = robot.root_physx_view.get_dof_friction_properties()
    exact = bool(torch.allclose(back[:, :, 0], stat) and torch.allclose(back[:, :, 1], dyn) and torch.allclose(back[:, :, 2], vis))
    ja = jids[0]
    t0 = time.perf_counter()
    robot.write_joint_friction_coefficient_to_sim(torch.full((1, 1), 9.0, device=robot.device), torch.full((1, 1), 9.0, device=robot.device),
                                                  None, joint_ids=[ja], env_ids=torch.tensor([0], device=robot.device))
    t_one = (time.perf_counter() - t0) * 1e3
    b2 = robot.root_physx_view.get_dof_friction_properties()
    only0 = float(b2[0, ja, 0]) == 9.0 and all(float(b2[e, ja, 0]) == float(stat[e, ja]) for e in range(1, N))
    robot.write_joint_friction_coefficient_to_sim(stat[:1, ja:ja + 1].to(robot.device), dyn[:1, ja:ja + 1].to(robot.device), None,
                                                  joint_ids=[ja], env_ids=torch.tensor([0], device=robot.device))
    print(f"[probe] write of all {N} envs {t_all:.1f} ms, read back exactly: {exact}; a one-env one-joint write {t_one:.1f} ms, only that "
          f"env changed: {only0}", flush=True)
    q0 = robot.data.default_joint_pos.clone()
    robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
    robot.reset()
    n_steps = int((HOLD0 + HOLD * (len(SEQ) - 1) + 0.5) / dt)
    T, Q, V, U = [], [], [], []
    for k in range(n_steps):
        t = k * dt
        tgt = q0.clone()
        for j, (_, _, _, step) in zip(jids, PROBED):
            tgt[:, j] += pattern(step, t)
        robot.set_joint_position_target(tgt)
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(dt)
        T.append(t + dt)
        Q.append(robot.data.joint_pos[:, jids].cpu().numpy())
        V.append(robot.data.joint_vel[:, jids].cpu().numpy())
        U.append(tgt[:, jids].cpu().numpy())
    out = args.out or os.path.join(os.getcwd(), "physx_friction_probe.npz")
    np.savez_compressed(out, t=np.array(T), q=np.stack(Q), dq=np.stack(V), u=np.stack(U), labels=np.array([c[0] for c in CASES]))
    print(f"[probe] -> {out}", flush=True)
    analyse(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--usd_dir", default=None, help="the URDF converter's USD cache (default /tmp/IsaacLab)")
    ap.add_argument("--analyse", default=None, metavar="NPZ", help="print a saved run (no Isaac)")
    if ap.parse_known_args()[0].analyse:
        analyse(ap.parse_known_args()[0].analyse)
        sys.exit(0)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(ap)
    run(ap.parse_args())
    sys.stdout.flush()
    os._exit(0)                                                      # app.close() hangs after a physics run here (2026-12-07)
