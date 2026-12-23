"""goal-pose walk (gp1, design of 2026-12-22 afternoon + decisions D1-D2 of 2026-12-23) unit tests, no simulator: the REAL
mdp/gp_core.py (pure torch, loaded by path), the REAL scripts/gp_surgery.py on the REAL parent checkpoint (when beside this checkout), the
mirror rules mdp/gp.py registers (read from its source), and the time-out bootstrap of the installed rsl_rl PPO. mdp/gp.py's Isaac Lab
wrapper is exercised by the 90-iteration smokes.
  1. frames: goal_error_b / goal_to_world round trip; the heading frame; eyaw wrapped; the TORSO pose from the root and the torso joint.
  2. slots and the fine view: s = clip(K e); f = clip(e / (0.05 m, 0.05 m, 5 deg), +-1): 1 cm or 1 deg 0.2, 3 cm or 3 deg 0.6.
  3. the observed box (enter 3 cm / 2 deg, leave 5 cm / 4 deg, explicit edges, leave > enter enforced); the precision ladder on the
     true error (1 cm / 1 deg, 2 cm / 2 deg, 3 cm / 3 deg); c = 0 inside.
  4. the pose income: the kernels (wide 4 cm / 4 deg, narrow 2 cm / 2 deg) and the worked numbers (6.00 / 4.99 / 3.03 / 1.56 / 0.81 /
     0.21 per s at 0-6 cm, the same at 0-6 deg); S and the masks.
  5. the goal draw and the segment length (never observed).
  6. the prices' gates (observed distance; the no-goal hold reads 0 = inside) and the critic's inputs (no time).
  7. the observation model: off = exact; the latency; the refresh period and the hold; the noise; the bias's sd and correlation time;
     the marker fix (the far -> near jump); no goal = 0; a new segment refreshes at once.
  8. the mirror: the sign tuples mdp/gp.py registers for goal_slots / goal_fine / goal_privileged match a mirrored world.
  9. the surgery: the padded parent's actions and values equal the parent's for random new inputs; a perturbed column is detected.
 10. the time-out bootstrap: rsl_rl's PPO adds gamma V(s) to the reward of a timed-out step; GuardedPPO does not override it; Isaac Lab's
     wrapper reports truncated as time_outs for an infinite-horizon env.
 11. the false exits of the observed box: a robot standing still at a true (1 cm, 1 deg) and (2 cm, 2 deg) after the marker fix, the
     error observed through ObsModel (OBS as coded), Monte Carlo: the probability per refresh and the mean time between exits for the
     old rule (enter 4 cm / 8 deg, leave 1.25 x), the 1.25 x rule on the new enter edge, and the new edges; noise + bias, then with kicks.
     2026-12-23, the ROBOT's two sources (OBS_ROBOT, rows gp1_robot / gp1_robot_lidar): the same robot on the localiser alone (AR(1)
     0.8 / 2.9 cm / 0.28 deg at 5.1 Hz) and on the markers, per source.
 12. the robot's model (2026-12-23): the localiser's AR(1) noise (sd per axis, lag-1 and lag-2 correlation of the published error over
     many fixes); the source switch (the localiser's offset is the step, the markers replace the localiser inside their distance and
     give it back outside); the per-segment draws (marker share, distance, offset, ages, refreshes, noise); no markers at mk_share 0; the
     DEFAULT path bit-identical to a562fbc's gp_core (the code the nine gp1 rows train with), the global RNG stream included.
Usage: python -I scripts/test_gp_terms.py   (the isaacsim env's python for test 10)   -> "ALL PASS"
"""
import ast
import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
MDP = REPO / "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/mdp"
GUARDED = REPO / "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/agents/guarded_ppo.py"
WRAPPER = REPO.parent / "IsaacLab/source/isaaclab_rl/isaaclab_rl/rsl_rl/vecenv_wrapper.py"
FAILS = []


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


C = load("gp_core_by_path", MDP / "gp_core.py")
S = load("gp_surgery_by_path", HERE / "gp_surgery.py")
R = math.radians


def check(c, msg):
    print(("  ok  " if c else "  FAIL ") + msg)
    if not c:
        FAILS.append(msg)


def close(a, b, tol=1e-5):
    return abs(float(a) - float(b)) <= tol


def qz(a):
    return torch.tensor([math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)])


def qmul(a, b):
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], dim=-1)


def t1_frames():
    print("1. frames and the torso pose")
    g = torch.Generator().manual_seed(1)
    n = 1000
    p = torch.randn(n, 2, generator=g) * 3
    yaw = (torch.rand(n, generator=g) * 2 - 1) * math.pi
    rel = torch.randn(n, 3, generator=g)
    rel[:, 2] = rel[:, 2].clamp(-3, 3)
    e = C.goal_error_b(p, yaw, C.goal_to_world(p, yaw, rel))
    check(float((e[:, :2] - rel[:, :2]).abs().max()) < 1e-5 and float(C.wrap_pi(e[:, 2] - rel[:, 2]).abs().max()) < 1e-5,
          "goal_to_world -> goal_error_b returns the relative goal (1000 random poses)")
    e1 = C.goal_error_b(torch.zeros(1, 2), torch.tensor([math.pi / 2]), torch.tensor([[0.0, 1.0, math.pi / 2]]))
    check(close(e1[0, 0], 1.0) and close(e1[0, 1], 0.0) and close(e1[0, 2], 0.0), "a pose facing +y sees a goal at +y AHEAD")
    e3 = C.goal_error_b(torch.zeros(1, 2), torch.tensor([3.0]), torch.tensor([[0.0, 0.0, -3.0]]))
    check(abs(float(e3[0, 2])) <= math.pi and close(e3[0, 2], C.wrap_pi(torch.tensor(-6.0))), "eyaw wrapped")
    # the torso pose: upright root at (1, 2, 0.98) yawed 0.5, torso joint 0.2 -> the point straight above the root, heading 0.7
    tp = C.torso_pose(torch.tensor([[1.0, 2.0, 0.98]]), qz(0.5).unsqueeze(0), torch.tensor([0.2]))
    check(close(tp[0, 0], 1.0) and close(tp[0, 1], 2.0) and close(tp[0, 2], 0.7), f"upright: the arm-base point above the root, yaw = root + torso joint {tp.tolist()}")
    # a 1 deg forward pitch of the root moves the point 0.42333 sin(1 deg) = 7.4 mm forward (whole-body lean about the ankles, 1.40 m: 24 mm)
    qp = torch.tensor([[math.cos(R(0.5)), 0.0, math.sin(R(0.5)), 0.0]])
    tq = C.torso_pose(torch.zeros(1, 3), qp, torch.zeros(1))
    check(close(tq[0, 0], 0.42333 * math.sin(R(1.0)), 1e-6), f"1 deg pitch moves the point {1e3 * float(tq[0, 0]):.2f} mm forward (0.42333 sin 1 deg)")
    # random poses against the quaternion product: yaw(q_root x q_z(torso)) and root + R(q_root) R_z (0, 0, h)
    tilt = torch.randn(n, 3, generator=g) * 0.2                                          # tilts up to ~30 deg (a robot on its feet), any yaw
    tilt[:, 2] = 0.0
    ang = tilt.norm(dim=1, keepdim=True).clamp(min=1e-9)
    qtilt = torch.cat([torch.cos(ang / 2), torch.sin(ang / 2) * tilt / ang], dim=1)
    yaw0 = (torch.rand(n, generator=g) * 2 - 1) * math.pi
    q = qmul(torch.stack([torch.cos(yaw0 / 2), torch.zeros(n), torch.zeros(n), torch.sin(yaw0 / 2)], dim=1), qtilt)
    qt = (torch.rand(n, generator=g) * 2 - 1) * 1.0
    pos = torch.randn(n, 3, generator=g)
    tpr = C.torso_pose(pos, q, qt)
    qq = qmul(q, torch.stack([torch.cos(qt / 2), torch.zeros(n), torch.zeros(n), torch.sin(qt / 2)], dim=1))
    Rm = C.quat_to_mat(qq)
    pt = pos + Rm @ torch.tensor(C.TORSO_POINT)
    xa = Rm[:, :, 0]
    gp_, gy_ = float((tpr[:, :2] - pt[:, :2]).abs().max()), float(C.wrap_pi(tpr[:, 2] - torch.atan2(xa[:, 1], xa[:, 0])).abs().max())
    check(gp_ < 1e-5 and gy_ < 1e-4, f"torso_pose = the rigid transform root x Rz(torso joint), 1000 random tilted poses (gaps {gp_:.1e} m, {gy_:.1e} rad)")
    check(close(C.yaw_of(qz(0.7).unsqueeze(0))[0], 0.7), "yaw_of(wxyz)")


def t2_slots_fine():
    print("2. slots and the fine view")
    s = C.slots_of(torch.tensor([[2.5, 0.0, 0.0], [0.10, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.01, 0.0, 0.0]]))
    check(s[0].tolist() == [0.5, 0.0, 0.0] and close(s[1, 0], 0.20), "2.5 m ahead -> 0.5 m/s; 0.10 m -> 0.20")
    check(close(s[2, 0], -0.3) and close(s[3, 1], -0.3) and close(s[4, 2], 0.6), "backward / right / yaw saturate at the box")
    check(close(s[5, 0], 0.02), "1 cm reads 0.02 in a slot (K = 2): below what the parent's command inputs resolve")
    f = C.fine_of(torch.tensor([[0.01, 0.0, R(1.0)], [0.03, -0.03, R(3.0)], [0.06, 0.0, R(6.0)], [-0.2, 0.0, -1.0]]))
    check(close(f[0, 0], 0.2) and close(f[0, 2], 0.2) and close(f[1, 0], 0.6) and close(f[1, 1], -0.6) and close(f[1, 2], 0.6),
          f"fine view: 1 cm and 1 deg both 0.2, 3 cm and 3 deg both 0.6: {[[round(x, 4) for x in r] for r in f[:2].tolist()]}")
    check(f[2].tolist() == [1.0, 0.0, 1.0] and f[3].tolist() == [-1.0, 0.0, -1.0], "fine view saturates at +-1 beyond 5 cm / 5 deg")
    fl = C.fine_of(torch.tensor([[C.LEAVE_XY, 0.0, R(C.LEAVE_YAW_DEG)]]))
    check(close(fl[0, 0], 1.0) and fl[0, 2] < 1.0, f"the fine view reaches the box's leave edge unsaturated in yaw (4 deg reads "
                                                     f"{float(fl[0, 2]):.2f}) and saturates at it in xy (5 cm reads {float(fl[0, 0]):.2f})")


def t3_reach():
    print("3. the observed box (the stop-stepping edge) and the precision ladder")
    box = C.reach_box()
    check(close(box[0], 0.03) and close(box[1], R(2)) and close(box[2], 0.05) and close(box[3], R(4)),
          f"enter 3 cm / 2 deg, leave 5 cm / 4 deg (explicit edges): {tuple(round(x, 5) for x in box)}")
    f, t = torch.zeros(1, dtype=torch.bool), torch.ones(1, dtype=torch.bool)
    E = lambda x, y=0.0: torch.tensor([[x, 0.0, y]])                                    # noqa: E731
    check(bool(C.inside(E(0.029), f, box)) and not bool(C.inside(E(0.031), f, box)), "enter below 3 cm")
    check(bool(C.inside(E(0.0, R(1.9)), f, box)) and not bool(C.inside(E(0.0, R(2.1)), f, box)), "enter below 2 deg")
    check(bool(C.inside(E(0.049), t, box)) and not bool(C.inside(E(0.051), t, box)), "stay to 5 cm, leave beyond")
    check(bool(C.inside(E(0.0, R(3.9)), t, box)) and not bool(C.inside(E(0.0, R(4.1)), t, box)), "stay to 4 deg, leave beyond")
    check(not bool(C.inside(E(0.04, R(3.0)), f, box)) and bool(C.inside(E(0.04, R(3.0)), t, box)),
          "4 cm + 3 deg: outside when coming in, inside when already in (the hysteresis)")
    b2 = C.reach_box(0.02, 1.5, 0.06, 5.0)
    check(close(b2[0], 0.02) and close(b2[1], R(1.5)) and close(b2[2], 0.06) and close(b2[3], R(5)), "the four edges are set independently")
    for bad in ((0.03, 2.0, 0.03, 4.0), (0.03, 2.0, 0.05, 2.0), (0.05, 2.0, 0.04, 4.0)):
        try:
            C.reach_box(*bad)
            ok_ = False
        except AssertionError:
            ok_ = True
        check(ok_, f"a leave edge not beyond the enter edge is refused: {bad}")
    lad = C.ladder_within(torch.tensor([[0.006, 0.006, R(0.9)], [0.01, 0.0, R(1.5)], [0.0, 0.025, R(0.5)], [0.02, 0.02, R(2.5)],
                                        [0.0, 0.0, R(3.5)], [0.031, 0.0, 0.0]]))
    check(tuple(C.LADDER) == ((0.01, 1.0), (0.02, 2.0), (0.03, 3.0)), f"the ladder rungs {C.LADDER}")
    check(lad.tolist() == [[True, True, True], [False, True, True], [False, False, True], [False, False, True], [False, False, False],
                           [False, False, False]],
          "ladder: 8.5 mm + 0.9 deg in all; 1 cm + 1.5 deg from rung 2; 2.5 cm from rung 3; 2.8 cm + 2.5 deg rung 3; 3.5 deg none; 3.1 cm none")
    s = torch.tensor([[0.3, 0.1, 0.2], [0.1, 0.0, 0.0], [0.4, 0.0, 0.0]])
    c = C.reward_command(s, torch.tensor([False, True, False]), torch.tensor([True, True, False]))
    check(c[0].tolist() == s[0].tolist() and c[1].abs().sum() == 0 and c[2].abs().sum() == 0, "c = s outside the box, 0 inside, 0 without a goal")


def income(cm, deg=0.0, ww=2.0, wf=4.0):
    e = torch.tensor([[cm / 100.0, 0.0, R(deg)]])
    return float(ww * C.pose_kernel(e, *C.SIG_WIDE)[0] + wf * C.pose_kernel(e, *C.SIG_FINE)[0])


def t4_income():
    print("4. the pose income")
    check(close(C.SIG_WIDE[0], 0.04) and close(C.SIG_WIDE[1], R(4.0)) and close(C.SIG_FINE[0], 0.02) and close(C.SIG_FINE[1], R(2.0)),
          "kernel widths: wide 4 cm / 4 deg (its own, no longer the box), narrow 2 cm / 2 deg")
    kf = C.pose_kernel(torch.tensor([[0.01, 0.0, 0.0], [0.03, 0.0, 0.0], [0.0, 0.0, R(1)], [0.0, 0.0, R(3)]]), *C.SIG_FINE)
    check(close(kf[0], 0.7788, 1e-4) and close(kf[1], 0.1054, 1e-4) and close(kf[2], 0.7788, 1e-4) and close(kf[3], 0.1054, 1e-4),
          f"narrow kernel: 1 cm 0.78, 3 cm 0.11, 1 deg 0.78, 3 deg 0.11: {[round(float(x), 4) for x in kf]}")
    kw = C.pose_kernel(torch.tensor([[0.01, 0.0, 0.0], [0.04, 0.0, 0.0], [0.0, 0.0, R(1)], [0.0, 0.0, R(4)]]), *C.SIG_WIDE)
    check(close(kw[0], 0.9394, 1e-4) and close(kw[1], 0.3679, 1e-4) and close(kw[2], 0.9394, 1e-4) and close(kw[3], 0.3679, 1e-4),
          f"wide kernel: 1 cm 0.94, 4 cm 0.37, 1 deg 0.94, 4 deg 0.37: {[round(float(x), 4) for x in kw]}")
    want = {0: 6.00, 1: 4.99, 2: 3.03, 3: 1.56, 4: 0.81, 6: 0.21}
    r = {cm: income(cm) for cm in want}
    rd = {d: income(0.0, d) for d in want}
    check(all(close(r[k], want[k], 0.006) for k in want), f"standing income per s at x cm (w_wide 2, w_fine 4): {({k: round(v, 3) for k, v in r.items()})}")
    check(all(close(rd[k], want[k], 0.006) for k in want), f"standing income per s at x deg: {({k: round(v, 3) for k, v in rd.items()})}: "
                                                          f"one degree priced like one centimetre")
    check(r[1] / r[3] > 3.0, f"a landing 1 cm off earns {r[1] / r[3]:.2f} x what 3 cm off earns (the same for 1 deg against 3 deg)")
    check(close(income(1.0, 1.0), 2 * math.exp(-2 / 16) + 4 * math.exp(-2 / 4), 1e-4),
          f"1 cm AND 1 deg: {income(1.0, 1.0):.2f} /s (the exponents add: 2 e^(-1/8) + 4 e^(-1/2))")
    check(bool(torch.isfinite(C.pose_kernel(torch.tensor([[float('nan'), 0.0, 0.0]]), 0.04, 0.1)).all()), "NaN -> finite")
    Sx = C.standing(torch.tensor([True, True, False]), torch.tensor([1.0, 0.4, 1.0]))
    check(torch.allclose(Sx, torch.tensor([1.0, 0.4, 0.0])), "S = both feet down x the settle weight")
    pr = C.pose_rate(torch.zeros(3, 3), Sx, torch.tensor([True, True, True]), 0.02, R(2))
    pr2 = C.pose_rate(torch.zeros(1, 3), torch.ones(1), torch.zeros(1, dtype=torch.bool), 0.02, R(2))
    check(torch.allclose(pr, torch.tensor([1.0, 0.4, 0.0])) and pr2[0] == 0, "pose_rate = k S in an active segment, 0 without a goal")


def t5_draw():
    print("5. the goal draw and the segment length")
    g = torch.Generator().manual_seed(7)
    n = 200000
    rel, kind = C.sample_goals(n, g)
    share = [float((kind == k).float().mean()) for k in range(4)]
    check(all(abs(a - b) < 0.01 for a, b in zip(share, (0.65, 0.10, 0.15, 0.10))), f"kind shares main / short / side / back {share}")
    d = torch.linalg.norm(rel[:, :2], dim=1)
    b = torch.atan2(rel[:, 1], rel[:, 0])
    m = kind == 0
    check(float(d[m].min()) >= 0.3 - 1e-6 and float(d[m].max()) <= 3.0 + 1e-6 and float(b[m].abs().max()) <= 0.6 + 1e-6, "main: d in [0.3, 3.0], bearing +-0.6")
    check(float(rel[:, 2].abs().max()) <= 0.8 + 1e-6 and bool(torch.isfinite(rel).all()), "final heading within +-0.8 rad, finite")
    T = C.nominal_s(torch.tensor([[2.5, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, 0.0, 0.5]]))
    check(close(T[0], 8.25) and close(T[1], 2.75) and close(T[2], 2.5), f"T_nom = 2 + d / 0.4 + |dyaw| / 1: {T.tolist()}")
    rl, tl = C.sample_lead(n, g)
    dl = torch.linalg.norm(rl[:, :2], dim=1)
    check(float(dl.min()) >= 0.8 - 1e-6 and float(dl.max()) <= 4.0 + 1e-6 and float(tl.min()) >= 1.0 and float(tl.max()) <= 3.0, "lead: d 0.8-4.0 m, t 1-3 s")


def t6_gates_critic():
    print("6. the prices' gates and the critic's inputs")
    sr = C.steps_rate(torch.tensor([1, 2, 1, 0]), torch.tensor([[0.29, 0.0, 0.0], [0.05, 0.0, 0.0], [0.31, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    check(sr.tolist() == [1.0, 2.0, 0.0, 0.0], f"steps: real touchdowns inside the OBSERVED 0.30 m, both feet count: {sr.tolist()}")
    check(float(C.steps_rate(torch.tensor([1]), torch.zeros(1, 3))[0]) == 1.0, "no goal (e_obs = 0) reads inside: the price has no hidden gate")
    e = torch.tensor([[5.0, 4.0, 3.0], [0.03, -0.01, R(2)], [float("nan"), 0.0, 0.0], [1.0, 0.0, 0.0]])
    ce = C.critic_extra(e, torch.tensor([True, True, True, False]), torch.tensor([True, False, False, False]))
    check(tuple(ce.shape) == (4, 8) and bool(torch.isfinite(ce).all()) and float(ce.abs().max()) <= 1.5, "critic: 8 inputs, finite, within +-1.5")
    check(close(ce[1, 0], 0.01) and close(ce[1, 3], 0.6) and close(ce[1, 4], -0.2) and close(ce[1, 5], 0.4) and ce[1, 6] == 0 and ce[1, 7] == 1,
          f"critic (ex / 3, ey / 3, eyaw / pi, fine x 3, lead, goal): {[round(float(x), 4) for x in ce[1]]}")
    check(ce[3].abs().sum() == 0 and ce[0, 6] == 1, "no goal -> 0 (the goal flag 0); lead flag")


def om_cfg(**kw):
    c = dict(C.OBS)
    c.update(kw)
    return c


def t7_obs_model():
    print("7. the observation model")
    dt, n = 0.02, 4000
    act = torch.ones(n, dtype=torch.bool)
    goal = torch.tensor([[5.0, 0.0, 0.0]]).expand(n, -1).clone()
    # off: exact
    om = C.ObsModel(n, dt, "cpu", om_cfg(on=False))
    pose = torch.zeros(n, 3)
    om.reset_episode(torch.arange(n), pose)
    om.new_segment(torch.arange(n))
    eo = om.step(pose, goal, act, torch.full((n,), 5.0))
    check(float((eo - C.goal_error_b(pose[:, :2], pose[:, 2], goal)).abs().max()) == 0.0, "off: e_obs = e_true exactly")
    # latency: no noise, no bias, no kicks, period one step, lat 0.30 s; the robot walks +x at 0.5 m/s -> e_obs = e_true + 0.15 m
    quiet = dict(noise_xy=0.0, noise_yaw_deg=0.0, far_xy=0.0, far_yaw_deg=0.0, near_xy=0.0, near_yaw_deg=0.0, kick_rate=0.0)
    om = C.ObsModel(n, dt, "cpu", om_cfg(lat_s=(0.30, 0.30), period_s=(0.02, 0.02), **quiet))
    om.reset_episode(torch.arange(n), pose)
    om.new_segment(torch.arange(n))
    for k in range(40):
        pose = torch.zeros(n, 3)
        pose[:, 0] = 0.5 * dt * (k + 1)
        eo = om.step(pose, goal, act, torch.full((n,), 4.0))
    et = C.goal_error_b(pose[:, :2], pose[:, 2], goal)
    check(close(float((eo - et)[:, 0].mean()), 0.15, 1e-4), f"latency 0.30 s at 0.5 m/s: e_obs - e_true = {float((eo - et)[:, 0].mean()):.4f} m (0.15)")
    # the period and the hold: 0.20 s -> e_obs changes every 10th step, 5 refreshes per s
    om = C.ObsModel(n, dt, "cpu", om_cfg(lat_s=(0.0, 0.0), period_s=(0.20, 0.20), **quiet))
    pose = torch.zeros(n, 3)
    om.reset_episode(torch.arange(n), pose)
    om.new_segment(torch.arange(n))
    changes, prev = 0, None
    for k in range(100):
        pose = torch.zeros(n, 3)
        pose[:, 0] = 0.5 * dt * (k + 1)
        eo = om.step(pose, goal, act, torch.full((n,), 4.0)).clone()
        if prev is not None and float((eo - prev).abs().max()) > 0:
            changes += 1
        prev = eo
    check(changes == 9 and om.refresh == 10 * n, f"period 0.20 s: e_obs refreshed {om.refresh // n} times in 2 s, held between ({changes} changes)")
    # the noise: a robot standing still, noise only (1 cm / 1 deg per axis)
    om = C.ObsModel(n, dt, "cpu", om_cfg(lat_s=(0.0, 0.0), period_s=(0.02, 0.02), **{**quiet, "noise_xy": 0.01, "noise_yaw_deg": 1.0}))
    pose = torch.zeros(n, 3)
    om.reset_episode(torch.arange(n), pose)
    om.new_segment(torch.arange(n))
    g0 = torch.zeros(n, 3)
    eo = om.step(pose, g0, act, torch.zeros(n))
    check(close(float(eo[:, 0].std()), 0.01, 0.0008) and close(float(eo[:, 2].std()), R(1.0), R(0.08)),
          f"noise sd {1e3 * float(eo[:, 0].std()):.1f} mm, {math.degrees(float(eo[:, 2].std())):.2f} deg (1 cm, 1 deg)")
    # the bias: stationary sd = far_xy, correlation e^-1 after tau = 5 s; no fix (p_fix 0)
    om = C.ObsModel(n, dt, "cpu", om_cfg(lat_s=(0.0, 0.0), period_s=(0.02, 0.02), **{**quiet, "far_xy": 0.02, "far_yaw_deg": 1.5}, p_fix=0.0))
    om.reset_episode(torch.arange(n), pose)
    om.new_segment(torch.arange(n))
    b0 = om.bias.clone()
    check(close(float(b0[:, 0].std()), 0.02, 0.0015) and close(float(b0[:, 2].std()), R(1.5), R(0.12)),
          f"a new segment's far bias sd {1e3 * float(b0[:, 0].std()):.1f} mm / {math.degrees(float(b0[:, 2].std())):.2f} deg (20 mm, 1.5 deg)")
    med = float(torch.linalg.norm(b0[:, :2], dim=1).median())
    check(0.020 < med < 0.028, f"|b_xy| median {1e3 * med:.1f} mm (Rayleigh(0.02): 23.5 mm), inside the measured 1-6 cm")
    for _ in range(250):
        om.step(pose, g0, act, torch.full((n,), 5.0))
    b1 = om.bias
    rho = float((b0[:, 0] * b1[:, 0]).mean() / (b0[:, 0].std() * b1[:, 0].std()))
    check(close(float(b1[:, 0].std()), 0.02, 0.0015) and close(rho, math.exp(-1.0), 0.05),
          f"after 5 s: sd {1e3 * float(b1[:, 0].std()):.1f} mm (stationary), correlation {rho:.3f} (e^-1 = 0.368)")
    # the marker fix: inside fix_d the bias jumps far -> near in one tick
    om = C.ObsModel(n, dt, "cpu", om_cfg(lat_s=(0.0, 0.0), period_s=(0.02, 0.02), **{**quiet, "far_xy": 0.02, "near_xy": 0.005},
                                         p_fix=1.0, fix_d=(1.0, 1.0)))
    om.reset_episode(torch.arange(n), pose)
    om.new_segment(torch.arange(n))
    om.step(pose, g0, act, torch.full((n,), 1.5))
    check(om.fixes == 0, "no fix at 1.5 m (fix distance 1.0 m)")
    om.step(pose, g0, act, torch.full((n,), 0.9))
    check(om.fixes == n and bool(om.locked.all()) and close(float(om.bias[:, 0].std()), 0.005, 0.0006),
          f"fix at 0.9 m: all locked, bias sd now {1e3 * float(om.bias[:, 0].std()):.1f} mm (5 mm)")
    check(close(om.fix_jump_sum / n, 0.0256, 0.002), f"the fix's jump |b_far - b_near| mean {1e3 * om.fix_jump_sum / n:.1f} mm (several cm at the tail)")
    # no goal -> 0; a new segment refreshes at the next step
    om = C.ObsModel(n, dt, "cpu", om_cfg(period_s=(0.20, 0.20)))
    om.reset_episode(torch.arange(n), pose)
    off = torch.zeros(n, dtype=torch.bool)
    check(float(om.step(pose, goal, off, torch.full((n,), 5.0)).abs().max()) == 0.0, "no goal: e_obs = 0")
    om.new_segment(torch.arange(n))
    eo = om.step(pose, goal, act, torch.full((n,), 5.0))
    check(bool((eo[:, 0] > 4.0).all()), "a new segment's first step already shows its goal (refreshed at once)")


def t8_mirror():
    print("8. the mirror rules (mdp/gp.py)")
    src = (MDP / "gp.py").read_text()
    reg = {}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "setdefault" and "_TERM_KIND" in ast.unparse(node.func):
            reg[ast.literal_eval(node.args[0])] = ast.literal_eval(node.args[1])
    check(set(reg) == {"goal_slots", "goal_fine", "goal_privileged"}, f"three terms registered: {sorted(reg)}")
    g = torch.Generator().manual_seed(3)
    n = 500
    p = torch.randn(n, 2, generator=g)
    yaw = (torch.rand(n, generator=g) * 2 - 1) * 3.0
    goal = torch.cat([torch.randn(n, 2, generator=g) * 0.05 + p, ((torch.rand(n, 1, generator=g) * 2 - 1) * 3.0)], dim=1)
    e = C.goal_error_b(p, yaw, goal)
    em = C.goal_error_b(p * torch.tensor([1.0, -1.0]), -yaw, goal * torch.tensor([1.0, -1.0, -1.0]))
    for name, f in (("goal_slots", lambda x: C.slots_of(x, lo=(-9, -9, -9), hi=(9, 9, 9))), ("goal_fine", C.fine_of)):
        sg = torch.tensor(reg[name][1])
        check(reg[name][0] == "signs" and float((f(em) - f(e) * sg).abs().max()) < 1e-4, f"{name} mirror = {tuple(sg.tolist())}")
    a = torch.ones(n, dtype=torch.bool)
    ld = torch.rand(n, generator=g) < 0.5
    ce, cem = C.critic_extra(e, a, ld), C.critic_extra(em, a, ld)
    check(reg["goal_privileged"][0] == "signsn" and float((cem - ce * torch.tensor(reg["goal_privileged"][1])).abs().max()) < 1e-4,
          f"goal_privileged mirror = {reg['goal_privileged'][1]}")
    check(C.TORSO_POINT[1] == 0.0, "the arm-base point lies on the sagittal axis (y = 0): the torso pose mirrors exactly")
    check(C.BOX_LO[1] == -C.BOX_HI[1] and C.BOX_LO[2] == -C.BOX_HI[2], "the slots' box is symmetric in y and yaw")


def t9_surgery():
    print("9. the surgery (scripts/gp_surgery.py)")
    src = Path(S.PARENT_DIR) / "model_204944.pt"
    if not src.exists():
        print(f"  skip (no parent at {src})")
        return
    par = torch.load(src, map_location="cpu", weights_only=False)
    pad = S.pad_checkpoint(par)
    res = S.check(par, pad)
    check(res["actor_state_dict"]["width"] == [450, 465] and res["critic_state_dict"]["width"] == [120, 131], "widths 450 -> 465, 120 -> 131")
    for k in ("actor_state_dict", "critic_state_dict"):
        r = res[k]
        check(r["gap_f64"] < 1e-8 and r["gap_f32"] < 1e-5 and r["gap_f64_wide_inputs"] < 1e-8,
              f"{k}: max |parent - padded| with random new inputs f64 {r['gap_f64']:.2e}, f32 {r['gap_f32']:.2e}")
    check(res["iter"] == 204944, "iteration 204944 kept")
    bad = {kk: {a: b.clone() for a, b in v.items()} if isinstance(v, dict) and kk.endswith("state_dict") and kk != "optimizer_state_dict" else v
           for kk, v in pad.items()}
    bad["actor_state_dict"]["mlp.0.weight"][:, 460] = 1e-3
    gap = S.max_gap(par["actor_state_dict"], bad["actor_state_dict"], 450, 15)
    check(gap > 1e-6, f"a perturbed new column IS detected (gap {gap:.2e})")
    o = pad["optimizer_state_dict"]["state"]
    check(bool((o[1]["exp_avg"][:, 450:] == 0).all()) and bool((o[9]["exp_avg"][:, 120:] == 0).all()), "Adam exp_avg 0 in the new columns")
    check(torch.allclose(o[1]["exp_avg_sq"][:, 464], par["optimizer_state_dict"]["state"][1]["exp_avg_sq"][:, 435:450].mean(dim=1)),
          "Adam exp_avg_sq of a new column = the row's mean over the command columns")
    out = Path(S.OUT_DIR) / "model_204944.pt"
    if out.exists():
        res2 = S.check(par, torch.load(out, map_location="cpu", weights_only=False))
        check(res2["actor_state_dict"]["gap_f64"] < 1e-8 and res2["actor_state_dict"]["width"] == [450, 465],
              f"the WRITTEN transplant ({out.parent.name}, md5 {S.md5(str(out))}) passes the same checks")
    else:
        print(f"  (no written transplant at {out} yet)")


def t10_timeout_bootstrap():
    print("10. the time-out bootstrap")
    gsrc = GUARDED.read_text()
    defs = {n.name for n in ast.walk(ast.parse(gsrc)) if isinstance(n, ast.FunctionDef)}
    check("process_env_step" not in defs, "GuardedPPO does not override process_env_step (it inherits rsl_rl's)")
    if WRAPPER.exists():
        w = WRAPPER.read_text()
        i = w.find("if not self.unwrapped.cfg.is_finite_horizon:")
        check(i > 0 and 'extras["time_outs"] = truncated' in w[i:i + 120], "Isaac Lab's wrapper: infinite horizon -> extras['time_outs'] = truncated")
    else:
        print(f"  skip the wrapper check (no {WRAPPER})")
    try:
        from rsl_rl.algorithms import PPO
    except Exception as ex:                                                          # noqa: BLE001
        print(f"  skip the PPO check (rsl_rl not importable here: {ex}); run with the isaacsim env's python")
        return
    stored = []
    net = SimpleNamespace(update_normalization=lambda o: None, reset=lambda d: None)
    tr = SimpleNamespace(values=torch.tensor([[10.0], [10.0], [10.0]]), rewards=None, dones=None, clear=lambda: None)
    stub = SimpleNamespace(actor=net, critic=net, rnd=None, gamma=0.99, transition=tr, device="cpu",
                           storage=SimpleNamespace(add_transition=lambda t: stored.append(t.rewards.clone())))
    PPO.process_env_step(stub, None, torch.tensor([1.0, 1.0, 1.0]), torch.tensor([1, 1, 0]),
                         {"time_outs": torch.tensor([1, 0, 0])})
    r = stored[0]
    check(close(r[0], 1.0 + 0.99 * 10.0) and close(r[1], 1.0) and close(r[2], 1.0),
          f"rsl_rl PPO.process_env_step: a timed-out step's reward += gamma V(s) ({float(r[0]):.2f}), a terminated one unchanged "
          f"({float(r[1]):.2f}): the 60 s end is not a loss")


def false_exits(e_cm, e_deg, rules, n=1500, T=300.0, dt=0.02, seed=11, **obs):
    """a robot standing still at a TRUE error (e_cm ahead, e_deg), the marker fix already in (the near bias), the error observed
    through ObsModel (OBS as coded, `obs` overrides); every rule = an observed box (enter xy, enter yaw, leave xy, leave yaw) run on the
    SAME e_obs stream, starting inside. Returns {rule: (P(exit | a refresh while inside), mean s between exits, share of time inside)}."""
    cfg = om_cfg(p_fix=1.0, fix_d=(1.0, 1.0), **obs)
    om = C.ObsModel(n, dt, "cpu", cfg, torch.Generator().manual_seed(seed))
    pose, act = torch.zeros(n, 3), torch.ones(n, dtype=torch.bool)
    goal = torch.tensor([[e_cm / 100.0, 0.0, R(e_deg)]]).expand(n, -1).clone()
    d = torch.full((n,), e_cm / 100.0)
    om.reset_episode(torch.arange(n), pose)
    om.new_segment(torch.arange(n))
    om.step(pose, goal, act, d)                                                          # the fix (true distance < 1 m)
    assert bool(om.locked.all())
    at = {k: torch.ones(n, dtype=torch.bool) for k in rules}
    ex, ref_in, t_in = dict.fromkeys(rules, 0), dict.fromkeys(rules, 0), dict.fromkeys(rules, 0.0)
    for _ in range(int(T / dt)):
        upd = om.ctr <= 1                                                                # this step refreshes e_obs (ctr -= 1 -> <= 0)
        eo = om.step(pose, goal, act, d)
        for k, box in rules.items():
            new = C.inside(eo, at[k], box)
            ex[k] += int((at[k] & ~new).sum())
            ref_in[k] += int((at[k] & upd).sum())
            t_in[k] += dt * float(new.sum())
            at[k] = new
    return {k: (ex[k] / max(1, ref_in[k]), n * T / max(1, ex[k]), t_in[k] / (n * T)) for k in rules}


def t11_false_exits():
    print("11. the observed box's false exits (a robot standing still, the error observed through ObsModel, after the marker fix)")
    old = (0.04, R(8.0), 0.05, R(10.0))                                                 # 2026-12-22: REACH 4 cm / 8 deg, leave 1.25 x
    hyst = (0.03, R(2.0), 0.0375, R(2.5))                                               # the 1.25 x rule on the new enter edge
    new = C.reach_box()                                                                 # enter 3 cm / 2 deg, leave 5 cm / 4 deg
    # the Monte Carlo against the closed form: white noise only (no bias, no kicks), the yaw edge alone: at a true 1 deg, leave 4 deg,
    # noise sd 1 deg -> P(exit per refresh) = Q(3) + Q(5) = 0.00135
    q = lambda z: 0.5 * math.erfc(z / math.sqrt(2.0))                                   # noqa: E731
    p_cf = q(3.0) + q(5.0)
    mc = false_exits(1, 1, {"yaw": (9.0, R(2.0), 9.0, R(4.0))}, near_xy=0.0, near_yaw_deg=0.0, kick_rate=0.0)["yaw"]
    check(abs(mc[0] / p_cf - 1.0) < 0.10, f"Monte Carlo = closed form (noise only, yaw edge 4 deg, true 1 deg): P per refresh "
                                          f"{mc[0]:.5f} vs Q(3) + Q(5) = {p_cf:.5f}")
    names = {"old (4 cm / 8 deg -> 5 cm / 10 deg)": old, "1.25 x on the new enter (3 cm / 2 deg -> 3.75 cm / 2.5 deg)": hyst,
             "new (3 cm / 2 deg -> 5 cm / 4 deg)": new, "proposal (3 cm / 2 deg -> 5 cm / 4.75 deg)": C.reach_box(0.03, 2.0, 0.05, 4.75),
             "proposal (3 cm / 2 deg -> 5 cm / 5 deg)": C.reach_box(0.03, 2.0, 0.05, 5.0)}
    res = {}
    for kick in (False, True):
        for ec in (1, 2):
            r = false_exits(ec, ec, names, **({} if kick else {"kick_rate": 0.0}))
            res[(kick, ec)] = r
            print(f"  -- true ({ec} cm, {ec} deg), {'noise + bias + kicks (OBS as coded)' if kick else 'noise + bias (kicks off)'}:")
            for k, (p, tb, fin) in r.items():
                print(f"       {k:62s} P(exit | refresh) {p:.4f}, one false exit every {tb:7.1f} s, inside {fin:.3f} of the time")
    nb = res[(False, 1)]
    check(nb[list(names)[1]][1] < 5.0, f"the 1.25 x rule on the new enter edge: a robot standing truly 1 cm / 1 deg off is thrown out every "
                                       f"{nb[list(names)[1]][1]:.1f} s by the noise (the ping-pong)")
    check(nb[list(names)[2]][1] >= 30.0, f"the new edges, noise + bias: one false exit every {nb[list(names)[2]][1]:.0f} s at a true 1 cm / "
                                         f"1 deg (aim: at most one per 30 s)")
    check(nb[list(names)[0]][1] > 120.0, f"the old rule (8 deg enter, 10 deg leave) never ping-ponged: one every {nb[list(names)[0]][1]:.0f} s")
    kb = res[(True, 1)]
    tb_new = kb[list(names)[2]][1]
    print(f"  {'OPEN' if tb_new < 30.0 else 'note'}: with the kicks as coded (re-fix jumps 0.03 /s, 2-5 cm, +-2 deg, decaying over 5 s) the new "
          f"edges give one exit every {tb_new:.0f} s at a true 1 cm / 1 deg (the old rule {kb[list(names)[0]][1]:.0f} s); the yaw leave edge "
          f"4.75 deg gives {kb[list(names)[3]][1]:.0f} s, 5 deg {kb[list(names)[4]][1]:.0f} s (not applied: a design decision)")
    t11_robot(new)


def robot_cfg(kicks=False, **rb):
    """OBS with the robot's two sources (OBS_ROBOT + `rb` overrides); OBS's kicks off unless asked"""
    return om_cfg(robot=dict(C.OBS_ROBOT, **rb), **({} if kicks else {"kick_rate": 0.0}))


def false_exits_robot(e_cm, e_deg, rules, n=1500, T=120.0, dt=0.02, seed=12, kicks=False, **rb):
    """the robot's two sources: a robot standing still at a TRUE error (e_cm ahead, e_deg), the localiser's offset ZERO (the error it
    reads is centred on where it stands: the noise alone, then the kicks), every rule run on the SAME e_obs stream, starting inside.
    Returns ({rule: (P(exit | a refresh while inside), mean s between exits, share of time inside)}, P(a refresh beyond each rule's
    leave edge), the share of the time on the markers)"""
    om = C.ObsModel(n, dt, "cpu", robot_cfg(kicks, **{"loc_off_m": (0.0, 0.0), "loc_off_yaw_deg": (0.0, 0.0), **rb}),
                    torch.Generator().manual_seed(seed))
    pose, act = torch.zeros(n, 3), torch.ones(n, dtype=torch.bool)
    goal = torch.tensor([[e_cm / 100.0, 0.0, R(e_deg)]]).expand(n, -1).clone()
    d = torch.full((n,), e_cm / 100.0)
    om.reset_episode(torch.arange(n), pose)
    om.new_segment(torch.arange(n))
    for _ in range(10):                                                                  # the first readings (and the switch, if markers)
        om.step(pose, goal, act, d)
    at = {k: torch.ones(n, dtype=torch.bool) for k in rules}
    ex, ref_in, t_in, beyond, refs = dict.fromkeys(rules, 0), dict.fromkeys(rules, 0), dict.fromkeys(rules, 0.0), dict.fromkeys(rules, 0), 0
    on_mk = 0.0
    for _ in range(int(T / dt)):
        eo = om.step(pose, goal, act, d)
        upd = om.upd
        refs += int(upd.sum())
        on_mk += float(om.near_now.float().mean())
        dxy, dyaw = torch.linalg.norm(eo[:, :2], dim=1), eo[:, 2].abs()
        for k, box in rules.items():
            new = C.inside(eo, at[k], box)
            ex[k] += int((at[k] & ~new).sum())
            ref_in[k] += int((at[k] & upd).sum())
            beyond[k] += int((upd & ((dxy >= box[2]) | (dyaw >= box[3]))).sum())
            t_in[k] += dt * float(new.sum())
            at[k] = new
    res = {k: (ex[k] / max(1, ref_in[k]), n * T / max(1, ex[k]), t_in[k] / (n * T)) for k in rules}
    return res, {k: beyond[k] / max(1, refs) for k in rules}, on_mk / int(T / dt)


def t11_robot(new):
    print("  -- 2026-12-23, the ROBOT's two sources (OBS_ROBOT): a robot standing still, the localiser's offset zero, the box rules:")
    rules = {"new (3 cm / 2 deg -> 5 cm / 4 deg)": new, "leave 7 cm / 4 deg": C.reach_box(0.03, 2.0, 0.07, 4.0),
             "leave 10 cm / 4 deg": C.reach_box(0.03, 2.0, 0.10, 4.0)}
    k0 = list(rules)[0]
    out = {}
    for name, kw in (("the localiser alone (AR(1), 5.1 Hz)", dict(p_mk=0.0)), ("the localiser alone + the kicks", dict(p_mk=0.0, kicks=True)),
                     ("the markers (taken over at 1.0 m)", dict(p_mk=1.0, mk_d=(1.0, 1.0)))):
        for ec in (0, 1):
            r, pb, mk = false_exits_robot(ec, ec, rules, **kw)
            out[(name, ec)] = (r, pb, mk)
            print(f"  -- true ({ec} cm, {ec} deg), {name}: on the markers {mk:.2f} of the time")
            for k, (p, tb, fin) in r.items():
                print(f"       {k:40s} P(exit | refresh) {p:.4f}, one false exit every {tb:7.1f} s, inside {fin:.3f} of the time, "
                      f"P(a reading beyond the leave edge) {pb[k]:.4f}")
    # the per-reading probability beyond 5 cm / 4 deg against a direct draw of the stationary noise (x 0.8 cm, y 2.9 cm, yaw 0.28 deg)
    g = torch.Generator().manual_seed(99)
    sd = torch.tensor([C.OBS_ROBOT["loc_sd"][0], C.OBS_ROBOT["loc_sd"][1], R(C.OBS_ROBOT["loc_sd"][2])])
    z = torch.randn(2_000_000, 3, generator=g) * sd + torch.tensor([0.01, 0.0, R(1.0)])
    p_direct = float(((torch.linalg.norm(z[:, :2], dim=1) >= new[2]) | (z[:, 2].abs() >= new[3])).float().mean())
    p_mc = out[("the localiser alone (AR(1), 5.1 Hz)", 1)][1][k0]
    check(abs(p_mc / p_direct - 1.0) < 0.05, f"the localiser at a true 1 cm / 1 deg: a reading lies beyond 5 cm / 4 deg with P {p_mc:.4f} "
                                              f"(a direct draw of the stationary noise: {p_direct:.4f}; GP_DESIGN section 9: 8.9 %)")
    tb_loc = out[("the localiser alone (AR(1), 5.1 Hz)", 1)][0][k0][1]
    check(2.0 <= tb_loc <= 6.0, f"the localiser alone, true 1 cm / 1 deg, the new edges: one false exit every {tb_loc:.1f} s (GP_DESIGN "
                                f"section 9's AR(1) estimate: 3.5 s; the aim was at most one per 30 s)")
    tb_mk = out[("the markers (taken over at 1.0 m)", 1)][0][k0][1]
    mk_share = out[("the markers (taken over at 1.0 m)", 1)][2]
    check(mk_share > 0.999 and tb_mk >= 300.0, f"the markers, true 1 cm / 1 deg: on the markers {mk_share:.3f} of the time, one false "
                                               f"exit every {tb_mk:.0f} s (the fix spread 1-10 mm / 0.08-0.53 deg cannot reach the 5 cm / 4 deg edge)")
    tb_k = out[("the localiser alone + the kicks", 1)][0][k0][1]
    print(f"  note: the localiser alone with OBS's kicks: one false exit every {tb_k:.1f} s; a 7 cm leave edge gives "
          f"{out[('the localiser alone (AR(1), 5.1 Hz)', 1)][0]['leave 7 cm / 4 deg'][1]:.1f} s, 10 cm "
          f"{out[('the localiser alone (AR(1), 5.1 Hz)', 1)][0]['leave 10 cm / 4 deg'][1]:.1f} s (not applied: a design decision)")


def t12_robot_model():
    print("12. the robot's two sources (OBS_ROBOT) and the default path")
    dt = 0.02
    # the localiser's AR(1): a robot standing still on the goal, offset 0, no kicks, refresh fixed at 0.20 s, age 0: e_obs = -(noise)
    n = 20000
    om = C.ObsModel(n, dt, "cpu", robot_cfg(loc_off_m=(0.0, 0.0), loc_off_yaw_deg=(0.0, 0.0), loc_period_s=(0.2, 0.2), loc_lat_s=(0.0, 0.0),
                                            p_mk=0.0), torch.Generator().manual_seed(5))
    pose, act, g0, d0 = torch.zeros(n, 3), torch.ones(n, dtype=torch.bool), torch.zeros(n, 3), torch.zeros(n)
    om.reset_episode(torch.arange(n), pose)
    om.new_segment(torch.arange(n))
    E = []
    for _ in range(10 * 60):
        eo = om.step(pose, g0, act, d0)
        if bool(om.upd.all()):
            E.append(eo.clone())
    E = torch.stack(E)                                                                   # (fixes, envs, 3)
    want = torch.tensor([C.OBS_ROBOT["loc_sd"][0], C.OBS_ROBOT["loc_sd"][1], R(C.OBS_ROBOT["loc_sd"][2])])
    sd = E.reshape(-1, 3).std(dim=0)
    sd0 = E[0].std(dim=0)
    check(E.shape[0] == 60 and bool(((sd / want - 1).abs() < 0.03).all()) and bool(((sd0 / want - 1).abs() < 0.03).all()),
          f"the localiser's published error, {E.shape[0]} fixes x {n} envs: sd x {1e3 * float(sd[0]):.2f} mm, y {1e3 * float(sd[1]):.2f} mm, "
          f"yaw {math.degrees(float(sd[2])):.3f} deg (8 / 29 mm, 0.28 deg; the first fix already {1e3 * float(sd0[1]):.1f} mm in y: stationary start)")
    rho = math.exp(-0.2 / C.OBS_ROBOT["loc_tau_s"])
    Ec = E - E.mean(dim=(0, 1))
    lag = lambda k: (Ec[k:] * Ec[:-k]).mean(dim=(0, 1)) / (Ec[k:].std(dim=(0, 1)) * Ec[:-k].std(dim=(0, 1)))   # noqa: E731
    l1, l2 = lag(1), lag(2)
    check(bool(((l1 - rho).abs() < 0.02).all()) and bool(((l2 - rho ** 2).abs() < 0.02).all()),
          f"AR(1) per axis: lag-1 correlation x / y / yaw {[round(float(v), 3) for v in l1]} (exp(-0.2 / 0.4) = {rho:.3f}), lag-2 "
          f"{[round(float(v), 3) for v in l2]} ({rho ** 2:.3f})")
    check(om.loc_fixes == 60 * n and om.fixes == 0 and not bool(om.src_mk.any()), "mk_share 0: every reading from the localiser, no switch")
    # the source switch: no noise, ages 0, the offset exactly 4 cm (heading 0), markers usable inside 1.0 m in every segment
    n = 4000
    om = C.ObsModel(n, dt, "cpu", robot_cfg(loc_sd=(0.0, 0.0, 0.0), mk_sd_lo=(0.0, 0.0, 0.0), mk_sd_hi=(0.0, 0.0, 0.0), loc_lat_s=(0.0, 0.0),
                                            mk_lat_s=(0.0, 0.0), loc_period_s=(0.2, 0.2), mk_period_s=(0.08, 0.08), mk_slow=0.0, p_mk=1.0, mk_d=(1.0, 1.0),
                                            loc_off_m=(0.04, 0.04), loc_off_yaw_deg=(0.0, 0.0)), torch.Generator().manual_seed(6))
    pose = torch.zeros(n, 3)
    goal = torch.tensor([[0.8, 0.1, R(5.0)]]).expand(n, -1).clone()
    et = C.goal_error_b(pose[:, :2], pose[:, 2], goal)
    om.reset_episode(torch.arange(n), pose)
    om.new_segment(torch.arange(n))
    for _ in range(30):
        eo = om.step(pose, goal, act[:n], torch.full((n,), 1.5))
    gap = torch.linalg.norm((eo - et)[:, :2], dim=1)
    check(not bool(om.src_mk.any()) and float((gap - 0.04).abs().max()) < 1e-5,
          f"at 1.5 m: the localiser, |e_obs - e_true| = its offset {1e3 * float(gap.mean()):.2f} mm (4 cm, any direction)")
    for _ in range(30):
        eo = om.step(pose, goal, act[:n], torch.full((n,), 0.9))
    check(bool(om.src_mk.all()) and om.fixes == n and float((eo - et).abs().max()) < 1e-6 and close(om.fix_jump_sum / n, 0.04, 1e-5),
          f"at 0.9 m: the markers took over in every env ({om.fixes} switches), e_obs = e_true (no noise, no age), the step "
          f"{1e3 * om.fix_jump_sum / n:.2f} mm = the offset; the localiser's fixes in between not published")
    for _ in range(12):
        eo = om.step(pose, goal, act[:n], torch.full((n,), 1.2))
    gap = torch.linalg.norm((eo - et)[:, :2], dim=1)
    check(not bool(om.src_mk.any()) and float((gap - 0.04).abs().max()) < 1e-5, "back at 1.2 m: the localiser's next fix is the source again")
    # the per-segment draws (gp1_robot's numbers)
    n = 200000
    om = C.ObsModel(n, dt, "cpu", robot_cfg(), torch.Generator().manual_seed(8))
    om.reset_episode(torch.arange(n), torch.zeros(n, 3))
    om.new_segment(torch.arange(n))
    r = C.OBS_ROBOT
    off = torch.linalg.norm(om.loc_off[:, :2], dim=1)
    unit = om.loc_off[:, :2] / off.unsqueeze(1)
    check(close(float(om.will_mk.float().mean()), r["p_mk"], 0.005) and float(om.mk_d.min()) >= 0.3 - 1e-6 and float(om.mk_d.max()) <= 1.0 + 1e-6,
          f"markers usable in {float(om.will_mk.float().mean()):.3f} of the segments (0.8), taking over at {float(om.mk_d.min()):.2f}-"
          f"{float(om.mk_d.max()):.2f} m")
    oy = om.loc_off[:, 2].abs()
    check(float(off.min()) >= 0.01 - 1e-6 and float(off.max()) <= 0.06 + 1e-6 and close(float(off.mean()), 0.035, 0.0005)
          and float(torch.linalg.norm(unit.mean(dim=0))) < 0.01 and float(oy.min()) >= R(0.5) - 1e-7 and float(oy.max()) <= R(1.5) + 1e-7
          and abs(float((om.loc_off[:, 2] > 0).float().mean()) - 0.5) < 0.005,
          f"the localiser's offset: |xy| {1e3 * float(off.min()):.1f}-{1e3 * float(off.max()):.1f} mm, mean {1e3 * float(off.mean()):.1f} "
          f"(U(10, 60): 35), any direction (|mean unit vector| {float(torch.linalg.norm(unit.mean(dim=0))):.4f}); heading "
          f"{math.degrees(float(oy.min())):.2f}-{math.degrees(float(oy.max())):.2f} deg either sign (the exam's U(0.5, 1.5))")
    st = lambda x: (int(x.min()), int(x.max()))                                          # noqa: E731
    slow = float((om.mk_per >= 6).float().mean())                                        # round(U(5, 10)) >= 6 in 0.9 of the slow share
    check(st(om.loc_lat) == (17, 20) and st(om.loc_per) == (9, 11) and st(om.mk_lat) == (8, 15) and st(om.mk_per) == (3, 10)
          and close(slow, 0.9 * r["mk_slow"], 0.005),
          f"ages / refreshes in env steps of 20 ms: localiser {st(om.loc_lat)} / {st(om.loc_per)} (0.34-0.40 s / 0.18-0.22 s), markers "
          f"{st(om.mk_lat)} / {st(om.mk_per)} (0.15-0.30 s / 0.06-0.10 s, slower 0.10-0.20 s in {r['mk_slow']} of the segments: "
          f"{slow:.3f} at >= 0.12 s, expected {0.9 * r['mk_slow']:.3f})")
    lo, hi = torch.tensor(r["mk_sd_lo"]), torch.tensor(r["mk_sd_hi"])
    msd = om.mk_sd * torch.tensor([1.0, 1.0, 180.0 / math.pi])
    check(bool((msd.min(dim=0).values >= lo - 1e-6).all()) and bool((msd.max(dim=0).values <= hi + 1e-6).all()),
          f"the markers' noise sd per segment within the fix spread at rest x {r['mk_sd_lo'][0]}-{r['mk_sd_hi'][0]} m, "
          f"y {r['mk_sd_lo'][1]}-{r['mk_sd_hi'][1]} m, yaw {r['mk_sd_lo'][2]}-{r['mk_sd_hi'][2]} deg")
    check(om.L == 21 and "robot" not in C.OBS, f"the ring holds the oldest age (0.40 s: {om.L} steps); OBS itself carries no 'robot' key")
    t12_default_unchanged()


def t12_default_unchanged(ref="a562fbc"):
    """the DEFAULT path (OBS, no 'robot' key) against the gp_core of `ref` (the commit the nine gp1 rows train with): the same e_obs,
    bias, marker-fix state and counters at every step, and the same global RNG stream afterwards, through resets, segments, fixes
    and kicks"""
    import subprocess
    import tempfile
    try:
        src = subprocess.run(["git", "-C", str(REPO), "show", f"{ref}:source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/mdp/gp_core.py"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as ex:
        print(f"  skip the bit-identity check (git show {ref} failed: {ex})")
        return
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(src)
    O = load("gp_core_" + ref, f.name)
    check(O.OBS == C.OBS, f"OBS unchanged against {ref}")
    n, dt, T = 512, 0.02, 900
    gi = torch.Generator().manual_seed(21)                                               # the scripted world (its own generator)
    vel = (torch.rand(T, n, 3, generator=gi) - 0.5) * torch.tensor([0.02, 0.02, 0.01])
    seg = torch.rand(T, n, generator=gi) < 0.004
    rst = torch.rand(T, n, generator=gi) < 0.001
    act = torch.rand(T, n, generator=gi) < 0.95
    dist = (3.0 - torch.arange(T).float().unsqueeze(1) * 0.004 + torch.rand(T, n, generator=gi)).clamp(min=0.0)

    def run(M, g):
        if g is None:
            torch.manual_seed(1234)
        om = M.ObsModel(n, dt, "cpu", dict(M.OBS), g)
        pose = torch.zeros(n, 3)
        goal = torch.tensor([[1.0, 0.5, 0.3]]).expand(n, -1).clone()
        om.reset_episode(torch.arange(n), pose)
        om.new_segment(torch.arange(n))
        out = []
        for t in range(T):
            pose = pose + vel[t]
            if rst[t].any():
                om.reset_episode(rst[t].nonzero().flatten(), pose[rst[t]])
            if seg[t].any():
                om.new_segment(seg[t].nonzero().flatten())
            out.append(torch.cat([om.step(pose, goal, act[t], dist[t]).clone(), om.bias.clone(), om.locked.float().unsqueeze(1)], dim=1))
        tail = (torch.rand(4, generator=g) if g is not None else torch.rand(4))
        return torch.stack(out), (om.fixes, om.kicks, om.refresh, om.fix_jump_sum), tail

    for label, mk in (("the global RNG (as in training)", lambda: None), ("a generator", lambda: torch.Generator().manual_seed(77))):
        a, ca, ta = run(O, mk())
        b, cb, tb = run(C, mk())
        check(torch.equal(a, b) and ca == cb and torch.equal(ta, tb) and ca[0] > 0 and ca[1] > 0,
              f"the default model == {ref}'s, {label}: e_obs, bias and the fix state bit-identical over {T} steps x {n} envs "
              f"({ca[0]} fixes, {ca[1]} kicks, {ca[2]} refreshes), the RNG stream after it identical")


if __name__ == "__main__":
    for t in (t1_frames, t2_slots_fine, t3_reach, t4_income, t5_draw, t6_gates_critic, t7_obs_model, t8_mirror, t9_surgery,
              t10_timeout_bootstrap, t11_false_exits, t12_robot_model):
        t()
    print()
    if FAILS:
        print(f"{len(FAILS)} FAIL:")
        for f in FAILS:
            print("  " + f)
        sys.exit(1)
    print("ALL PASS")
