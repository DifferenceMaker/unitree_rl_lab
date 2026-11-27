"""bal1 term unit tests (no simulator): mdp/bal1.py hand_point_body_velocity + hand_still_penalty on synthetic rigid-body states.

The REAL mdp/bal1.py is loaded with stubbed isaaclab imports. Checks:
  1. u = v_torso + w_torso x (p_hand - p_torso): a pure translation moves both hand points by v; a pure yaw rate w about the torso moves a
     hand at lever arm r by |w| r (the exam's worked number: 1 deg of yaw at 0.5 m = 8.7 mm); a rotation about an axis THROUGH a hand
     leaves that hand still (u = 0) and moves the other one.
  2. the penalty: 0 at stillness, 1 - exp(-|u| / sigma) per hand (laplace) / 1 - exp(-(|u| / sigma)^2) (gauss), averaged over the two
     hands, bounded [0, 1], NaN -> 0, and the laplace slope at stillness = 1 / sigma (the gauss one ~0).
  3. the proof line prints at tick 240 with the arm split (no command manager -> all "arms still") and the 0.5 s low-pass view.
  4. the TRANSITION BOOST (beta): beta 0 = the plain term bit for bit; with a fake IK command whose targets move, the penalty is
     base x (1 + beta m), m = clip(max |d q* / dt| / 0.3 rad/s, 0, 1); a still target -> m 0; a reset step -> m 0; the commanded speed is
     computed once per env step (the reward and the proof share it); the proof prints the moving-step income share at beta 0 / 3.
Usage (isaacsim conda env or any python with torch): python -I scripts/test_bal1_terms.py   -> "ALL PASS"
"""
import io
import math
import sys
import types
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path.home() / "Projects/robot_projects/repos/unitree_rl_lab-ik"
PKG = REPO / "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/mdp"
FAILS = []


def check(c, msg):
    print(("  ok  " if c else "  FAIL ") + msg)
    if not c:
        FAILS.append(msg)


def load_bal1():
    m = {n: types.ModuleType(n) for n in ("isaaclab", "isaaclab.managers", "isaaclab.envs")}
    m["isaaclab.managers"].SceneEntityCfg = lambda name, **kw: SimpleNamespace(name=name, **kw)
    sys.modules.update(m)
    mod = types.ModuleType("bal1")
    mod.__file__ = str(PKG / "bal1.py")
    exec(compile((PKG / "bal1.py").read_text(), mod.__file__, "exec"), mod.__dict__)
    return mod


class _NoCmd:
    def get_term(self, name):
        raise KeyError(name)


class _Cmd:
    """a fake IK arm command: 14 joint targets the test moves, the robot's measured arm joints"""
    def __init__(self, n):
        self.command = torch.zeros(n, 14)
        self.all_arm_joint_ids = list(range(14))
        self.robot = SimpleNamespace(data=SimpleNamespace(joint_vel=torch.zeros(n, 14), joint_pos=torch.zeros(n, 14)))

    def get_term(self, name):
        assert name == "arm_pose_command"
        return self


def make_env(p_t, v_t, w_t, p_hands):
    """N envs, bodies [torso, left hand, right hand]"""
    n = p_t.shape[0]
    pos = torch.stack([p_t, p_hands[:, 0], p_hands[:, 1]], dim=1)
    lin = torch.zeros_like(pos); lin[:, 0] = v_t
    ang = torch.zeros_like(pos); ang[:, 0] = w_t
    data = SimpleNamespace(body_link_pos_w=pos, body_link_lin_vel_w=lin, body_link_ang_vel_w=ang)
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)}, num_envs=n, device="cpu", step_dt=0.02, common_step_counter=0,
                          command_manager=_NoCmd())
    return env


def main():
    B = load_bal1()
    torso = SimpleNamespace(name="robot", body_ids=[0])
    hands = SimpleNamespace(name="robot", body_ids=[1, 2])
    p_t = torch.tensor([[0.0, 0.0, 1.0]])
    p_h = torch.tensor([[[0.5, 0.2, 1.1], [0.5, -0.2, 1.1]]])
    zero = torch.zeros(1, 3)

    print("1. u = v + w x r")
    u = B.hand_point_body_velocity(make_env(p_t, torch.tensor([[0.01, -0.02, 0.0]]), zero, p_h), torso, hands)
    check(torch.allclose(u, torch.tensor([[[0.01, -0.02, 0.0]] * 2])), f"pure translation: both hands move with v ({u.tolist()})")
    w = math.radians(1.0)                                    # 1 deg/s of yaw, hands 0.5 m ahead (+-0.2 m sideways)
    u = B.hand_point_body_velocity(make_env(p_t, zero, torch.tensor([[0.0, 0.0, w]]), p_h), torso, hands)
    r = math.hypot(0.5, 0.2)
    check(abs(float(torch.linalg.norm(u[0, 0])) - w * r) < 1e-7, f"pure yaw 1 deg/s: |u| = w r = {1e3 * w * r:.2f} mm/s (r {r:.3f} m; at r 0.5 m: {1e3 * w * 0.5:.2f} mm per deg)")
    check(abs(float(u[0, 0, 1]) - w * 0.5) < 1e-7 and abs(float(u[0, 0, 0]) + w * 0.2) < 1e-7, "  direction = z x r (the hand ahead moves sideways)")
    # rotation about a vertical axis through the LEFT hand: v_torso = w x (p_t - p_left)
    wv = torch.tensor([[0.0, 0.0, 0.3]])
    v_t = torch.cross(wv, p_t - p_h[:, 0], dim=-1)
    u = B.hand_point_body_velocity(make_env(p_t, v_t, wv, p_h), torso, hands)
    check(float(torch.linalg.norm(u[0, 0])) < 1e-7 and abs(float(torch.linalg.norm(u[0, 1])) - 0.3 * 0.4) < 1e-6,
          f"rotation about the left hand: left u = 0, right |u| = w x 0.4 m = {float(torch.linalg.norm(u[0, 1])):.3f} m/s")

    print("2. the penalty")
    sig = 0.2
    speeds = torch.tensor([0.0, 0.01, 0.05, 0.12, 0.2, 1.5, float("nan")])
    n = len(speeds)
    p_tn = torch.zeros(n, 3); p_tn[:, 2] = 1.0
    p_hn = p_h.repeat(n, 1, 1)
    v = torch.zeros(n, 3); v[:, 0] = speeds
    out = {}
    for shape in ("laplace", "gauss"):
        env = make_env(p_tn, v, torch.zeros(n, 3), p_hn)
        with redirect_stdout(io.StringIO()):
            out[shape] = B.hand_still_penalty(env, sig, shape, torso_cfg=torso, hand_cfg=hands)
    lap, gau = out["laplace"], out["gauss"]
    check(float(lap[0]) == 0.0 and float(gau[0]) == 0.0, "stillness pays 0 (Law 2: a perfect robot pays nothing)")
    for i, s in enumerate(speeds[:-1].tolist()):
        check(abs(float(lap[i]) - (1 - math.exp(-s / sig))) < 1e-6 and abs(float(gau[i]) - (1 - math.exp(-(s / sig) ** 2))) < 1e-6,
              f"|u| {1e3 * s:6.1f} mm/s: laplace {float(lap[i]):.4f}, gauss {float(gau[i]):.4f}")
    check(bool(((lap >= 0) & (lap <= 1)).all()) and bool(((gau >= 0) & (gau <= 1)).all()), "bounded in [0, 1] (a 1.5 m/s push recovery costs at most |w|)")
    check(float(lap[-1]) == 0.0 and float(gau[-1]) == 0.0, "NaN state -> 0 (nan_to_num; never poisons the return)")
    check(abs(float(lap[1]) / 0.01 - 1 / sig) / (1 / sig) < 0.03 and float(gau[1]) / 0.01 < 0.1 * float(lap[1]) / 0.01,
          f"slope at stillness: laplace {float(lap[1]) / 0.01:.2f} per m/s (1 / sigma = {1 / sig:g}), gauss {float(gau[1]) / 0.01:.3f} (flat)")
    # one hand still, one moving: the mean of the two
    wv = torch.tensor([[0.0, 0.0, 0.3]])
    env = make_env(p_t, torch.cross(wv, p_t - p_h[:, 0], dim=-1), wv, p_h)
    with redirect_stdout(io.StringIO()):
        r1 = float(B.hand_still_penalty(env, sig, "laplace", torso_cfg=torso, hand_cfg=hands)[0])
    check(abs(r1 - 0.5 * (1 - math.exp(-0.12 / sig))) < 1e-6, f"two hands averaged: left 0 + right {1 - math.exp(-0.12 / sig):.4f} -> {r1:.4f}")

    print("3. the proof line")
    env = make_env(p_tn[:6], v[:6], torch.zeros(6, 3), p_hn[:6])
    buf = io.StringIO()
    with redirect_stdout(buf):
        for k in range(0, 245):
            env.common_step_counter = k
            B.hand_still_penalty(env, sig, "laplace", torso_cfg=torso, hand_cfg=hands)
    txt = buf.getvalue()
    check(txt.count("[bal1] hand_still window") == 1 and "arms_still n" in txt and "0.5 s low-pass" in txt and "arm_moving: no samples" in txt,
          "one proof line by tick 240: no command -> every sample 'arms still', the low-pass view printed")
    print("     " + txt.strip().splitlines()[-1][:300])
    print("4. the transition boost")
    n = 4
    p_t4 = torch.zeros(n, 3); p_t4[:, 2] = 1.0
    v4 = torch.zeros(n, 3); v4[:, 0] = 0.1                    # every env: the torso drifts 0.1 m/s -> base = 1 - exp(-0.5) per hand
    env = make_env(p_t4, v4, torch.zeros(n, 3), p_h.repeat(n, 1, 1))
    cmd = _Cmd(n)
    env.command_manager = cmd
    env.episode_length_buf = torch.tensor([50, 50, 50, 1])   # env 3 was just reset
    base = 1 - math.exp(-0.1 / sig)
    with redirect_stdout(io.StringIO()):
        env.common_step_counter = 1
        r0 = B.hand_still_penalty(env, sig, "laplace", 3.0, torso, hands)          # first call: no previous target -> m 0
        cmd.command[0, 3] += 1.2 * 0.02                                            # env 0: one joint at the 1.2 rad/s cap
        cmd.command[1, 5] += 0.15 * 0.02                                           # env 1: 0.15 rad/s -> m 0.5
        cmd.command[3, 0] += 1.0                                                   # env 3: a reset jump of 1 rad
        env.common_step_counter = 2
        r3 = B.hand_still_penalty(env, sig, "laplace", 3.0, torso, hands)
        again = B.hand_still_penalty(env, sig, "laplace", 3.0, torso, hands)       # same step: the cached speed (no second update)
        env.common_step_counter = 3
        rb0 = B.hand_still_penalty(env, sig, "laplace", 0.0, torso, hands)         # beta 0, targets still since the last step
    check(torch.allclose(r0, torch.full((n,), base)), f"first step (no previous target): m 0 -> base {base:.4f} everywhere")
    want = torch.tensor([base * 4.0, base * 2.5, base, base])
    check(torch.allclose(r3, want, atol=1e-6), f"beta 3: travel at the cap -> x4 ({float(r3[0]):.4f}), 0.15 rad/s -> x2.5 ({float(r3[1]):.4f}), "
          f"still -> x1, a reset step -> x1 (the 1 rad jump ignored)")
    check(torch.equal(r3, again), "a second call in the same env step reuses the step's speed (the previous-target buffer moves once per step)")
    check(torch.allclose(rb0, torch.full((n,), base)), "targets still since the last step -> m 0")
    env2 = make_env(p_tn, v, torch.zeros(n_all := len(speeds), 3), p_hn)
    with redirect_stdout(io.StringIO()):
        plain = B.hand_still_penalty(env2, sig, "laplace", 0.0, torso, hands)
    check(torch.equal(plain, lap), "beta 0 == the plain laplace term of section 2, bit for bit")
    env.common_step_counter = 0
    env._bal1_proof = None
    buf = io.StringIO()
    with redirect_stdout(buf):
        for k in range(4, 250):
            env.common_step_counter = k
            cmd.command[0, 3] += 1.2 * 0.02 * (1 if k % 2 else -1)
            B.hand_still_penalty(env, sig, "laplace", 3.0, torso, hands)
    txt = buf.getvalue()
    check("income share of the arm-moving steps: beta 0" in txt and "corr(m, observable arm speed)" in txt, "the proof prints the moving-step income share at beta 0 / 3 and the observability correlations")
    print("     " + txt.strip().splitlines()[-1].split("|| ")[-1][:300])
    print("ALL PASS" if not FAILS else f"FAILED {len(FAILS)}: {FAILS}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
