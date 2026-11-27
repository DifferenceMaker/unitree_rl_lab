"""bal1 term (2026-11-27): study bal1 on p16c_sw_enc01 @81275 -- the training twin of the balance exam's hand-point stillness.

Operator 2026-11-26: "i want the torso to be PERFECTLY still while the arms move ... Perfectly still is 10/10 ... I want to be really
brutal". The balance exam (unitree_mujoco results/BALANCE_EXAM_SPEC.md) scores the distance the body carries the commanded hand point,

    d(t) = | T(t) h(t) - T(t0) h(t) |        T = the torso_link pose in the world, h = the wrist point in the torso frame, t0 = motion start

Its time derivative with h held is the velocity of a point RIGIDLY attached to the torso at the hand:

    u = v_torso + w_torso x (p_hand - p_torso)       (world frame; d over a motion <= the integral of |u| dt)

hand_still_penalty prices u, not d (aspired-isaac-lab scripts/study/BAL1_DESIGN.md section 3 has the derivation):
  * RATE, not displacement (RL Bible rule 32 / never-gate-a-reward-on-unobservable-state): a displacement since the arm command's
    resample needs the torso pose AT the resample, which no observation carries -> identical observations, different rewards = noise
    (p14_recovery_gate collapsed on exactly that). u is a function of the current state; the payoff lands on the step the torso moves
    (rule 7: GAE sees ~0.48 s, a 3 s hold would credit motion long after its cause).
  * A BOUNDED, SATURATING kernel, not L2 (rule 31 + p14_recovery_attract "shape beats timing"): the parent's torso velocity prices are
    paid mostly in push recoveries (pushes up to 1.5 m/s + 50 N sustained; torso_ang_vel pays -0.73 /s = E|w|^2 0.36 rad^2/s^2), so an
    L2 hand-point price large enough to matter at the exam's mm/s would charge every push recovery ~100x more and teach stiffness
    against pushes. The kernel caps a push at |w| per second and puts its slope where the exam reads.
  * The PENALTY form p = 1 - k (Law 2: a perfectly still torso pays 0 -> a constraint, not a cost); bounded [0, 1] (float32 saturates at 1), NaN -> 0.
  * shape "laplace" (default): k = exp(-|u| / sigma), slope 1 / sigma AT stillness (s5 torso_pitch_bonus's shape, operator 2026-11-20
    "It can be what works the best"): it keeps pulling at the slow creep (mm/s) the exam's log scale rewards. "gauss": k =
    exp(-(|u| / sigma)^2), flat at stillness (offered for the A/B, not the default).
  The two wrist points are averaged: p in [0, 1], so the weight is the price per second at full saturation (both hands).

The term prints a proof line (JOB_VALIDITY 13; Rule 31's measurement): |u| percentiles, the share in the push regime (> 0.3 m/s), the
L2 mean E|u|^2 (what an L2 form would read), the mean penalty and the earned fraction E[k] per candidate sigma, split by arm moving
(the COMMANDED arm targets move faster than 0.05 rad/s) / arms still, and the
0.5 s low-pass view |mean u over 25 steps| beside the per-step |u| (the share of |u| that is per-step jitter, i.e. exploration noise) -- every 10 iterations for the first 10 lines, then every 100. Reads state only.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["hand_point_body_velocity", "hand_still_penalty", "BAL1_HANDS", "HAND_SHAPES"]

BAL1_HANDS = ("left_wrist_yaw_link", "right_wrist_yaw_link")     # the IK command's end effectors = the exam's hand point
HAND_SHAPES = ("laplace", "gauss")
CMD_NAME = "arm_pose_command"                                    # the IK arm command (its joint targets = the policy's arm obs)
ARM_MOVING = 0.05                                                 # rad/s: the COMMANDED arm moves (max |d target / dt|) -> "arm moving"
PUSH_REGIME = 0.3                                                 # m/s: |u| above this = a push recovery (the proof's tail share)
SIGMA_PROBE = (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)       # m/s: the earned fraction E[k] the proof prints per candidate
U_BINS = (0.0, 3.0, 0.002)                                        # m/s histogram (lo, hi, bin width) for the percentiles
WINDOW = 25                                                       # steps (0.5 s): the proof's low-pass view, |mean of u over the window|
                                                                  # = the hand point's displacement over 0.5 s / 0.5 s (what d integrates);
                                                                  # the per-step jitter of the exploration noise averages out of it
PROOF_FAST, PROOF_FAST_N, PROOF_EVERY = 240, 10, 2400             # env steps (24 per PPO iteration)


def hand_point_body_velocity(env: "ManagerBasedRLEnv", torso_cfg: SceneEntityCfg, hand_cfg: SceneEntityCfg) -> torch.Tensor:
    """(N, H, 3) world-frame velocity of the torso-fixed point at each hand: u = v_torso + w_torso x (p_hand - p_torso). Link-frame
    quantities throughout (body_link_*: the link origin's velocity pairs with the link origin's position; the CoM velocity would not)."""
    a = env.scene[torso_cfg.name]
    t = torso_cfg.body_ids[0] if isinstance(torso_cfg.body_ids, (list, tuple)) else torso_cfg.body_ids
    p_t = a.data.body_link_pos_w[:, t]                            # (N, 3)
    v_t = a.data.body_link_lin_vel_w[:, t]
    w_t = a.data.body_link_ang_vel_w[:, t]
    r = a.data.body_link_pos_w[:, hand_cfg.body_ids] - p_t.unsqueeze(1)    # (N, H, 3) lever arm torso -> hand
    return v_t.unsqueeze(1) + torch.cross(w_t.unsqueeze(1).expand_as(r), r, dim=-1)


def hand_still_penalty(env: "ManagerBasedRLEnv", sigma: float, shape: str = "laplace",
                       torso_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="torso_link"),
                       hand_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=list(BAL1_HANDS), preserve_order=True)) -> torch.Tensor:
    """mean over the two hands of 1 - k(|u| / sigma), k = exp(-x) ("laplace") or exp(-x^2) ("gauss"); in [0, 1], 0 = the torso does not
    move the hand point. NEGATIVE weight. UNGATED (always on, always visible: no push / command timing)."""
    assert shape in HAND_SHAPES, f"[bal1] hand_still_penalty shape {shape!r} not in {HAND_SHAPES}"
    assert float(sigma) > 0.0, f"[bal1] hand_still_penalty sigma > 0 (m/s), got {sigma}"
    u = hand_point_body_velocity(env, torso_cfg, hand_cfg)
    s = torch.linalg.norm(u, dim=-1)                                                   # (N, H) m/s
    x = s / float(sigma)
    k = torch.exp(-x) if shape == "laplace" else torch.exp(-torch.square(x))
    r = torch.nan_to_num((1.0 - k).mean(dim=1), nan=0.0)
    _hand_still_proof(env, u, s, r, float(sigma), shape)
    return r


# ── proof line ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def _proof_state(env) -> dict:
    st = getattr(env, "_bal1_proof", None)
    if st is None:
        st = env._bal1_proof = {"n_lines": 0, "next": None, "acc": {}}
    return st


def _proof_due(st: dict, step: int) -> bool:
    if st["next"] is None:
        st["next"] = step + PROOF_FAST
    if step < st["next"]:
        return False
    st["n_lines"] += 1
    st["next"] = step + (PROOF_FAST if st["n_lines"] < PROOF_FAST_N else PROOF_EVERY)
    return True


def _acc(st: dict, name: str, value: torch.Tensor) -> None:
    a = st["acc"]
    a[name] = a[name] + value if name in a else value.clone()


def _hist(x: torch.Tensor, bins: tuple, w: torch.Tensor) -> torch.Tensor:
    lo, hi, bw = bins
    nb = int(round((hi - lo) / bw))
    idx = ((x - lo) / bw).floor().clamp(0, nb - 1).long()
    return torch.bincount(idx, weights=w, minlength=nb)


def _pct(h: torch.Tensor, bins: tuple, qs=(0.5, 0.9, 0.99)) -> list:
    lo, _, bw = bins
    n = float(h.sum())
    if n <= 0:
        return [float("nan")] * len(qs)
    c = torch.cumsum(h, 0) / n
    return [lo + bw * (int(torch.searchsorted(c, torch.tensor(q, dtype=c.dtype, device=c.device))) + 0.5) for q in qs]


def _arm_cmd_moving(env) -> torch.Tensor:
    """(N,) bool: the commanded arm joint targets moved faster than ARM_MOVING since the previous step (all False without the command)"""
    try:
        q = env.command_manager.get_term(CMD_NAME).command
    except Exception:   # noqa: BLE001 -- a task without the IK command: no split
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    prev = getattr(env, "_bal1_prev_cmd", None)
    env._bal1_prev_cmd = q.clone()
    if prev is None or prev.shape != q.shape:
        return torch.zeros(q.shape[0], dtype=torch.bool, device=q.device)
    return (torch.abs(q - prev).amax(dim=1) / float(env.step_dt)) > ARM_MOVING


def _lowpass(env, u: torch.Tensor) -> torch.Tensor:
    """(N, H) |mean of u over the last WINDOW steps| (a ring buffer on the env; the first WINDOW - 1 steps average what exists)"""
    buf = getattr(env, "_bal1_ubuf", None)
    if buf is None or buf.shape[1:] != u.shape:
        buf = env._bal1_ubuf = torch.zeros((WINDOW,) + tuple(u.shape), device=u.device, dtype=u.dtype)
        env._bal1_ubuf_i = 0
    buf[env._bal1_ubuf_i % WINDOW] = torch.nan_to_num(u, nan=0.0)
    env._bal1_ubuf_i += 1
    k = min(env._bal1_ubuf_i, WINDOW)
    return torch.linalg.norm(buf.sum(dim=0) / k, dim=-1)


def _hand_still_proof(env, u, s, r, sigma, shape):
    st = _proof_state(env)
    moving = _arm_cmd_moving(env)
    lp64 = _lowpass(env, u).to(torch.float64)                                  # (N, H) the 0.5 s view
    s64 = torch.nan_to_num(s, nan=0.0).to(torch.float64)                       # (N, H)
    probe = torch.tensor(SIGMA_PROBE, dtype=torch.float64, device=s64.device)
    xs = s64.unsqueeze(-1) / probe                                             # (N, H, P)
    lap, gau = torch.exp(-xs).mean(dim=1), torch.exp(-torch.square(xs)).mean(dim=1)   # (N, P) per env, hands averaged
    for tag, m in (("arm_moving", moving), ("arms_still", ~moving)):
        w = m.to(torch.float64)
        wh = w.unsqueeze(1).expand_as(s64)
        _acc(st, f"{tag}_n", w.sum())
        _acc(st, f"{tag}_r", (r.to(torch.float64) * w).sum())
        _acc(st, f"{tag}_s1", (s64 * wh).sum())
        _acc(st, f"{tag}_s2", (s64 * s64 * wh).sum())
        _acc(st, f"{tag}_push", ((s64 > PUSH_REGIME).to(torch.float64) * wh).sum())
        _acc(st, f"{tag}_h", _hist(s64.reshape(-1), U_BINS, wh.reshape(-1)))
        _acc(st, f"{tag}_lp1", (lp64 * wh).sum())
        _acc(st, f"{tag}_lph", _hist(lp64.reshape(-1), U_BINS, wh.reshape(-1)))
        _acc(st, f"{tag}_lap", (lap * w.unsqueeze(1)).sum(dim=0))
        _acc(st, f"{tag}_gau", (gau * w.unsqueeze(1)).sum(dim=0))
    if not _proof_due(st, int(env.common_step_counter)):
        return
    a, parts = st["acc"], []
    for tag in ("arm_moving", "arms_still"):
        n = float(a[f"{tag}_n"])
        if n <= 0:
            parts.append(f"{tag}: no samples")
            continue
        p50, p90, p99 = _pct(a[f"{tag}_h"], U_BINS)
        l50, l90, l99 = _pct(a[f"{tag}_lph"], U_BINS)
        fl, fg = (a[f"{tag}_lap"] / n).tolist(), (a[f"{tag}_gau"] / n).tolist()
        parts.append(f"{tag} n {int(n)}: |u| mean {1e3 * float(a[f'{tag}_s1']) / (2 * n):.1f} p50/90/99 {1e3 * p50:.1f}/{1e3 * p90:.1f}/"
                     f"{1e3 * p99:.1f} mm/s (0.5 s low-pass: mean {1e3 * float(a[f'{tag}_lp1']) / (2 * n):.1f} p50/90/99 {1e3 * l50:.1f}/{1e3 * l90:.1f}/{1e3 * l99:.1f}), > {PUSH_REGIME:g} m/s {100.0 * float(a[f'{tag}_push']) / (2 * n):.2f} %, E|u|^2 "
                     f"{float(a[f'{tag}_s2']) / (2 * n):.5f}, penalty mean {float(a[f'{tag}_r']) / n:.3f} ({shape}, sigma {1e3 * sigma:g} mm/s); "
                     f"earned E[k] laplace " + " ".join(f"{1e3 * p:g}:{f:.2f}" for p, f in zip(SIGMA_PROBE, fl))
                     + "; gauss " + " ".join(f"{1e3 * p:g}:{f:.2f}" for p, f in zip(SIGMA_PROBE, fg)))
    tot = sum(float(a[f"{t}_n"]) for t in ("arm_moving", "arms_still"))
    mov = 100.0 * float(a["arm_moving_n"]) / max(tot, 1.0)
    print(f"[bal1] hand_still window to tick {int(env.common_step_counter)} (arm moving {mov:.1f} % of {int(tot)}): " + " | ".join(parts), flush=True)
    st["acc"] = {}
