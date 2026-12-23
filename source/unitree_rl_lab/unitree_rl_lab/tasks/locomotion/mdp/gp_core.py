"""goal-pose walk (line gp, wave gp1, design of 2026-12-22 afternoon + decisions D1-D2 of 2026-12-23): the PURE-TORCH core -- no
isaaclab import, so scripts/test_gp_terms.py runs it without the simulator. mdp/gp.py wraps it into Isaac Lab terms. Design note:
aspired-isaac-lab scripts/queue/gp1/GP_DESIGN.md.

THE TARGET (D1, 2026-12-23): THIS policy brings the TORSO to 1 cm / 1 deg of the goal (true error, after the landing). The observed
box below is only the "stop stepping" edge; the last centimetres inside it are paid by the dense pose income (posture over planted
feet, no step). A torso-offset command on the balance policy is an optional later addition (parked); nothing here depends on it.

THE POSE IS THE TORSO'S. The point is the ARM-BASE POINT: torso_link's (0, 0, 0.42333), the midpoint of the two shoulder-pitch joint
origins (URDF h1_2_comx06_hand790: left / right_shoulder_pitch_joint at (0, +-0.14806, 0.42333) on torso_link); the heading is
torso_link's yaw (= pelvis yaw + torso_joint). Both arm bases ride on torso_link, and so does the head camera (no camera link exists
in the URDF; it sits on the torso, above this point). The point lies on the sagittal axis, so the mirror stays exact. It is computed
from the root pose and the torso joint (torso_pose: rigid kinematics), never from PhysX's link buffers, which are stale for one step
after a reset. Its height (about 1.40 m at a stand) makes it lean-sensitive: 1 deg of whole-body lean moves it about 2.4 cm.

THE ERROR. e = (ex, ey, eyaw): the world goal seen from the torso pose, in the torso's heading frame (x ahead, y left). Two copies:
  e_true  from the true torso pose now: the REWARD and the critic read it.
  e_obs   what the robot will really see (ObsModel): a pose from lat seconds ago, refreshed every `period` seconds and held between,
          plus noise, a slowly varying bias, and steps (the first marker fix, occasional re-fixes). The POLICY, the slots, the gates
          and the reward's velocity command read it.

THE SAME THREE SLOTS (the parent's command columns):   s = min(max(K e_obs, lo), hi),  K = (2, 2, 2) /s.
THE FINE VIEW (15 new policy columns, zero first-layer weights at the warm start):   f = min(max(e_obs / FINE, -1), 1),
FINE = (0.05 m, 0.05 m, 5 deg). Why: at 1 cm the slot reads K e = 0.02 against command inputs the parent learned at 0.1 - 0.5; the
fine view reads 0.2 at 1 cm or 1 deg and 0.6 at 3 cm or 3 deg, and saturates at or just beyond the box's leave edge (5 cm, 4 deg).

THE OBSERVED BOX (the "stop stepping" edge; D2, 2026-12-23), on e_obs: enter below REACH = (3 cm, 2 deg) (the study_gp levers
reach_xy / reach_yaw_deg), leave beyond LEAVE = (5 cm, 4 deg) (explicit edges, not a ratio: the box reads the OBSERVED error, white
noise 1 cm / 1 deg per refresh plus a bias, and a leave edge close to the enter edge throws a robot standing truly 1 cm / 1 deg off
out of the box by noise alone; test 11 measures the false exits). Read by: the reward command's gate only.

THE PRECISION LADDER (the proof's / exam's count, on the TRUE error): the share of landings within (1 cm, 1 deg), (2 cm, 2 deg),
(3 cm, 3 deg).

THE REWARD'S COMMAND c (what the parent's 62 terms read as the commanded velocity): c = s outside the observed box, 0 inside it.
Gated on e_obs, which the policy sees (design law: never gate a reward on a state the policy cannot observe).

THE POSE INCOME (dense, per second; the only terms on e_true, and they are shapes, not gates):
    r_pose = S (w_wide k(e_true; SIG_WIDE) + w_fine k(e_true; SIG_FINE)),   k(e; s) = exp(-(|e_xy| / s_xy)^2 - (eyaw / s_yaw)^2)
SIG_WIDE = (4 cm, 4 deg), SIG_FINE = (2 cm, 2 deg): one degree is priced like one centimetre. S = both feet down x s10's settle weight
(0 -> 1 over 0.375 - 0.75 s after the last real touchdown): proprioceptive. Worked (w_wide 2, w_fine 4), at x cm OR x deg (the other
axis 0): 0 6.00 /s, 1 4.99, 2 3.03, 3 1.56, 4 0.81, 6 0.21.

THE PRICES: gp_steps (per real touchdown while |e_obs_xy| < ZONE = 0.30 m) and the touchdown load (s11's touchdown_speed, mdp/gp.py).

THE SEGMENTS (no timer anywhere the policy or the reward can see): inside the parent's 60 s episode, one goal per segment; a segment
lasts T_nom + U(extra) seconds, T_nom = T0 + d / V_NOM + |dyaw| / W_NOM, drawn with the goal and never observed; then the next goal is
drawn from wherever the robot stands. LEAD segments (a lead goal walked for 1-3 s) end in a goal from wherever the walk is: the
mid-walk (shadow-switch) start. The episode's end is a time-out (bootstrapped by the PPO).
"""
from __future__ import annotations

import math

import torch

# ── the slots, the fine view, the observed box, the ladder ────────────────────────────────────────────────────────────────────────
K_XY, K_YAW = 2.0, 2.0                         # /s: the slots' gains
BOX_LO = (-0.3, -0.3, -0.6)                    # the slots' box: backward / right / clockwise ...
BOX_HI = (0.5, 0.3, 0.6)                       # ... forward 0.5 (the homing cruise and the robot-tested top), left, counter-clockwise
FINE = (0.05, 0.05, math.radians(5.0))         # the fine view's scale: f = clip(e / FINE, +-1): 1 cm and 1 deg both read 0.2
REACH_XY, REACH_YAW_DEG = 0.03, 2.0            # the observed box's ENTER edge, the "stop stepping" edge (decision 2026-12-23)
LEAVE_XY, LEAVE_YAW_DEG = 0.05, 4.0            # the observed box's LEAVE edge (explicit; test 11: the false exits under the noise)
LADDER = ((0.01, 1.0), (0.02, 2.0), (0.03, 3.0))   # (m, deg) the precision rungs on the TRUE torso error (proof, exam)
D_OBS_MAX = 3.0                                # m: the critic's coarse true error is e / 3 (yaw / pi)
OBS_CLIP = 1.5
TORSO_POINT = (0.0, 0.0, 0.42333)              # in torso_link: the shoulder-pitch midpoint (the arm-base point)

# ── the pose income and the prices ────────────────────────────────────────────────────────────────────────────────────────────────
SIG_WIDE = (0.04, math.radians(4.0))           # the wide kernel: 1 cm 0.94, 4 cm 0.37; 1 deg 0.94, 4 deg 0.37
SIG_FINE = (0.02, math.radians(2.0))           # the narrow kernel: 1 cm 0.78, 3 cm 0.11; 1 deg 0.78, 3 deg 0.11
ZONE = 0.30                                    # m (observed): gp_steps counts real touchdowns inside it
S0 = 0.375                                     # s without a real touchdown = "stopped" (the ledger's regimes)
S_LAND = 0.75                                  # s without a real touchdown, both feet down, inside ZONE (true) = LANDED (proof / exam)

# ── the segments ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
T0, V_NOM, W_NOM = 2.0, 0.4, 1.0               # T_nom = T0 + d / V_NOM + |dyaw| / W_NOM (a segment's length only; never observed)
GOAL = dict(d=(0.3, 3.0), bearing=0.6, face_prob=0.5, dyaw=0.3, dyaw_max=0.8,          # main: ahead in a +-34 deg cone
            p_short=0.10, short_d=(0.0, 0.3), short_dyaw=(0.15, 0.6),                    # re-position / turn in place
            p_side=0.15, side_bearing=(0.6, 1.6), side_d=(0.3, 1.2),                     # sideways / diagonal
            p_back=0.10, back_spread=0.4, back_d=(0.3, 0.8),                             # a step back
            extra=(2.0, 4.0))                                                            # s beyond T_nom before the next goal
LEAD = dict(p=0.4, d=(0.8, 4.0), bearing=0.3, dyaw=0.2, t=(1.0, 3.0))                   # mid-walk starts: a lead goal walked for t s

NONE, LEADP, GOALP = 0, 1, 2                   # segment phases (NONE = the parent's hand-over hold after a balance-bank start)

# ── what the robot will really see: the observation model of the goal error ───────────────────────────────────────────────────────
# Every number is a parameter; its source in the comment. "robot 12-22" = the cut-at-lead homing session of 2026-12-22.
OBS = dict(
    on=True,                                   # False = e_obs = e_true (row gp1_clean)
    lat_s=(0.10, 0.40),                        # per segment: localiser 0.36 s late, marker fix 0.2-0.3 s old (robot 12-22); 0.10 = a
                                               # well-extrapolated estimate. The pose is the true one from lat seconds ago.
    period_s=(0.10, 0.20),                     # per segment: the localiser's 5 Hz (robot 12-22); 10 Hz for the markers-only mode (assumed)
    noise_xy=0.01, noise_yaw_deg=1.0,          # white, per refresh, per axis (decision 2026-12-22: "about 1 cm / 1 deg")
    far_xy=0.02, far_yaw_deg=1.5,              # the bias before the marker fix, stationary sd per axis: markers and localiser differ by
                                               # 1-6 cm at rest (robot 12-22); |b| ~ Rayleigh(0.02): median 2.4 cm, p95 4.9 cm. Yaw: assumed
    near_xy=0.005, near_yaw_deg=0.5,           # the bias after the marker fix: NOT MEASURED (placeholder; the markers taken as the truth)
    tau_s=5.0,                                 # the bias's correlation time ("slowly varying"; assumed)
    p_fix=0.8, fix_d=(0.8, 2.0),               # a marker fix comes in this share of segments, at this true distance (assumed); the bias
                                               # jumps far -> near in one tick: "the first marker fix can shift the error by several cm in
                                               # one tick" (robot 12-22)
    kick_rate=0.03, kick_m=(0.02, 0.05), kick_yaw_deg=2.0,   # occasional extra steps (re-fixes), per s; then decay with tau_s (assumed)
)


def wrap_pi(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def yaw_of(q: torch.Tensor) -> torch.Tensor:
    """yaw of (N, 4) wxyz quaternions"""
    return torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    """(N, 3, 3) rotation matrices of (N, 4) wxyz quaternions (normalised here)"""
    q = q / torch.linalg.norm(q, dim=1, keepdim=True).clamp(min=1e-9)
    w, x, y, z = q.unbind(dim=1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], dim=1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], dim=1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dim=1)], dim=1)


def torso_pose(root_pos: torch.Tensor, root_quat: torch.Tensor, q_torso: torch.Tensor, point=TORSO_POINT) -> torch.Tensor:
    """(N, 3) the torso pose (x, y, yaw) in the world: the arm-base point's ground projection and torso_link's heading.
    torso_link = pelvis (the root) rotated about its z axis by the torso joint (URDF: origin 0 0 0, axis 0 0 1)."""
    R = quat_to_mat(root_quat)
    c, s = torch.cos(q_torso), torch.sin(q_torso)
    z, o = torch.zeros_like(c), torch.ones_like(c)
    Rz = torch.stack([torch.stack([c, -s, z], dim=1), torch.stack([s, c, z], dim=1), torch.stack([z, z, o], dim=1)], dim=1)
    Rt = R @ Rz
    p = root_pos + Rt @ torch.tensor(point, dtype=root_pos.dtype, device=root_pos.device)
    return torch.nan_to_num(torch.stack([p[:, 0], p[:, 1], torch.atan2(Rt[:, 1, 0], Rt[:, 0, 0])], dim=1))


def goal_error_b(p_xy: torch.Tensor, yaw: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    """(N, 3) e = (ex, ey, eyaw): the world goal (gx, gy, gyaw) seen from the pose, in its heading frame (x ahead, y left)"""
    d = goal[:, :2] - p_xy
    c, s = torch.cos(yaw), torch.sin(yaw)
    ex = c * d[:, 0] + s * d[:, 1]
    ey = -s * d[:, 0] + c * d[:, 1]
    return torch.nan_to_num(torch.stack([ex, ey, wrap_pi(goal[:, 2] - yaw)], dim=1))


def goal_to_world(p_xy: torch.Tensor, yaw: torch.Tensor, rel: torch.Tensor) -> torch.Tensor:
    """(N, 3) world goal from a goal relative to the pose's heading frame (dx ahead, dy left, dyaw)"""
    c, s = torch.cos(yaw), torch.sin(yaw)
    gx = p_xy[:, 0] + c * rel[:, 0] - s * rel[:, 1]
    gy = p_xy[:, 1] + s * rel[:, 0] + c * rel[:, 1]
    return torch.stack([gx, gy, wrap_pi(yaw + rel[:, 2])], dim=1)


def slots_of(e: torch.Tensor, k_xy: float = K_XY, k_yaw: float = K_YAW, lo=BOX_LO, hi=BOX_HI) -> torch.Tensor:
    """s = min(max(K e, lo), hi) per axis"""
    k = torch.tensor([k_xy, k_xy, k_yaw], device=e.device, dtype=e.dtype)
    return torch.minimum(torch.maximum(e * k, torch.tensor(lo, device=e.device, dtype=e.dtype)), torch.tensor(hi, device=e.device, dtype=e.dtype))


def fine_of(e: torch.Tensor, scale=FINE) -> torch.Tensor:
    """f = min(max(e / FINE, -1), 1) per axis: the fine view"""
    return (e / torch.tensor(scale, device=e.device, dtype=e.dtype)).clamp(-1.0, 1.0)


def reach_box(reach_xy: float = REACH_XY, reach_yaw_deg: float = REACH_YAW_DEG, leave_xy: float = LEAVE_XY,
              leave_yaw_deg: float = LEAVE_YAW_DEG) -> tuple:
    """(enter xy, enter yaw rad, leave xy, leave yaw rad) of the observed box: two explicit edges, the leave edge strictly outside"""
    assert leave_xy > reach_xy and leave_yaw_deg > reach_yaw_deg, \
        f"[gp] the leave edge ({leave_xy} m, {leave_yaw_deg} deg) must lie beyond the enter edge ({reach_xy} m, {reach_yaw_deg} deg)"
    return reach_xy, math.radians(reach_yaw_deg), leave_xy, math.radians(leave_yaw_deg)


def inside(e: torch.Tensor, prev: torch.Tensor, box: tuple) -> torch.Tensor:
    """the box with hysteresis: enter at |e_xy| < box[0] and |eyaw| < box[1], leave beyond box[2] or box[3]"""
    dxy, dyaw = torch.linalg.norm(e[:, :2], dim=1), e[:, 2].abs()
    return ((dxy < box[0]) & (dyaw < box[1])) | (prev & (dxy < box[2]) & (dyaw < box[3]))


def within(e: torch.Tensor, xy: float, yaw_deg: float) -> torch.Tensor:
    """the exam's / proof's test on the TRUE error: |e_xy| <= xy and |eyaw| <= yaw_deg"""
    return (torch.linalg.norm(e[:, :2], dim=1) <= xy) & (e[:, 2].abs() <= math.radians(yaw_deg))


def ladder_within(e: torch.Tensor, ladder=LADDER) -> torch.Tensor:
    """(N, len(ladder)) bool: the TRUE error within each rung (xy m, yaw deg) of the precision ladder"""
    return torch.stack([within(e, xy, yd) for xy, yd in ladder], dim=1)


def reward_command(slots: torch.Tensor, at_goal: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    """c: the slots outside the observed box of an active segment, zero inside it and without a goal"""
    return torch.where((active & ~at_goal).unsqueeze(1), slots, torch.zeros_like(slots))


def nominal_s(rel: torch.Tensor, t0: float = T0, v_nom: float = V_NOM, w_nom: float = W_NOM) -> torch.Tensor:
    """T_nom = t0 + d / v_nom + |dyaw| / w_nom (s): the segment's length before the extra; never observed, never in a reward"""
    return t0 + torch.linalg.norm(rel[:, :2], dim=1) / v_nom + rel[:, 2].abs() / w_nom


def pose_kernel(e: torch.Tensor, sig_xy: float, sig_yaw: float) -> torch.Tensor:
    """k = exp(-(|e_xy| / sig_xy)^2 - (eyaw / sig_yaw)^2)"""
    q = (e[:, :2] ** 2).sum(dim=1) / sig_xy ** 2 + e[:, 2] ** 2 / sig_yaw ** 2
    return torch.exp(-torch.nan_to_num(q, nan=1e6).clamp(max=60.0))


def standing(down: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """S = both feet down x the settle weight (s10's stance clock): 0 while stepping, 1 after 0.75 s without a real touchdown"""
    return down.to(w.dtype) * w


def pose_rate(e_true: torch.Tensor, S: torch.Tensor, active: torch.Tensor, sig_xy: float, sig_yaw: float) -> torch.Tensor:
    """S k(e_true; sig) in an active segment (per second): one of the two pose-income terms"""
    return pose_kernel(e_true, sig_xy, sig_yaw) * S * active.to(e_true.dtype)


def steps_rate(touchdowns: torch.Tensor, e_obs: torch.Tensor, zone: float = ZONE) -> torch.Tensor:
    """gp_steps' count: real touchdowns this env step while the OBSERVED distance is inside `zone` (the policy reads e_obs; without a
    goal e_obs = 0, so the hand-over hold is inside too: no hidden gate). The caller divides by dt (one-shot)."""
    return touchdowns.to(e_obs.dtype) * (torch.linalg.norm(e_obs[:, :2], dim=1) < zone).to(e_obs.dtype)


def critic_extra(e_true: torch.Tensor, active: torch.Tensor, lead: torch.Tensor, scale=FINE) -> torch.Tensor:
    """(N, 8) the critic's privileged inputs (no time): the TRUE error coarse (ex / 3, ey / 3, eyaw / pi) and fine (clip(e / FINE, +-1)),
    lead (the goal is a lead goal), goal (a segment is active)"""
    a = active.to(e_true.dtype)
    e = e_true * a.unsqueeze(1)
    coarse = torch.stack([e[:, 0] / D_OBS_MAX, e[:, 1] / D_OBS_MAX, e[:, 2] / math.pi], dim=1)
    x = torch.cat([coarse, fine_of(e, scale), lead.to(e.dtype).unsqueeze(1), a.unsqueeze(1)], dim=1)
    return torch.nan_to_num(x).clamp(-OBS_CLIP, OBS_CLIP)


# ── the goal draw ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def _u(n, lo, hi, g, dev):
    return lo + (hi - lo) * torch.rand(n, generator=g, device=dev)


def sample_goals(n: int, g: torch.Generator | None = None, device="cpu", cfg: dict = GOAL) -> tuple[torch.Tensor, torch.Tensor]:
    """(n, 3) goals relative to the start pose (dx ahead, dy left, dyaw) + (n,) kind 0 main / 1 short / 2 side / 3 back.
    main: d ~ U(0.3, 3.0), bearing ~ U(+-0.6); the final heading faces the bearing with face_prob, plus U(+-dyaw), clipped +-dyaw_max.
    short: d ~ U(0, 0.3) any bearing, |dyaw| ~ U(0.15, 0.6). side: |bearing| ~ U(0.6, 1.6), d ~ U(0.3, 1.2). back: bearing pi +- 0.4."""
    dev = torch.device(device)
    r = torch.rand(n, generator=g, device=dev)
    kind = torch.zeros(n, dtype=torch.long, device=dev)
    p1, p2, p3 = cfg["p_short"], cfg["p_short"] + cfg["p_side"], cfg["p_short"] + cfg["p_side"] + cfg["p_back"]
    kind[r < p1] = 1
    kind[(r >= p1) & (r < p2)] = 2
    kind[(r >= p2) & (r < p3)] = 3
    sgn = torch.where(torch.rand(n, generator=g, device=dev) < 0.5, -1.0, 1.0)
    d = _u(n, *cfg["d"], g, dev)
    b = _u(n, -cfg["bearing"], cfg["bearing"], g, dev)
    face = (torch.rand(n, generator=g, device=dev) < cfg["face_prob"]).float()
    dyaw = face * b + _u(n, -cfg["dyaw"], cfg["dyaw"], g, dev)
    ds, bs = _u(n, *cfg["short_d"], g, dev), _u(n, -math.pi, math.pi, g, dev)
    ys = sgn * _u(n, *cfg["short_dyaw"], g, dev)
    dsd, bsd = _u(n, *cfg["side_d"], g, dev), sgn * _u(n, *cfg["side_bearing"], g, dev)
    db, bb = _u(n, *cfg["back_d"], g, dev), math.pi + _u(n, -cfg["back_spread"], cfg["back_spread"], g, dev)
    ysd = _u(n, -cfg["dyaw"], cfg["dyaw"], g, dev)
    d = torch.where(kind == 1, ds, torch.where(kind == 2, dsd, torch.where(kind == 3, db, d)))
    b = torch.where(kind == 1, bs, torch.where(kind == 2, bsd, torch.where(kind == 3, bb, b)))
    dyaw = torch.where(kind == 1, ys, torch.where(kind >= 2, ysd, dyaw)).clamp(-cfg["dyaw_max"], cfg["dyaw_max"])
    return torch.stack([d * torch.cos(b), d * torch.sin(b), dyaw], dim=1), kind


def sample_lead(n: int, g: torch.Generator | None = None, device="cpu", cfg: dict = LEAD) -> tuple[torch.Tensor, torch.Tensor]:
    """(n, 3) lead goals relative to the start pose (ahead, d ~ U(0.8, 4.0), bearing U(+-0.3), facing it +- 0.2) + (n,) lead time
    t ~ U(1, 3) s after which the real goal replaces it"""
    dev = torch.device(device)
    d = _u(n, *cfg["d"], g, dev)
    b = _u(n, -cfg["bearing"], cfg["bearing"], g, dev)
    dyaw = b + _u(n, -cfg["dyaw"], cfg["dyaw"], g, dev)
    return torch.stack([d * torch.cos(b), d * torch.sin(b), dyaw], dim=1), _u(n, *cfg["t"], g, dev)


# ── the observation model ─────────────────────────────────────────────────────────────────────────────────────────────────────────
class ObsModel:
    """e_obs, per env (module doc, OBS). Each env step: push the true torso pose into a ring of the last lat_max seconds; move the bias
    (an Ornstein-Uhlenbeck process: b <- b exp(-dt / tau) + sd sqrt(1 - exp(-2 dt / tau)) n, sd = far or near), add the kicks, switch the
    bias far -> near at the marker fix; every `period` (per env, per segment) refresh e_obs from the pose lat seconds ago plus the bias
    plus white noise, and hold it until the next refresh. A new segment draws lat, period, the fix distance, a far bias, and refreshes at
    once (the first message of a new goal). The world-frame bias (bx, by, byaw) offsets the MEASURED pose, as a localiser's map error does:
    its yaw part turns the far goal's error sideways (1.5 deg at 3 m = 8 cm)."""

    def __init__(self, n: int, dt: float, device, cfg: dict = OBS, g: torch.Generator | None = None):
        self.n, self.dt, self.dev, self.g = n, float(dt), torch.device(device), g
        self.cfg = dict(cfg)
        c = self.cfg
        self.L = int(math.ceil(float(c["lat_s"][1]) / self.dt)) + 1
        self.ring = torch.zeros(n, self.L, 3, device=self.dev)
        self.ptr = 0
        z = lambda *s: torch.zeros(*s, device=self.dev)                                    # noqa: E731
        self.lat_k = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.per_k = torch.ones(n, dtype=torch.long, device=self.dev)
        self.ctr = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.bias, self.e_obs, self.fix_d = z(n, 3), z(n, 3), z(n)
        self.src = z(n, 3)                                                                 # the true pose behind the held e_obs (proof)
        self.locked = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.will_fix = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.fixes = 0                                                                     # proof: marker fixes (+ their summed |jump|),
        self.fix_jump_sum = 0.0                                                            # kicks, refreshes
        self.kicks = 0
        self.refresh = 0

    def _sd(self, near: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        far = torch.tensor([c["far_xy"], c["far_xy"], math.radians(c["far_yaw_deg"])], device=self.dev)
        nr = torch.tensor([c["near_xy"], c["near_xy"], math.radians(c["near_yaw_deg"])], device=self.dev)
        return torch.where(near.unsqueeze(1), nr, far)

    def _randn(self, *s):
        return torch.randn(*s, generator=self.g, device=self.dev)

    def _rand(self, *s):
        return torch.rand(*s, generator=self.g, device=self.dev)

    def reset_episode(self, ids: torch.Tensor, pose_now: torch.Tensor) -> None:
        """an episode reset: the ring forgets the previous episode (filled with the pose now)"""
        self.ring[ids] = pose_now.unsqueeze(1).expand(-1, self.L, -1)

    def new_segment(self, ids: torch.Tensor) -> None:
        """a new goal: lat, period, the fix distance and a far bias drawn; e_obs refreshed at the next step"""
        if ids.numel() == 0:
            return
        c, k = self.cfg, int(ids.numel())
        lo, hi = c["lat_s"]
        self.lat_k[ids] = torch.round((lo + (hi - lo) * self._rand(k)) / self.dt).long().clamp(0, self.L - 1)
        lo, hi = c["period_s"]
        self.per_k[ids] = torch.round((lo + (hi - lo) * self._rand(k)) / self.dt).long().clamp(min=1)
        self.ctr[ids] = 0
        self.locked[ids] = False
        self.will_fix[ids] = self._rand(k) < float(c["p_fix"])
        lo, hi = c["fix_d"]
        self.fix_d[ids] = lo + (hi - lo) * self._rand(k)
        self.bias[ids] = self._randn(k, 3) * self._sd(torch.zeros(k, dtype=torch.bool, device=self.dev))

    def step(self, pose_now: torch.Tensor, goal: torch.Tensor, active: torch.Tensor, d_true: torch.Tensor) -> torch.Tensor:
        """one env step; returns e_obs (N, 3), 0 where no segment is active"""
        c = self.cfg
        self.ptr = (self.ptr + 1) % self.L
        self.ring[:, self.ptr] = pose_now
        if not c["on"]:
            self.src = pose_now.clone()
            self.bias.zero_()
            e = goal_error_b(pose_now[:, :2], pose_now[:, 2], goal)
            self.e_obs = torch.where(active.unsqueeze(1), e, torch.zeros_like(e))
            return self.e_obs
        a = math.exp(-self.dt / float(c["tau_s"]))
        self.bias = self.bias * a + self._sd(self.locked) * math.sqrt(1.0 - a * a) * self._randn(self.n, 3)
        kick = active & (self._rand(self.n) < float(c["kick_rate"]) * self.dt)
        if kick.any():
            k = int(kick.sum())
            lo, hi = c["kick_m"]
            m, th = lo + (hi - lo) * self._rand(k), 2 * math.pi * self._rand(k)
            kv = torch.stack([m * torch.cos(th), m * torch.sin(th), math.radians(c["kick_yaw_deg"]) * (2 * self._rand(k) - 1)], dim=1)
            self.bias[kick] += kv
            self.kicks += k
        fix = active & ~self.locked & self.will_fix & (d_true < self.fix_d)
        if fix.any():
            k = int(fix.sum())
            b0 = self.bias[fix].clone()
            self.bias[fix] = self._randn(k, 3) * self._sd(torch.ones(k, dtype=torch.bool, device=self.dev))
            self.fix_jump_sum += float(torch.linalg.norm(self.bias[fix, :2] - b0[:, :2], dim=1).sum())
            self.locked |= fix
            self.fixes += k
        self.ctr -= 1
        upd = self.ctr <= 0
        if upd.any():
            ids = upd.nonzero().flatten()
            old = self.ptr - self.lat_k[ids]
            past = self.ring[ids, old % self.L]
            sd = torch.tensor([c["noise_xy"], c["noise_xy"], math.radians(c["noise_yaw_deg"])], device=self.dev)
            meas = past + self.bias[ids] + sd * self._randn(int(ids.numel()), 3)
            self.src[ids] = past
            self.e_obs[ids] = goal_error_b(meas[:, :2], meas[:, 2], goal[ids])
            self.ctr[ids] = self.per_k[ids]
            self.refresh += int(ids.numel())
        self.e_obs = torch.where(active.unsqueeze(1), self.e_obs, torch.zeros_like(self.e_obs))
        return self.e_obs
