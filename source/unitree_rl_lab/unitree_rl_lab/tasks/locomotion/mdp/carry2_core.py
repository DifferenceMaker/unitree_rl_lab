"""carry2_core (wave carry2, 2026-12-23, smoked locally, not enqueued): the pure-torch half of the carry2 walk -- the walk that HOLDS THE ARM POSE
IT WAS HANDED. No isaaclab import (scripts/test_carry2_terms.py loads this file by path and runs it on the CPU). The Isaac Lab side:
mdp/carry2.py; the gene: robots/h1_2/carry2_env_cfg.py; the design: aspired-isaac-lab scripts/queue/carry2/CARRY2_DESIGN.md.

THE USE (decided 2026-12-23): the object is picked up under the BALANCE policy (arms driven by the IK solver), then the stack switches
(shadow hand-over) to this whole-body walk, which keeps the arms where they were handed -- in front of the body, or down at the side like
a grocery bag, symmetric or not, loaded on both hands, one hand or none.

WHAT LIVES HERE
  arm_fk / arm_points       the H1-2 arm chain from the URDF (h1_2_comx06_hand790.urdf, both sides, the hand lumped into wrist_yaw_link),
                            all in the TORSO frame (torso_link; the torso joint sits at the pelvis origin)
  arm_statics               the holding torque of the arm's own links a_j and the payload lever b_j(r) = b0_j + r b1_j per joint:
                                tau_j(m) = a_j + m b_j(r),   tau of a point mass m at c about joint j = m g z_j . ((c - o_j) x e_z)
  feasible_mass / capacity  the largest load per hand with |a_j + b_j m| <= eta L_j at every arm joint (L = the URDF effort limit), capped
                            at M_ABS. Horizontal forearm, payload 0.10 m past the wrist yaw joint, eta 1: (18 - 5.8) / (9.81 x 0.326) = 3.8 kg
                            (the carry1 number); at eta 0.9: (16.2 - 5.8) / 3.20 = 3.25 kg.
  body_clearance            the arm (spheres on three capsules + the thumb) against the torso / pelvis boxes and the leg capsules over a leg
                            sweep (hip pitch, hip roll, knee, torso yaw): the model gap >= CLEAR_TORSO / CLEAR_LOWER (the "arms never hit" rule, 2026-11-16)
  build_hold_bank           a bank of VALID hold poses for both arms (families FRONT / SIDE / NOMINAL / BANK, symmetric or independent),
                            built once at the first reset; a reset draws an index
  hold_features / hold_error / hold_kernel   the policy's absolute hold inputs (the grip point of each hand in the torso frame, as three
                            (left, right) pairs: x, out, z), the hold error e_h = |grip(q) - grip(q_hold)| and the income kernel
                            exp(-(e / sigma)^2): 1 cm -> 0.895, 3 cm -> 0.368
  window_velocity / GripRing / still_cost   the grip point's velocity in the torso frame over the last STILL_WINDOW = 4 policy steps,
                            v_h = (g_h(q_t) - g_h(q_{t-4})) / (4 dt), and the sway cost sum_h |v_h|^2 (added 2026-12-23 after the carry1
                            box video: the box bobbed 11 .. 19 mm (half p95-p5) at the stride frequency, 1.4 Hz, and 75 .. 97 % of it was
                            the arm swinging against the torso, not the body bobbing). An elbow at 0.5 rad/s with a horizontal forearm:
                            |v| = 0.5 x 0.346 = 0.173 m/s -> 0.030 m^2/s^2 -> 0.30 per second at W_STILL 10. grip_velocity = J(q) qd, the
                            instantaneous form, is the reference the window is tested against (it is NOT the cost: the Isaac wrist chatter
                            sits in qd, see STILL_WINDOW)
  draw_load_mask           exactly-zero hands: one hand with p_one, both with p_none (never both at the load group's high edge)
  HoldLog                   the proof-line accumulator
  make_adr_state_hold       the ADR state with PER-GROUP width caps and the HOLD GATE: a high-edge episode of the load group passes only if
                            it also held (episode mean of the worst loaded hand's grip error <= tol)

Conventions. Arm joint order ARM_JOINTS per side; q (..., 7) is a side's actual joint values. The "left convention" of a pose: the left arm
as is, the right arm times MIRROR_SIGN (pitch +1, roll -1, yaw -1), so one sampler serves both arms. All lengths m, angles rad, masses kg.
"""
from __future__ import annotations

import math

import torch

# ── the URDF (read 2026-12-23 by logs/carry2_scaffold_2026-12-23/chain_dump.py; the test re-reads the file and compares) ───────────────
URDF_NAME = "h1_2_comx06_hand790.urdf"
URDF_MD5 = "9cb078468f5030480fff8eea40c525d4"
SIDES = ("left", "right")
ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "elbow_roll", "wrist_pitch", "wrist_yaw")
MIRROR_SIGN = (1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0)          # = mdp/symmetry.py _joint_sign: pitch +1, roll / yaw -1
G = 9.81
_X, _Y, _Z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
# per joint: (origin xyz in the parent link, origin rpy, axis, (lower, upper), effort Nm, CHILD link mass kg, child CoM in the child frame)
# wrist_yaw's child = wrist_yaw_link + the whole Inspire hand subtree at finger angles 0 (0.124 + 0.790 kg): what PhysX merges / carries
CHAIN = {
    "left": (
        ((0.0, 0.14806, 0.42333), (0.2618, 0.0, 0.0), _Y, (-3.14, 1.57), 40.0, 1.327, (0.003053, 0.06042, -0.0059)),
        ((0.0342, 0.061999, -0.0060011), (-0.2618, 0.0, 0.0), _X, (-0.38, 3.4), 40.0, 1.393, (-0.030932, -1e-06, -0.10609)),
        ((-0.0342, 0.0, -0.1456), (0.0, 0.0, 0.0), _Z, (-2.66, 3.01), 18.0, 1.505, (0.004583, 0.001128, -0.001128)),
        ((0.006, 0.0329, -0.182), (0.0, 0.0, 0.0), _Y, (-0.95, 3.18), 18.0, 0.691, (0.077092, -0.028751, -0.009714)),
        ((0.121, -0.0329, -0.011), (0.0, 0.0, 0.0), _X, (-3.01, 2.75), 19.0, 0.683, (0.035281, -0.00232, 0.000337)),
        ((0.085, 0.0, 0.0), (0.0, 0.0, 0.0), _Y, (-0.47, 0.47), 19.0, 0.484, (0.020395, 3.6e-05, -0.002973)),
        ((0.02, 0.0, 0.0), (0.0, 0.0, 0.0), _Z, (-1.27, 1.27), 19.0, 0.914, (0.124879, -0.003257, 0.003295)),
    ),
    "right": (
        ((0.0, -0.14806, 0.42333), (-0.2618, 0.0, 0.0), _Y, (-3.14, 1.57), 40.0, 1.327, (0.003053, -0.06042, -0.0059)),
        ((0.0342, -0.061999, -0.0060011), (0.2618, 0.0, 0.0), _X, (-3.4, 0.38), 40.0, 1.393, (-0.030932, 1e-06, -0.10609)),
        ((-0.0342, 0.0, -0.1456), (0.0, 0.0, 0.0), _Z, (-3.01, 2.66), 18.0, 1.505, (0.004583, -0.001128, -0.001128)),
        ((0.006, -0.0329, -0.182), (0.0, 0.0, 0.0), _Y, (-0.95, 3.18), 18.0, 0.691, (0.077092, 0.028751, -0.009714)),
        ((0.121, 0.0329, -0.011), (0.0, 0.0, 0.0), _X, (-2.75, 3.01), 19.0, 0.683, (0.035281, -0.00232, 0.000337)),
        ((0.085, 0.0, 0.0), (0.0, 0.0, 0.0), _Y, (-0.47, 0.47), 19.0, 0.484, (0.020395, 3.6e-05, -0.002973)),
        ((0.02, 0.0, 0.0), (0.0, 0.0, 0.0), _Z, (-1.27, 1.27), 19.0, 0.914, (0.124853, 0.003631, 0.003193)),
    ),
}
SOFT_FACTOR = 0.9                   # env.yaml scene.robot.soft_joint_pos_limit_factor
LIMIT_MARGIN = 0.02                 # rad inside the soft limits

# ── the hand and the arm's collision model (measured on the visual meshes, logs/carry2_scaffold_2026-12-23/arm_radii.py) ─────────────────
R_GRIP = 0.12                       # the grip point (palm centre) past the wrist yaw joint along the wrist_yaw_link x axis (carry1's palm centre)
HAND_TAIL, HAND_TIP = -0.02, 0.272  # the hand mesh's extent along the wrist_yaw_link x axis
FORE_BACK = 0.121                   # the forearm capsule starts this far behind the elbow roll joint along its axis (the elbow pitch housing)
UPPER_FROM = 0.35                   # the upper-arm capsule (shoulder roll joint -> elbow pitch joint) is checked from this fraction on: the part
                                    # nearer the shoulder is the shoulder housing itself (it moves only about the shoulder pitch axis)
R_UPPER, R_FORE, R_HAND = 0.085, 0.065, 0.05        # capsule radii covering the meshes (upper 0.082, fore 0.062; hand 0.6 cm short on 0.9 %)
THUMB = ((0.14, 0.0, 0.07), 0.06)  # the thumb sphere: centre in the wrist_yaw_link frame, radius
N_UPPER, N_FORE, N_HAND = 6, 6, 7  # spheres per capsule; each sphere's radius is inflated to cover the capsule between two spheres
L_UPPER, L_FORE = 0.33, FORE_BACK + 0.105                   # capsule lengths (shoulder roll -> elbow pitch; forearm start -> wrist yaw)
CLEAR_TORSO = 0.0                   # m: the model gap required to the torso boxes, and to the pelvis + legs (CLEAR_LOWER). The model is
CLEAR_LOWER = -0.01                 # conservative: on 7 reference poses (MESH_TRUTH below, asserted by the test) the MESH distance exceeds
CLEAR_PAIR = 0.02                   # the model's gap by 0.6 .. 3.1 cm at the torso and 3.4 .. 7.4 cm at the pelvis / legs over the sweep;
                                    # the walk's own default arm pose: lower model gap -0.6 cm, mesh 2.9 cm at the sweep's worst corner.
                                    # So "lower >= -1 cm" keeps >= ~2.5 cm of mesh around the legs. CLEAR_PAIR: left arm vs right arm.

# ── the body (torso frame; meshes, logs/carry2_scaffold_2026-12-23/body_envelope.py + leg_radii.py) ──────────────────────────────────────
TORSO_BOXES = (((0.0, 0.0, 0.15), (0.075, 0.105, 0.15)),      # z 0 .. 0.30, |y| <= 0.105 (torso shell)
               ((0.0, 0.0, 0.325), (0.075, 0.095, 0.025)),    # z 0.30 .. 0.35, |y| <= 0.095
               ((0.0, 0.0, 0.425), (0.075, 0.16, 0.075)))     # z 0.35 .. 0.50, |y| <= 0.16 (shoulder housings)
PELVIS_BOXES = (((0.0, 0.0, -0.0625), (0.07, 0.153, 0.0225)),   # PELVIS frame (pelvis_probe.py): the pelvis shell x +-0.069, z -0.085 .. -0.04
                ((0.0, 0.0, -0.02), (0.07, 0.141, 0.02)),       # z -0.04 .. 0, |y| <= 0.141
                ((0.0, 0.0, 0.005), (0.07, 0.054, 0.005)),      # z 0 .. 0.01, |y| <= 0.054
                ((0.0, 0.0, -0.10), (0.075, 0.14, 0.02)),       # the hip yaw housings x +-0.065 (+1 cm for hip yaw), z -0.12 .. -0.08, |y| <= 0.14
                ((0.0, 0.0, -0.175), (0.075, 0.094, 0.055)))    # their lower part, z -0.23 .. -0.12, |y| <= 0.094
HIP = (0.0, 0.163, -0.1632)                                   # left hip pitch joint (pelvis frame); right: y mirrored
THIGH, SHIN = 0.40, 0.40
R_THIGH, R_SHIN = 0.08, 0.065                                 # mesh distance from the hip-knee axis (hip roll link max 0.078, hip pitch
                                                              # link p95 0.070, max 0.087 at its top) / the knee-ankle axis (max 0.063)
LEG_SWEEP = dict(hip_pitch=(-0.8, -0.4, 0.0, 0.3), hip_roll=(-0.15, 0.0, 0.15), knee=(0.2, 1.0), torso_yaw=(-0.2, 0.0, 0.2))

# the mesh truth (logs/carry2_scaffold_2026-12-23/mesh_truth.py, 2026-12-23): left-arm pose -> the smallest mesh distance of the arm +
# hand to the left leg / pelvis over LEG_SWEEP and to the torso beyond 0.12 m of the shoulder roll joint (sampled surfaces, +- ~3 mm)
# pose -> (torso, lower) mesh distances
MESH_TRUTH = {"front low": ((-0.2, 0.05, 0.0, 1.1, 0.0, 0.0, 0.0), (0.058, 0.105)),
              "front sym in": ((-0.4, 0.0, -0.4, 0.6, 0.0, 0.0, 0.0), (0.054, 0.147)),
              "zeros": ((0.0,) * 7, (0.056, 0.087)), "nominal": ((0.4, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0), (0.054, 0.029)),
              "bag sr0.2": ((0.0, 0.2, 0.0, 1.5708, 0.0, 0.0, 0.0), (0.068, 0.044)),
              "bag sr0.3": ((0.0, 0.3, 0.0, 1.5708, 0.0, 0.0, 0.0), (0.074, 0.127)),
              "bag sr0.4": ((0.0, 0.4, 0.0, 1.5708, 0.0, 0.0, 0.0), (0.081, 0.180))}

# ── statics and the load ────────────────────────────────────────────────────────────────────────────────────────────────────────────
ETA = 0.9                           # the share of the effort limit a load may use (the rest: walking dynamics, the robot's weaker motors)
M_ABS = 7.0                         # kg per hand, whatever the statics allow
M_MIN = 1.0                         # kg: a hold pose must carry at least this at the worst offset R_RANGE[1]
R_RANGE = (0.05, 0.15)              # the payload's CoM past the wrist yaw joint (carry1's event draws it)
LOAD_GROUP = "carry2_load"
LOAD_PARAMS = ("left_frac", "right_frac")
LOAD_TABLE = (0.0, 0.4, 0.0, 1.0)   # [lo0, hi0, lo1, hi1]: the fraction f ~ U(0, rho(w)), rho = 0.4 + 0.6 w; m_h = f_h C_h mask_h
P_ONE, P_NONE = 0.25, 0.10          # exactly one hand at 0 kg / both at 0 kg (never both at the load group's high edge)

# ── the hold-pose families (left convention) ────────────────────────────────────────────────────────────────────────────────────────
FAMILIES = ("front", "side", "nominal", "bank")
FRONT, SIDE, NOMINAL, BANK = range(4)
MIX = (0.45, 0.30, 0.10, 0.15)
P_SYM = 0.5                         # both arms one family, the right = the mirrored left (+- SYM_JITTER / 2 each)
SYM_JITTER = 0.05
SYM_SEP = (0.20, 0.50)              # a symmetric FRONT pose = a two-hand object: the grip points 0.20 .. 0.50 m apart
ADDUCT_MAX = 0.04                   # inward shoulder roll at most this (s5 arm_adduct prices inward roll above 0.06 rad)
# per joint U(lo, hi); FRONT / SIDE draw the FOREARM pitch phi = shoulder pitch + elbow pitch (phi 0 = forearm horizontal, pi / 2 = down)
FAMILY_RANGES = {
    FRONT: dict(sp=(-0.9, 0.35), sr=(-ADDUCT_MAX, 0.35), sy=(-0.45, 0.45), phi=(-0.35, 1.0), er=(-0.6, 0.6), wp=(-0.35, 0.35), wy=(-0.5, 0.5)),
    SIDE: dict(sp=(-0.25, 0.25), sr=(0.12, 0.55), sy=(-0.4, 0.4), phi=(1.25, 1.75), er=(-0.3, 0.3), wp=(-0.3, 0.3), wy=(-0.4, 0.4)),
}
NOMINAL_Q = (0.4, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0)               # the walk's default arms (s10_t90 init_state)
NOMINAL_JITTER = (0.1, 0.05, 0.05, 0.1, 0.05, 0.05, 0.05)
REGION = {FRONT: dict(x_min=0.15, z=(-0.30, 0.35)), SIDE: dict(z_max=0.0, x_abs=0.20), BANK: dict(x_min=-0.15, z_max=0.35)}

# ── the policy's hold inputs ──────────────────────────────────────────────────────────────────────────────────────────────────────────
FEAT_CENTRE = (0.20, 0.26, -0.08)   # (x, out, z) of the grip point: feature = (value - centre) x FEAT_SCALE (about -1 .. 1 over the bank)
FEAT_SCALE = 4.0
SIGMA_HOLD = 0.03                   # m: the hold income kernel exp(-(e / sigma)^2)
HOLD_TOL = 0.05                     # m: the hold gate (episode mean of the worst loaded hand's error). 5 cm to start (decision 2026-12-23:
                                    # "start with 5 and see if we can narrow it down"); row carry2_gate3 runs 3 cm beside it
W_STILL = 10.0                      # per second: carry2_still = -W_STILL sum_h |v_h|^2, v_h = the grip point's velocity in the TORSO frame
                                    # (the carry1 box sway lives there: 75 .. 97 % of the hand's vertical motion while walking, 2026-12-23)


# ── rotations ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def _rpy(r: float, p: float, y: float, dtype=torch.float64, device="cpu") -> torch.Tensor:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return torch.tensor([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                         [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                         [-sp, cp * sr, cp * cr]], dtype=dtype, device=device)


def _axis_rot(axis: tuple, q: torch.Tensor) -> torch.Tensor:
    """(..., 3, 3): the rotation by q about the unit axis x, y or z"""
    c, s, o, z = torch.cos(q), torch.sin(q), torch.ones_like(q), torch.zeros_like(q)
    if axis == _X:
        rows = ((o, z, z), (z, c, -s), (z, s, c))
    elif axis == _Y:
        rows = ((c, z, s), (z, o, z), (-s, z, c))
    elif axis == _Z:
        rows = ((c, -s, z), (s, c, z), (z, z, o))
    else:
        raise ValueError(f"[carry2] axis {axis}")
    return torch.stack([torch.stack(r, -1) for r in rows], -2)


def _rz(psi: float, dtype=torch.float64, device="cpu") -> torch.Tensor:
    return _rpy(0.0, 0.0, psi, dtype, device)


# ── forward kinematics ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
def arm_fk(q: torch.Tensor, side: str) -> dict:
    """q (..., 7) -> o (..., 7, 3) joint origins, z (..., 7, 3) joint axes, R (..., 7, 3, 3) / p (..., 7, 3) the child link frames, all
    in the torso frame"""
    ch = CHAIN[side]
    dt, dev = q.dtype, q.device
    R = torch.eye(3, dtype=dt, device=dev).expand(*q.shape[:-1], 3, 3)
    p = torch.zeros(*q.shape[:-1], 3, dtype=dt, device=dev)
    O, Z, Rs = [], [], []
    for k, (xyz, rpy, axis, _lim, _eff, _m, _c) in enumerate(ch):
        p = p + R @ torch.tensor(xyz, dtype=dt, device=dev)
        R = R @ _rpy(*rpy, dtype=dt, device=dev)
        O.append(p)
        Z.append(R @ torch.tensor(axis, dtype=dt, device=dev))
        R = R @ _axis_rot(axis, q[..., k])
        Rs.append(R)
    o = torch.stack(O, -2)
    return {"o": o, "z": torch.stack(Z, -2), "R": torch.stack(Rs, -3), "p": o}


def grip_point(q: torch.Tensor, side: str, fk: dict | None = None) -> torch.Tensor:
    """(..., 3): the palm centre R_GRIP past the wrist yaw joint along the wrist_yaw_link x axis (torso frame)"""
    fk = arm_fk(q, side) if fk is None else fk
    return fk["o"][..., 6, :] + R_GRIP * fk["R"][..., 6, :, 0]


def _inflate(r: float, length: float, n: int) -> float:
    """the radius of n spheres spaced evenly on a capsule of the given length that covers the capsule of radius r between them"""
    return math.sqrt(r * r + (length / (2 * max(n - 1, 1))) ** 2)


def arm_points(q: torch.Tensor, side: str, fk: dict | None = None) -> tuple:
    """the arm's collision spheres -> (centres (..., P, 3), radii (P,)); P = N_UPPER + N_FORE + N_HAND + 1 (module doc)"""
    fk = arm_fk(q, side) if fk is None else fk
    o, R = fk["o"], fk["R"]
    dt, dev = q.dtype, q.device
    R0, E, ER, W = o[..., 1, :], o[..., 3, :], o[..., 4, :], o[..., 6, :]
    F0 = ER - FORE_BACK * fk["z"][..., 4, :]
    xw, zw = R[..., 6, :, 0], R[..., 6, :, 2]
    tu = torch.linspace(UPPER_FROM, 1.0, N_UPPER, dtype=dt, device=dev)
    tf = torch.linspace(0.0, 1.0, N_FORE, dtype=dt, device=dev)
    th = torch.linspace(HAND_TAIL, HAND_TIP, N_HAND, dtype=dt, device=dev)
    up = R0[..., None, :] + tu[:, None] * (E - R0)[..., None, :]
    fo = F0[..., None, :] + tf[:, None] * (W - F0)[..., None, :]
    ha = W[..., None, :] + th[:, None] * xw[..., None, :]
    c, rt = THUMB
    tb = (W + c[0] * xw + c[2] * zw)[..., None, :]
    pts = torch.cat([up, fo, ha, tb], -2)
    rad = torch.tensor([_inflate(R_UPPER, L_UPPER * (1.0 - UPPER_FROM), N_UPPER)] * N_UPPER + [_inflate(R_FORE, L_FORE, N_FORE)] * N_FORE
                       + [_inflate(R_HAND, HAND_TIP - HAND_TAIL, N_HAND)] * N_HAND + [rt], dtype=dt, device=dev)
    return pts, rad


# ── statics ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def arm_statics(q: torch.Tensor, side: str, fk: dict | None = None) -> tuple:
    """-> a, b0, b1 (..., 7): the torque each arm joint must supply to hold the arm's own links (a) and a point mass of 1 kg at r past the
    wrist yaw joint (b0 + r b1), gravity -z in the torso frame (an upright torso), tau = m g z_j . ((c - o_j) x e_z) = m g (z_x d_y - z_y d_x)"""
    fk = arm_fk(q, side) if fk is None else fk
    dt, dev = q.dtype, q.device
    ch = CHAIN[side]
    m = torch.tensor([c[5] for c in ch], dtype=dt, device=dev)
    cl = torch.tensor([c[6] for c in ch], dtype=dt, device=dev)
    com = fk["p"] + (fk["R"] @ cl[..., None]).squeeze(-1)                   # (..., 7 links, 3)
    o, z = fk["o"], fk["z"]
    d = com[..., None, :, :] - o[..., :, None, :]                           # (..., joint j, link i, 3)
    lev = z[..., :, None, 0] * d[..., 1] - z[..., :, None, 1] * d[..., 0]
    down = torch.triu(torch.ones(7, 7, dtype=dt, device=dev))               # link i hangs on joint j iff i >= j
    a = G * (lev * down * m).sum(-1)
    W, xw = o[..., 6, :], fk["R"][..., 6, :, 0]
    dW = W[..., None, :] - o
    b0 = G * (z[..., 0] * dW[..., 1] - z[..., 1] * dW[..., 0])
    b1 = G * (z[..., 0] * xw[..., None, 1] - z[..., 1] * xw[..., None, 0])
    return a, b0, b1


def effort_limits(side: str = "left", dtype=torch.float64, device="cpu") -> torch.Tensor:
    return torch.tensor([c[4] for c in CHAIN[side]], dtype=dtype, device=device)


def feasible_mass(a: torch.Tensor, b: torch.Tensor, eta: float = ETA, m_abs: float = M_ABS) -> torch.Tensor:
    """(...,): the largest m in [0, m_abs] with |a_j + b_j m| <= eta L_j at every joint (0 if the arm alone exceeds it). Per joint the
    bound is m <= (eta L_j - sign(b_j) a_j) / |b_j| (module doc)"""
    lim = eta * effort_limits(dtype=a.dtype, device=a.device)
    ab = b.abs()
    mj = torch.where(ab > 1e-9, (lim - torch.sign(b) * a) / ab.clamp(min=1e-9), torch.full_like(a, float("inf")))
    m = mj.amin(-1).clamp(0.0, m_abs)
    return torch.where((a.abs() > lim).any(-1), torch.zeros_like(m), m)


def capacity(a: torch.Tensor, b0: torch.Tensor, b1: torch.Tensor, r: torch.Tensor, eta: float = ETA, m_abs: float = M_ABS) -> torch.Tensor:
    """(n, 2): the load cap per hand at the drawn offsets r (n, 2); a / b0 / b1 (n, 2, 7)"""
    return feasible_mass(a, b0 + r[..., None] * b1, eta, m_abs)


# ── limits, mirror ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def soft_limits(side: str, factor: float = SOFT_FACTOR, margin: float = LIMIT_MARGIN, dtype=torch.float64, device="cpu") -> tuple:
    lo = torch.tensor([c[3][0] for c in CHAIN[side]], dtype=dtype, device=device)
    hi = torch.tensor([c[3][1] for c in CHAIN[side]], dtype=dtype, device=device)
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo) * factor
    return mid - half + margin, mid + half - margin


def mirror_q(q: torch.Tensor) -> torch.Tensor:
    """a side's joint values <-> the left convention (its own inverse)"""
    return q * torch.tensor(MIRROR_SIGN, dtype=q.dtype, device=q.device)


def out_coord(p: torch.Tensor, side: str) -> torch.Tensor:
    """the outward coordinate of a point (y for the left arm, -y for the right)"""
    return p[..., 1] if side == "left" else -p[..., 1]


# ── the body ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def leg_capsules(sweep: dict = LEG_SWEEP, dtype=torch.float64, device="cpu") -> tuple:
    """both legs' thigh and shin segments over the sweep, in the TORSO frame (p_torso = Rz(-psi) p_pelvis) -> A, B (K, 3), radii (K,)"""
    A, B, rad = [], [], []
    dn = torch.tensor((0.0, 0.0, -1.0), dtype=dtype, device=device)
    for sgn in (1.0, -1.0):
        H = torch.tensor((HIP[0], sgn * HIP[1], HIP[2]), dtype=dtype, device=device)
        for psi in sweep["torso_yaw"]:
            Rt = _rz(-psi, dtype, device)
            for hp in sweep["hip_pitch"]:
                for hr in sweep["hip_roll"]:
                    Rl = _rpy(0.0, hp, 0.0, dtype, device) @ _rpy(hr, 0.0, 0.0, dtype, device)
                    K = H + THIGH * (Rl @ dn)
                    A.append(Rt @ H)
                    B.append(Rt @ K)
                    rad.append(R_THIGH)
                    for kn in sweep["knee"]:
                        Ank = K + SHIN * (Rl @ _rpy(0.0, kn, 0.0, dtype, device) @ dn)
                        A.append(Rt @ K)
                        B.append(Rt @ Ank)
                        rad.append(R_SHIN)
    return torch.stack(A), torch.stack(B), torch.tensor(rad, dtype=dtype, device=device)


def _box_dist(p: torch.Tensor, c, h) -> torch.Tensor:
    """signed distance of points (..., 3) to an axis-aligned box (centre c, half sizes h)"""
    d = (p - torch.tensor(c, dtype=p.dtype, device=p.device)).abs() - torch.tensor(h, dtype=p.dtype, device=p.device)
    return d.clamp(min=0.0).norm(dim=-1) + d.amax(-1).clamp(max=0.0)


def _seg_dist(p: torch.Tensor, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """points (..., P, 3) to segments (K, 3) -> (..., P, K)"""
    ab = B - A
    d = p[..., None, :] - A
    t = ((d * ab).sum(-1) / (ab * ab).sum(-1)).clamp(0.0, 1.0)
    return (d - t[..., None] * ab).norm(dim=-1)


def body_gaps(pts: torch.Tensor, rad: torch.Tensor, legs: tuple | None = None, sweep: dict = LEG_SWEEP) -> tuple:
    """-> (torso (...,), lower (...,)): the smallest gap between the arm's spheres and the torso boxes / the pelvis boxes at every torso
    yaw of the sweep and the leg capsules of the sweep; negative = overlap. The shoulder-housing box is not checked against the arm's own
    upper arm (the two sit side by side at the joint: the mesh gap there is 2 cm by construction)"""
    legs = leg_capsules(sweep, pts.dtype, pts.device) if legs is None else legs
    out = torch.full(pts.shape[:-2], float("inf"), dtype=pts.dtype, device=pts.device)
    for i, (c, h) in enumerate(TORSO_BOXES):
        k = slice(N_UPPER, None) if i == len(TORSO_BOXES) - 1 else slice(None)   # the shoulder housings: not against the arm's own upper arm
        out = torch.minimum(out, (_box_dist(pts[..., k, :], c, h) - rad[k]).amin(-1))
    low = torch.full_like(out, float("inf"))
    for psi in sweep["torso_yaw"]:
        pp = pts @ _rz(psi, pts.dtype, pts.device).T                      # torso -> pelvis frame
        for c, h in PELVIS_BOXES:
            low = torch.minimum(low, (_box_dist(pp, c, h) - rad).amin(-1))
    A, B, rl = legs
    gap = _seg_dist(pts, A, B) - rl - rad[:, None]
    return out, torch.minimum(low, gap.amin((-1, -2)))


def body_clearance(pts: torch.Tensor, rad: torch.Tensor, legs: tuple | None = None, sweep: dict = LEG_SWEEP) -> torch.Tensor:
    """(...,): the margin over the required clearance, min(torso - CLEAR_TORSO, lower - CLEAR_LOWER); >= 0 = a valid pose"""
    t, low = body_gaps(pts, rad, legs, sweep)
    return torch.minimum(t - CLEAR_TORSO, low - CLEAR_LOWER)


def pair_clearance(pl: torch.Tensor, rl: torch.Tensor, pr: torch.Tensor, rr: torch.Tensor) -> torch.Tensor:
    """(...,): the smallest gap between the left and the right arm's spheres"""
    d = (pl[..., :, None, :] - pr[..., None, :, :]).norm(dim=-1) - rl[:, None] - rr[None, :]
    return d.amin((-1, -2))


# ── the families ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def _u(n: int, lo: float, hi: float, gen, dtype, device) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(n, generator=gen, dtype=dtype, device=device)


def sample_family(fam: int, n: int, gen=None, dtype=torch.float64, device="cpu") -> torch.Tensor:
    """(n, 7) hold poses of one family in the LEFT convention (BANK is drawn from the balance bank, not here)"""
    if fam == NOMINAL:
        q0 = torch.tensor(NOMINAL_Q, dtype=dtype, device=device)
        j = torch.tensor(NOMINAL_JITTER, dtype=dtype, device=device)
        q = q0 + (2.0 * torch.rand(n, 7, generator=gen, dtype=dtype, device=device) - 1.0) * j
        q[:, 1] = q[:, 1].clamp(min=-ADDUCT_MAX)
        return q
    rg = FAMILY_RANGES[fam]
    sp = _u(n, *rg["sp"], gen, dtype, device)
    phi = _u(n, *rg["phi"], gen, dtype, device)
    cols = [sp, _u(n, *rg["sr"], gen, dtype, device), _u(n, *rg["sy"], gen, dtype, device), phi - sp,
            _u(n, *rg["er"], gen, dtype, device), _u(n, *rg["wp"], gen, dtype, device), _u(n, *rg["wy"], gen, dtype, device)]
    return torch.stack(cols, -1)


def bank_arm_poses(q_bank: torch.Tensor, names: list) -> torch.Tensor:
    """a pose bank's (M, J) joint table (names = its joint_names) -> (M, 2, 7) actual arm joint values (left, right)"""
    cols = [[list(names).index(f"{s}_{j}_joint") for j in ARM_JOINTS] for s in SIDES]
    return torch.stack([q_bank[:, cols[0]], q_bank[:, cols[1]]], 1).to(torch.float64)


REASONS = ("limits", "adduct", "region", "clearance", "feasible", "pair", "separation")


def check_arm(q: torch.Tensor, side: str, fam: torch.Tensor, legs: tuple) -> tuple:
    """q (n, 7) actual joint values of one side, fam (n,) -> (valid (n,), reasons {name: bool (n,)}, data {fk, pts, rad, grip, a, b0, b1,
    body_gap, m_feas_hi (at R_RANGE[1])})"""
    lo, hi = soft_limits(side, dtype=q.dtype, device=q.device)
    fk = arm_fk(q, side)
    grip = grip_point(q, side, fk)
    pts, rad = arm_points(q, side, fk)
    a, b0, b1 = arm_statics(q, side, fk)
    gap = body_clearance(pts, rad, legs)
    m_hi = feasible_mass(a, b0 + R_RANGE[1] * b1)
    conv = mirror_q(q) if side == "right" else q
    x, z = grip[:, 0], grip[:, 2]
    region = torch.ones_like(x, dtype=torch.bool)
    fr, sd, bk = fam == FRONT, fam == SIDE, fam == BANK
    region &= ~fr | ((x >= REGION[FRONT]["x_min"]) & (z >= REGION[FRONT]["z"][0]) & (z <= REGION[FRONT]["z"][1]))
    region &= ~sd | ((z <= REGION[SIDE]["z_max"]) & (x.abs() <= REGION[SIDE]["x_abs"]))
    region &= ~bk | ((x >= REGION[BANK]["x_min"]) & (z <= REGION[BANK]["z_max"]))
    bad = {"limits": ((q < lo) | (q > hi)).any(-1), "adduct": conv[:, 1] < -ADDUCT_MAX, "region": ~region, "clearance": gap < 0.0,
           "feasible": m_hi < M_MIN}
    valid = ~torch.stack(list(bad.values())).any(0)
    return valid, bad, {"fk": fk, "pts": pts, "rad": rad, "grip": grip, "a": a, "b0": b0, "b1": b1, "body_gap": gap, "m_feas_hi": m_hi}


def _draw_conv(fam: torch.Tensor, gen, dtype, device, bank_conv: torch.Tensor | None, rows: torch.Tensor | None) -> torch.Tensor:
    """(n, 7) left-convention poses for per-row families; BANK rows take bank_conv[rows]"""
    n = fam.shape[0]
    q = torch.zeros(n, 7, dtype=dtype, device=device)
    for f in (FRONT, SIDE, NOMINAL):
        k = fam == f
        if bool(k.any()):
            q[k] = sample_family(f, int(k.sum()), gen, dtype, device)
    k = fam == BANK
    if bool(k.any()):
        assert bank_conv is not None, "[carry2] the BANK family needs the balance bank's arm poses"
        q[k] = bank_conv[rows[k]]
    return q


def build_hold_bank(n: int, mix: tuple = MIX, p_sym: float = P_SYM, bank_arms: torch.Tensor | None = None, seed: int = 0,
                    device="cpu", chunk: int = 1024, clear: float = CLEAR_PAIR, max_rounds: int = 400, dtype=torch.float64) -> dict:
    """a bank of n VALID hold poses for both arms (module doc). Entry 0 = the NOMINAL pose exactly (both arms the walk's default). The
    rest by quota per (symmetric?, left family): p_sym x mix[f] (the right family of an independent pair ~ mix). bank_arms (M, 2, 7) =
    the balance bank's arms (bank_arm_poses), needed if mix[BANK] > 0. -> dict of tensors (q (n, 2, 7) actual joint values, fam (n, 2),
    sym (n,), grip (n, 2, 3), a / b0 / b1 (n, 2, 7), body_gap (n, 2), pair_gap (n,), m_feas_hi (n, 2)) + "stats" (accepted / drawn and the
    reject reasons per class)"""
    assert abs(sum(mix) - 1.0) < 1e-6 and len(mix) == len(FAMILIES), f"[carry2] family mix {mix}"
    assert bank_arms is not None or mix[BANK] == 0.0, "[carry2] mix[bank] > 0 needs bank_arms"
    gen = torch.Generator(device=device).manual_seed(int(seed))
    legs = leg_capsules(LEG_SWEEP, dtype, device)
    sign = torch.tensor(MIRROR_SIGN, dtype=dtype, device=device)
    bank_conv = None
    if bank_arms is not None:
        ba = bank_arms.to(dtype=dtype, device=device)
        bank_conv = torch.stack([ba[:, 0], ba[:, 1] * sign], 1)               # (M, 2, 7) both arms in the left convention
    mixt = torch.tensor(mix, dtype=dtype, device=device)
    want = {}
    for s in (True, False):
        for f in range(len(FAMILIES)):
            want[(s, f)] = int(round((n - 1) * (p_sym if s else 1.0 - p_sym) * mix[f]))
    want[(False, FRONT)] += (n - 1) - sum(want.values())
    keys = ("q", "fam", "sym", "grip", "a", "b0", "b1", "body_gap", "pair_gap", "m_feas_hi")
    parts = {k: [] for k in keys}
    stats = {}

    def take(qL, qR, famL, famR, sym, dL, dR, pg):
        parts["q"].append(torch.stack([qL, qR], 1))
        parts["fam"].append(torch.stack([famL, famR], 1))
        parts["sym"].append(sym)
        parts["grip"].append(torch.stack([dL["grip"], dR["grip"]], 1))
        for k in ("a", "b0", "b1"):
            parts[k].append(torch.stack([dL[k], dR[k]], 1))
        parts["body_gap"].append(torch.stack([dL["body_gap"], dR["body_gap"]], 1))
        parts["pair_gap"].append(pg)
        parts["m_feas_hi"].append(torch.stack([dL["m_feas_hi"], dR["m_feas_hi"]], 1))

    # entry 0: the nominal pose, exact
    q0 = torch.tensor(NOMINAL_Q, dtype=dtype, device=device)[None]
    f0 = torch.full((1,), NOMINAL, dtype=torch.long, device=device)
    vL, _, dL = check_arm(q0, "left", f0, legs)
    vR, _, dR = check_arm(q0 * sign, "right", f0, legs)
    pg0 = pair_clearance(dL["pts"], dL["rad"], dR["pts"], dR["rad"])
    assert bool(vL.all() and vR.all() and (pg0 >= clear).all()), "[carry2] the walk's nominal arm pose fails the hold-pose checks"
    take(q0[:, :], (q0 * sign), f0, f0, torch.ones(1, dtype=torch.bool, device=device), dL, dR, pg0)

    for (s, f), need in want.items():
        st = {"want": need, "drawn": 0, "kept": 0, **{r: 0 for r in REASONS}}
        stats[f"{'sym' if s else 'ind'}_{FAMILIES[f]}"] = st
        got, rounds = 0, 0
        while got < need:
            rounds += 1
            assert rounds <= max_rounds, f"[carry2] hold bank class {(s, FAMILIES[f])}: {got} of {need} after {max_rounds} rounds ({st})"
            m = chunk
            famL = torch.full((m,), f, dtype=torch.long, device=device)
            famR = famL.clone() if s else torch.multinomial(mixt, m, replacement=True, generator=gen)
            nb = 0 if bank_conv is None else bank_conv.shape[0]
            rowL = torch.randint(max(nb, 1), (m,), generator=gen, device=device)
            rowR = rowL.clone() if s else torch.randint(max(nb, 1), (m,), generator=gen, device=device)
            cL = _draw_conv(famL, gen, dtype, device, None if bank_conv is None else bank_conv[:, 0], rowL)
            cR = _draw_conv(famR, gen, dtype, device, None if bank_conv is None else bank_conv[:, 1], rowR)
            if s and f != BANK:                                    # the mirror pose, each arm jittered by +- SYM_JITTER / 2
                j = SYM_JITTER / 2
                cR = cL + (2.0 * torch.rand(m, 7, generator=gen, dtype=dtype, device=device) - 1.0) * j
                cL = cL + (2.0 * torch.rand(m, 7, generator=gen, dtype=dtype, device=device) - 1.0) * j
            qL, qR = cL, cR * sign
            vL, bL, dL = check_arm(qL, "left", famL, legs)
            vR, bR, dR = check_arm(qR, "right", famR, legs)
            pg = pair_clearance(dL["pts"], dL["rad"], dR["pts"], dR["rad"])
            sep = (dL["grip"] - dR["grip"]).norm(dim=-1)
            sep_ok = ~(torch.full_like(vL, s) & (famL == FRONT)) | ((sep >= SYM_SEP[0]) & (sep <= SYM_SEP[1]))
            ok = vL & vR & (pg >= clear) & sep_ok
            st["drawn"] += m
            for r in REASONS[:5]:
                st[r] += int((bL[r] | bR[r]).sum())
            st["pair"] += int((pg < clear).sum())
            st["separation"] += int((~sep_ok).sum())
            k = ok.nonzero().squeeze(-1)[: need - got]
            if k.numel():
                sel = lambda d: {kk: (v[k] if torch.is_tensor(v) and v.shape[:1] == (m,) else v) for kk, v in d.items() if kk != "fk"}  # noqa: E731
                take(qL[k], qR[k], famL[k], famR[k], torch.full((k.numel(),), s, dtype=torch.bool, device=device), sel(dL), sel(dR), pg[k])
                got += int(k.numel())
        st["kept"] = got
    out = {k: torch.cat(v, 0) for k, v in parts.items()}
    assert out["q"].shape[0] == n, (out["q"].shape, n)
    out["stats"] = stats
    out["mix_left"] = [float((out["fam"][:, 0] == f).double().mean()) for f in range(len(FAMILIES))]
    out["mix_both"] = [float((out["fam"] == f).double().mean()) for f in range(len(FAMILIES))]
    return out


# ── the policy's hold inputs, the hold error, the income ────────────────────────────────────────────────────────────────────────────
def hold_features(grip: torch.Tensor, centre: tuple = FEAT_CENTRE, scale: float = FEAT_SCALE) -> tuple:
    """grip (..., 2, 3) (left, right) -> three (left, right) pairs (..., 2): x, out (y left, -y right), z, centred and scaled. Each pair
    mirrors by swapping (symmetry kind "pair"): the mirror image of the right hand at (x, y, z) is a left hand at (x, -y, z)"""
    x = grip[..., 0]
    out = torch.stack([grip[..., 0, 1], -grip[..., 1, 1]], -1)
    z = grip[..., 2]
    return (x - centre[0]) * scale, (out - centre[1]) * scale, (z - centre[2]) * scale


def grip_points(q_arms: torch.Tensor) -> torch.Tensor:
    """q_arms (..., 2, 7) actual joint values (left, right) -> (..., 2, 3)"""
    return torch.stack([grip_point(q_arms[..., 0, :], "left"), grip_point(q_arms[..., 1, :], "right")], -2)


def hold_error(q_arms: torch.Tensor, grip_hold: torch.Tensor) -> torch.Tensor:
    """(..., 2): |grip(q) - grip(q_hold)| per hand, in the torso frame (joint angles only: what the policy controls)"""
    return (grip_points(q_arms) - grip_hold).norm(dim=-1)


def hold_kernel(e: torch.Tensor, sigma: float = SIGMA_HOLD) -> torch.Tensor:
    return torch.exp(-(e / sigma) ** 2)


def grip_velocity(q_arms: torch.Tensor, qd_arms: torch.Tensor) -> torch.Tensor:
    """q_arms / qd_arms (..., 2, 7) actual joint values and velocities (left, right) -> (..., 2, 3): the grip point's velocity in the TORSO
    frame, v = J(q) qd = sum_j z_j x (g - o_j) qd_j (every arm joint is revolute: joint j moves g on a circle about its axis z_j through o_j).
    Joint angles and rates only: the torso's own motion is not in it (the sway it prices is the arm swinging against the torso)"""
    out = []
    for i, side in enumerate(SIDES):
        fk = arm_fk(q_arms[..., i, :], side)
        g = grip_point(q_arms[..., i, :], side, fk)
        lever = g.unsqueeze(-2) - fk["o"]                                           # (..., 7, 3): g - o_j
        out.append((torch.cross(fk["z"], lever, dim=-1) * qd_arms[..., i, :].unsqueeze(-1)).sum(-2))
    return torch.stack(out, -2)


def still_cost(v: torch.Tensor) -> torch.Tensor:
    """(..., 2, 3) grip velocities -> (...,) sum over both hands of |v_h|^2 (m^2 / s^2). Every hand, loaded or not: an empty hand that
    swings is a hand that will swing a bag"""
    return (v ** 2).sum(dim=(-1, -2))


# THE SPEED THE COST READS (changed 2026-12-23 after the first smoke): not J(q) qd from the simulator's instantaneous joint rates but the grip
# point's displacement over the last STILL_WINDOW policy steps, v = (g(q_t) - g(q_{t-K})) / (K dt). The Isaac wrist group (elbow_roll,
# wrist pitch / yaw: explicit damping, kd dt / I = 3 > 2) chatters at qd rms 4 .. 10 rad/s with an angle spread of only 0.01 .. 0.05 rad
# (probe still_v2, frozen parent): J qd read 189 mm/s rms where the grip moved 136 mm/s over 80 ms, and the four big joints alone (shoulder
# pitch / roll / yaw, elbow pitch) make 132 of those 136. The robot and the MuJoCo world have no such chatter. K = 4 steps = 80 ms = the span
# of the policy's 5 history frames (the cost is a function of the observed joint angles); a 1.43 Hz sway passes with the gain
# sin(pi f K dt) / (pi f K dt) = 0.979, a constant-rate motion exactly, an alternating +-a at the policy rate not at all.
STILL_WINDOW = 4


def window_velocity(g_now: torch.Tensor, g_old: torch.Tensor, dt: float, k: int = STILL_WINDOW) -> torch.Tensor:
    """(..., 2, 3) the grip points now and K policy steps ago -> the mean grip velocity over the window (torso frame)"""
    return (g_now - g_old) / (k * dt)


class GripRing:
    """the grip points (N, 2, 3) of the last K policy steps per env. oldest() = K steps before the next push. push(g, fresh): store this
    step's grip; an env in `fresh` (reset this step) restarts its window, every slot = g (its first K - 1 speeds read low, never a jump)"""

    def __init__(self, g: torch.Tensor, k: int = STILL_WINDOW):
        self.k = int(k)
        self.buf = g.detach().unsqueeze(0).repeat(self.k, *([1] * g.dim())).clone()
        self.head = 0                                         # the slot the next push overwrites = the oldest

    def oldest(self) -> torch.Tensor:
        return self.buf[self.head]

    def push(self, g: torch.Tensor, fresh: torch.Tensor | None = None):
        self.buf[self.head] = g.detach()
        self.head = (self.head + 1) % self.k
        if fresh is not None and bool(fresh.any()):
            self.buf[:, fresh] = g.detach()[fresh].unsqueeze(0)


# ── the load ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def draw_load_mask(n: int, p_one: float, p_none: float, edge: torch.Tensor | None = None, gen=None, device="cpu") -> torch.Tensor:
    """(n, 2) float 0 / 1: with p_none both hands 0 (never on an edge env: it would test nothing), with p_one one random hand 0, else both
    loaded (an edge env: p_one one hand 0, else both)"""
    assert 0.0 <= p_one and 0.0 <= p_none and p_one + p_none <= 1.0, (p_one, p_none)
    u = torch.rand(n, generator=gen, device=device)
    side = torch.randint(2, (n,), generator=gen, device=device)
    edge = torch.zeros(n, dtype=torch.bool, device=device) if edge is None else edge.to(device)
    none = (u < p_none) & ~edge
    one = ~none & (u >= p_none) & (u < p_none + p_one)
    m = torch.ones(n, 2, device=device)
    m[none] = 0.0
    m[one, side[one]] = 0.0
    return m


# ── the proof-line accumulator ─────────────────────────────────────────────────────────────────────────────────────────────────────
FRAC_BINS = (0.0, 1e-6, 0.34, 0.67, 1.0001)          # empty hand | f < 1/3 | < 2/3 | up to 1


class HoldLog:
    """per step and hand: the hold error by family and by load-fraction bin (sums, counts, shares within 1 cm / 3 cm)"""

    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        self.reset()

    def reset(self):
        z = lambda k: torch.zeros(k, dtype=torch.float64, device=self.device)  # noqa: E731
        nf, nb = len(FAMILIES), len(FRAC_BINS) - 1
        self.fam = {"n": z(nf), "s": z(nf), "c1": z(nf), "c3": z(nf)}
        self.frac = {"n": z(nb), "s": z(nb), "c1": z(nb), "c3": z(nb)}
        self.still = {"n": z(2 * nf), "s": z(2 * nf)}         # index = family + nf x walking: hand-steps, sum of |v|^2
        self.steps = 0

    def add(self, e: torch.Tensor, fam: torch.Tensor, frac_eff: torch.Tensor):
        """e / fam / frac_eff (N, 2): the error, the family, the fraction actually loaded (0 for an empty hand)"""
        e, fam = e.reshape(-1).double(), fam.reshape(-1).long()
        fb = torch.bucketize(frac_eff.reshape(-1).double().clamp(0.0, 1.0), torch.tensor(FRAC_BINS[1:-1], dtype=torch.float64, device=e.device))
        for acc, idx in ((self.fam, fam), (self.frac, fb)):
            acc["n"].index_add_(0, idx, torch.ones_like(e))
            acc["s"].index_add_(0, idx, e)
            acc["c1"].index_add_(0, idx, (e <= 0.01).double())
            acc["c3"].index_add_(0, idx, (e <= 0.03).double())
        self.steps += 1

    def add_still(self, v: torch.Tensor, fam: torch.Tensor, walking: torch.Tensor, valid: torch.Tensor | None = None):
        """v (N, 2, 3) the grip velocities (torso frame), fam (N, 2), walking (N,) bool (a walking command), valid (N,) bool (None = all:
        an env whose window restarted this step is left out)"""
        v2 = (v.double() ** 2).sum(-1).reshape(-1)
        idx = fam.reshape(-1).long() + len(FAMILIES) * walking.long().unsqueeze(-1).expand_as(fam).reshape(-1)
        w = torch.ones_like(v2) if valid is None else valid.double().unsqueeze(-1).expand_as(fam).reshape(-1)
        self.still["n"].index_add_(0, idx, w)
        self.still["s"].index_add_(0, idx, v2 * w)

    @staticmethod
    def _rows(acc, names):
        n = acc["n"].clamp(min=1.0)
        return {nm: (int(acc["n"][i]), float(acc["s"][i] / n[i]), float(acc["c1"][i] / n[i]), float(acc["c3"][i] / n[i]))
                for i, nm in enumerate(names)}

    def summary(self) -> dict:
        """{'family': {name: (n, mean e, share <= 1 cm, share <= 3 cm)}, 'fraction': {...},
            'still': {name: (n walking, rms |v| walking m/s, n standing, rms |v| standing m/s)}}"""
        nf, n, s = len(FAMILIES), self.still["n"], self.still["s"]
        rms = lambda i: float((s[i] / n[i].clamp(min=1.0)).sqrt())  # noqa: E731
        still = {nm: (int(n[nf + i]), rms(nf + i), int(n[i]), rms(i)) for i, nm in enumerate(FAMILIES)}
        return {"family": self._rows(self.fam, FAMILIES), "fraction": self._rows(self.frac, ("empty", "f<0.34", "f<0.67", "f<=1")),
                "still": still}


# ── the ADR state with per-group caps and the hold gate ────────────────────────────────────────────────────────────────────────────
HOLD_GATE = dict(group=LOAD_GROUP, tol=HOLD_TOL, on=True)


def make_adr_state_hold(base):
    """the AdrState subclass (base = mdp/adr_state.AdrState, passed in so this file imports nothing of the repo):

      per-group caps   settings w_cap {group: cap}: each group's width stays in [w_min, cap] (the walk's stick group keeps the parent's
                       adr_wmax 0.2101 while the load group may reach 1.0; the base's single w_max would cap both)
      floor unscored   the load group's LOW-side edge (both fractions at 0) is never scored (carry1's rule: the floor does not move)
      hold gate        a HIGH-side edge episode of the load group passes only if it timed out, tracked (the base rule) AND held:
                           mean over the episode's steps of max over loaded hands of e_h  <=  tol
                       count_hold(err) adds one step (the env calls it every step with the worst loaded hand's error, 0 if none)
    """

    class AdrStateHold(base):
        def __init__(self, groups, table, num_envs, device, w_cap: dict | None = None, hold: dict | None = None, **kw):
            super().__init__(groups, table, num_envs, device, **kw)
            self.w_cap = {g: float((w_cap or {}).get(g, self.w_max)) for g in self.groups}
            assert all(self.w_min <= c <= self.w_max for c in self.w_cap.values()), f"[carry2 adr] caps {self.w_cap} outside [{self.w_min}, {self.w_max}]"
            h = {**HOLD_GATE, **(hold or {})}
            self.hold_group, self.hold_tol, self.hold_on = str(h["group"]), float(h["tol"]), bool(h["on"])
            assert self.hold_group in self.groups, f"[carry2 adr] hold group {self.hold_group} not in {self.groups}"
            self.hold_sum = torch.zeros(self.num_envs, device=self.device)
            self.hold_n = torch.zeros(self.num_envs, device=self.device)
            self.hold_edge = {"n": 0, "held": 0, "err_sum": 0.0, "failed_by_hold": 0}
            self.hold_nom = {"n": 0, "err_sum": 0.0}
            self.w = {g: self._cap(g, w) for g, w in self.w.items()}

        def _cap(self, g: str, w: float) -> float:
            return round(min(self.w_cap[g], max(self.w_min, float(w))), 9)

        def begin_episodes(self, ids, k, side, valid):
            super().begin_episodes(ids, k, side, valid)
            gi = self.groups.index(self.hold_group)
            self.env_valid[ids[(k == gi) & (side == 0)]] = False
            self.hold_sum[ids] = 0.0
            self.hold_n[ids] = 0.0

        def count_hold(self, err: torch.Tensor):
            self.hold_sum += err.float()
            self.hold_n += 1.0

        def hold_error(self, ids) -> torch.Tensor:
            return self.hold_sum[ids] / self.hold_n[ids].clamp(min=1.0)

        def end_episodes(self, ids, timed_out, q, length=None):
            gi = self.groups.index(self.hold_group)
            v = self.env_valid[ids]
            edge = v & (self.env_group[ids] == gi) & (self.env_side[ids] == 1)
            nom = v & (self.env_group[ids] < 0)
            e = self.hold_error(ids)
            held = e <= self.hold_tol
            to = timed_out.bool()
            row = torch.stack([edge.sum(), (edge & held).sum(), (e * edge).sum(), (edge & to & ~held).sum(), nom.sum(), (e * nom).sum()]).float()
            ne, nh, se, nf, nn, sn = row.cpu().tolist()
            self.hold_edge["n"] += int(ne)
            self.hold_edge["held"] += int(nh)
            self.hold_edge["err_sum"] += se
            self.hold_edge["failed_by_hold"] += int(nf)
            self.hold_nom["n"] += int(nn)
            self.hold_nom["err_sum"] += sn
            if self.hold_on:
                to = to & (held | ~edge)
            return super().end_episodes(ids, to, q, length)

        def record(self, combo: int, perf: int):
            d = super().record(combo, perf)
            if d is not None:
                g, sd, m, w0, w1 = d
                wc = self._cap(g, w1)
                if wc != w1:
                    self.w[g] = wc
                    d = (g, sd, m, w0, wc)
                    self.decisions[-1] = d
            return d

        def load_state_dict(self, sd):
            msg = super().load_state_dict(sd)
            capped = {g: (self.w[g], self._cap(g, self.w[g])) for g in self.groups if self._cap(g, self.w[g]) != self.w[g]}
            self.w = {g: self._cap(g, w) for g, w in self.w.items()}
            return msg + f"; per-group caps {self.w_cap}" + (f" (clamped {capped})" if capped else "")

        def settings(self) -> dict:
            out = super().settings()
            out.update(w_cap=dict(self.w_cap), hold=dict(group=self.hold_group, tol=self.hold_tol, on=self.hold_on))
            return out

        def log_dict(self) -> dict:
            out = super().log_dict()
            he, hn = self.hold_edge, self.hold_nom
            out[f"{self.hold_group}_hi_held"] = -1.0 if he["n"] == 0 else he["held"] / he["n"]
            out["hold_err_edge_mm"] = -1.0 if he["n"] == 0 else 1000.0 * he["err_sum"] / he["n"]
            out["hold_err_nom_mm"] = -1.0 if hn["n"] == 0 else 1000.0 * hn["err_sum"] / hn["n"]
            out["hold_failed_edges"] = float(he["failed_by_hold"])
            return out

    return AdrStateHold
