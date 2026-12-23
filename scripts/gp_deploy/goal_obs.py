"""goal_obs.py -- the goal-pose walk's observation side FOR THE ROBOT STACK (line gp, 2026-12-23): pure numpy, no torch, no ROS.
The reference that phase 2 moves into Aspired_Robot_Project (MovementModule/main: the policy contract's goal terms; DecisionModule: the
goal error and the stop-stepping box). Every number comes from the policy's deploy.yaml block `commands.goal_pose`, written by
unitree_rl_lab-ik utils/export_deploy_cfg.py from the training env; nothing here is a tuning constant. The training side is
mdp/gp_core.py (torch); scripts/gp_deploy/test_goal_obs_parity.py proves the two equal (random inputs) and this builder + the stack's
TermHistory equal Isaac's own ObservationManager (scripts/gp_export.py --capture).

What the policy reads (per frame; the stack's TermHistory stacks 5 frames, term-major, oldest first, as for every other term):
    goal_slots  s = min(max(k e, lo), hi)                    k = (2, 2, 2) /s, lo = (-0.3, -0.3, -0.6), hi = (0.5, 0.3, 0.6) in gp1
    goal_fine   f = min(max(e / scale, -1), 1), 0 if off    scale = (0.05 m, 0.05 m, 5 deg) in gp1: 1 cm or 1 deg reads 0.2
    e = (ex, ey, eyaw): the goal seen from the torso_link point (0, 0, 0.42333) (its ground projection), in the torso heading frame
    (x ahead, y left), eyaw = wrap(goal yaw - torso yaw). No goal, or no fresh error: e = 0 (training's no-goal hold reads 0).
Worked: the goal 2.0 m ahead and 3 cm left, square: s = (min(4.0, 0.5), 0.06, 0) = (0.5, 0.06, 0); f = (1, 0.6, 0).

The box (NOT an input): inside = (|e_xy| < enter_xy and |eyaw| < enter_yaw) or (inside before and |e_xy| < leave_xy and |eyaw| < leave_yaw);
in training the reward's gate, on the robot the hand-over decision (the commander's).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

F32 = np.float32


def wrap(a):
    """angle(s) wrapped to (-pi, pi] the way gp_core.wrap_pi does: atan2(sin a, cos a)"""
    return np.arctan2(np.sin(a), np.cos(a))


@dataclass(frozen=True)
class GoalSpec:
    """the numbers of commands.goal_pose (deploy.yaml): slots k / lo / hi, fine scale / on, the box edges (m, rad), the torso point"""
    k: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    scale: np.ndarray
    fine_on: bool
    enter_xy: float
    enter_yaw: float
    leave_xy: float
    leave_yaw: float
    point: np.ndarray

    @classmethod
    def from_deploy(cls, D: dict) -> "GoalSpec":
        """D = the parsed deploy.yaml; KeyError when it is not a goal-pose policy (no commands.goal_pose block)"""
        g = D["commands"]["goal_pose"]
        b = g["box"]
        spec = cls(k=np.asarray(g["slots"]["k"], F32), lo=np.asarray(g["slots"]["lo"], F32), hi=np.asarray(g["slots"]["hi"], F32),
                   scale=np.asarray(g["fine"]["scale"], F32), fine_on=bool(g["fine"]["on"]),
                   enter_xy=float(b["enter_xy"]), enter_yaw=float(b["enter_yaw"]), leave_xy=float(b["leave_xy"]),
                   leave_yaw=float(b["leave_yaw"]), point=np.asarray(g["error"]["point"], np.float64))
        assert spec.k.shape == spec.lo.shape == spec.hi.shape == spec.scale.shape == (3,), "goal_pose: three axes (x, y, yaw)"
        assert spec.leave_xy > spec.enter_xy and spec.leave_yaw > spec.enter_yaw, "goal_pose box: the leave edge must lie beyond the enter edge"
        return spec

    def describe(self) -> str:
        return (f"slots k {self.k.tolist()} lo {self.lo.tolist()} hi {self.hi.tolist()}; fine scale {np.round(self.scale, 5).tolist()} "
                f"({'on' if self.fine_on else 'OFF: zeros'}); box enter {self.enter_xy:g} m / {math.degrees(self.enter_yaw):.2f} deg, "
                f"leave {self.leave_xy:g} m / {math.degrees(self.leave_yaw):.2f} deg; point {self.point.tolist()} on torso_link")


# ── the two observation terms (float32, as the policy reads them) ──────────────────────────────────────────────────────────────
def slots(e, spec: GoalSpec) -> np.ndarray:
    """goal_slots: s = min(max(k e, lo), hi) per axis (gp_core.slots_of)"""
    e = np.asarray(e, F32)
    return np.minimum(np.maximum(e * spec.k, spec.lo), spec.hi).astype(F32)


def fine(e, spec: GoalSpec) -> np.ndarray:
    """goal_fine: f = min(max(e / scale, -1), 1) per axis (gp_core.fine_of); zeros when the policy trained with the view off"""
    e = np.asarray(e, F32)
    if not spec.fine_on:
        return np.zeros(e.shape, F32)
    return np.clip(e / spec.scale, F32(-1.0), F32(1.0)).astype(F32)


# ── the stop-stepping box (the commander's hand-over decision; never an observation) ──────────────────────────────────────────
def inside(e, prev, spec: GoalSpec):
    """gp_core.inside: enter below (enter_xy, enter_yaw), stay while below (leave_xy, leave_yaw); e (..., 3), prev bool (...)"""
    e = np.asarray(e, np.float64)
    dxy, dyaw = np.hypot(e[..., 0], e[..., 1]), np.abs(e[..., 2])
    return ((dxy < spec.enter_xy) & (dyaw < spec.enter_yaw)) | (np.asarray(prev, bool) & (dxy < spec.leave_xy) & (dyaw < spec.leave_yaw))


class Box:
    """the box with its hysteresis state, one robot. update(e) on every NEW error (a localiser / marker fix), never on a repeat of the
    held value: in training the box steps once per env step on the held e_obs, which is the same thing for a held value"""

    def __init__(self, spec: GoalSpec):
        self.spec, self.state, self.enters, self.exits = spec, False, 0, 0

    def reset(self):
        self.state = False

    def update(self, e) -> bool:
        new = bool(inside(e, self.state, self.spec))
        self.enters += int(new and not self.state)
        self.exits += int(self.state and not new)
        self.state = new
        return new


# ── frames: the torso point from what the robot measures ──────────────────────────────────────────────────────────────────────
def _quat_wxyz_to_mat(q) -> np.ndarray:
    q = np.asarray(q, np.float64)
    q = q / max(np.linalg.norm(q), 1e-9)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def torso_pose(root_pos, root_quat_wxyz, q_torso: float, point: Sequence[float]) -> np.ndarray:
    """(x, y, yaw) of the torso point from the PELVIS pose and the waist (gp_core.torso_pose): torso_link = the pelvis turned about its z
    axis by torso_joint (URDF origin 0 0 0, axis 0 0 1); point = (0, 0, 0.42333) in torso_link; yaw = torso_link's heading.
    The sim truth (rt/sim_base_pose: p, q, qj[12]) goes through this in the exam."""
    Rt = _quat_wxyz_to_mat(root_quat_wxyz) @ _rz(float(q_torso))
    p = np.asarray(root_pos, np.float64) + Rt @ np.asarray(point, np.float64)
    return np.array([p[0], p[1], math.atan2(Rt[1, 0], Rt[0, 0])])


def torso_rot(yaw: float, roll: float, pitch: float) -> np.ndarray:
    """torso_link's rotation from its heading (the localiser's, brought to the torso) and its roll / pitch (the torso IMU, which rides
    on torso_link with a zero rpy mount: LocalizationModule/config/h1_2_sensors.yaml imu_link)"""
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return _rz(yaw) @ Ry @ Rx


def point_from_sensor(p_sensor_xy, yaw_torso: float, roll: float, pitch: float, sensor_xyz: Sequence[float],
                      point: Sequence[float]) -> np.ndarray:
    """(x, y, yaw) of the torso point from the map position of a frame FIXED on torso_link at sensor_xyz (the lidar 0.04874 / 0 / 0.67980,
    the head camera 0.11109 / 0.01750 / 0.68789; (0, 0, 0) = a localiser that already reports the torso_link origin) and the torso's
    heading + tilt: p_point = p_sensor + R_torso (point - sensor_xyz), planar part. Worked: the lidar, upright, heading 0: the point lies
    0.04874 m BEHIND the reported position; 2 deg of forward pitch moves it a further (0.6798 - 0.4233) sin 2 deg = 9 mm back."""
    R = torso_rot(yaw_torso, roll, pitch)
    d = R @ (np.asarray(point, np.float64) - np.asarray(sensor_xyz, np.float64))
    return np.array([float(p_sensor_xy[0]) + d[0], float(p_sensor_xy[1]) + d[1], float(yaw_torso)])


def goal_error(p_xy, yaw: float, goal) -> np.ndarray:
    """e = (ex, ey, eyaw): the world goal (gx, gy, gyaw) seen from the pose (p, yaw), x ahead / y left (gp_core.goal_error_b)"""
    dx, dy = float(goal[0]) - float(p_xy[0]), float(goal[1]) - float(p_xy[1])
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * dx + s * dy, -s * dx + c * dy, float(wrap(float(goal[2]) - yaw))])


# ── the held error (the deploy side of gp_core.ObsModel's refresh-and-hold) ───────────────────────────────────────────────────
class HeldError:
    """The goal error as the policy reads it: refreshed when a NEW measurement arrives (a localiser fix, a marker frame), held between,
    zeros once it is older than stale_s or without a goal. Training: refreshed every U(0.10, 0.20) s and held (the robot's localiser:
    5.1 Hz = every 0.196 s); no goal = zeros (the hand-over hold). stale_s defaults to the homing's pose_stale_s 0.5 s: beyond it the
    policy stands (e = 0) and the commander's own rules (zero command, ABORT localization_lost) apply."""

    def __init__(self, stale_s: float = 0.5):
        self.stale_s = float(stale_s)
        self.e = np.zeros(3, F32)
        self.t: Optional[float] = None
        self.seq = None

    def clear(self):
        self.e, self.t, self.seq = np.zeros(3, F32), None, None

    def update(self, t: float, e, seq=None) -> bool:
        """a measurement that ARRIVED at the robot's clock t (its arrival, not its stamp: the localiser's fix is already 0.36 s old when
        it arrives, so a stamp-based age would pass 0.5 s between two 5 Hz fixes); True when it is NEW (a repeated seq is ignored)"""
        if seq is not None and seq == self.seq:
            return False
        self.e, self.t, self.seq = np.asarray(e, F32).copy(), float(t), seq
        return True

    def value(self, now: float) -> np.ndarray:
        if self.t is None or now - self.t > self.stale_s:
            return np.zeros(3, F32)
        return self.e

    def fresh(self, now: float) -> bool:
        return self.t is not None and now - self.t <= self.stale_s
