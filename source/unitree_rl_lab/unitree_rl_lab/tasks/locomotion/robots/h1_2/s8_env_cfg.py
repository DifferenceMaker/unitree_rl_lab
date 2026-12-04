"""study s8 (2026-12-04): sim2real -- domain randomisation over the plant parameters the robot-to-sim fits found -- plus the posture /
width / low-command reward levers, on s7_t27_a (the robot test of 2026-12-03). Design: aspired-isaac-lab scripts/study/S8_DESIGN.md,
space space_s8.yaml. J = the Exam #5 score of ONE run per setting (decided 2026-12-05; the top settings are confirmed at two more seeds).

PARENT = s7_t27_a_2026-12-02 @188948 = study_s7(overrides.json below) on s6_seed_cover. study_s8 FIRST re-applies the parent exactly
(Rule 36: terms do not travel with a checkpoint), so study_s8 with every keyword at its default builds the parent's params/env.yaml
with NO difference (incl. its 2-rung encoder ladder: rung 0 = floor 0.020, rung 1 = floor 0.0232, ankle pitch 0.0323 throughout).

REWARD / POSTURE LEVERS (S8_DESIGN 5; default = the parent's value, the term untouched):
  walk_nominal_y   foot_stance_tracking nominal_walk = ((0, +y), (0, -y))                       parent 0.10
  width_target     feet_width_walking target (m)                                                parent 0.30
  width_std        feet_width_walking std (m)                                                   parent 0.06
  near_walk        feet_too_near threshold_walk (m)                                             parent 0.24
  lin_cref         track_lin_vel_xy cref (the command-relative kernel band)                     parent 0.1005
  ang_cref         track_ang_vel_z cref                                                         parent 0.0857
  lin_l1_w         NEW rewards.track_lin_l1 = lm7u.track_lin_err_l1 |v_xy,cmd - v_xy| (< 0)      parent absent (0)
  pose_legs_w      NEW rewards.standing_pose_legs = mdp.s8.standing_pose_legs_bonus (> 0): the legs + torso  parent absent (0)
                   near their defaults at a ZERO command, std 0.15 (replaces the lever pose_std of 2026-12-04: the parent's
                   standing_pose sums over all 27 joints, arms included, and is dead when sharpened -- mdp/s8.py)
  torso_dev_w      joint_deviation_torso weight (L1, < 0)                                       parent -0.75
  stance_anchor    s7's categorical, passed to study_s7                                         parent "hold"

PLANT DR LEVERS (replacing s7's categorical plant_pin; a scale s in [0, 1], 0 = off = nothing in the env changes, bound(s) = stock +
s (full - stock); the numbers: s8_ranges.py; the mechanisms: mdp/s8.py):
  dr_gain       events.s8_gain (reset): kp AND kd x g per env per leg joint; hip 0.95-1.15, knee 0.80-1.30, ankle 0.80-1.10 at s = 1
  dr_fric       every actuator group -> mdp.S8PlantActuatorCfg (coulomb on the 5 leg groups) + events.s8_fric (reset): Coulomb Fs ~
                U(0, s Fmax) per env per leg joint, Fmax hip yaw 2.0 / pitch 3.0 / roll 4.0, knee 1.2, ankle 1.6 Nm
  dr_delay      every actuator group -> mdp.S8PlantActuatorCfg (max_delay_steps 3 s) + events.s8_delay (reset): one fractional delay
                d ~ U(0, 3 s) physics steps per env, shared by all groups (dt 0.005: 0-15 ms at s = 1)
  dr_com        events.s8_torso_com_mass (startup): torso_link CoM + (U(0, 0.03 s), U(-0.01 s, 0.01 s)) m, mass x U(1 - 0.07 s, 1)
  dr_enc_ankle  the encoder band's ankle roll / pitch target -> h + s (0.05 - h) from the parent's top rung (0.0232 / 0.0323),
                reached through a NEW per-joint ladder (<= x1.25 per rung, rung 0 = the parent's world; no promotion before
                188948 + 400 it): the parent's ladder writes its rungs into the event at the first curriculum call, so a wider
                event table alone would be overwritten at once -- the widening has to live in the ladder
  dr_misc       events.s8_leg_armature (startup): leg armature x U(1, 1 + 0.2 s); events.s8_imu_mount (reset): IMU mount roll
                U(-0.005 s, 0.005 s), pitch U(-0.035 s, 0) rad; the POLICY's projected_gravity / base_ang_vel read through it
Left and right are drawn independently wherever a group has joints (gain, friction, armature, encoder). The ranges are mirror-symmetric
(the same range left and right; CoM y and IMU roll centred on 0), so the plant DISTRIBUTION stays mirror-symmetric and the parent's
mirror loss (symmetry_cfg use_mirror_loss, coeff 0.1, mirror_h1_2_walk by obs-term NAME) stays consistent: no obs term is added or
renamed, the actor sees no plant parameter, and a symmetric policy remains the optimum under a symmetric distribution. A fixed L/R
asymmetry of the robot (knee L x0.8 / R x1.2, the right slide) is therefore something the policy is made ROBUST to, not something it
learns to compensate.

The s7 settings of the parent (job.fixed in the space) are keywords here too, default = the parent's (overrides.json).
"""
import dataclasses

from isaaclab.actuators import IdealPDActuator
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg

from unitree_rl_lab.tasks.locomotion import mdp

from . import s8_ranges as R8
from .lm7t_env_cfg import gene_enc_ladder_joint
from .s7_env_cfg import study_s7

S8_PARENT = dict(milestone="s7_t27_a_2026-12-02", it=188948, task="Unitree-H1_2-LM7U")
S7_OF_PARENT = dict(stop_place_w=46.0521, feet_step_price_w=-3.4692, vy_roll_w=-0.9802, yaw_l1_w=-35.0771, stand_roll_w=-0.5,
                    enc_ap_top=0.0323, enc_floor=0.0232, stop_place_sigma=0.04, stop_place_c=1.0, vy_roll_sigma=0.026, vy_roll_vref=0.3,
                    stand_roll_sigma=0.026)                       # = milestone_checkpoints/s7_t27_a_2026-12-02/overrides.json (+ plant_pin stock)
P0 = dict(walk_nominal_y=0.10, width_target=0.30, width_std=0.06, near_walk=0.24, lin_cref=0.1005, ang_cref=0.0857, lin_l1_w=0.0,
          pose_legs_w=0.0, torso_dev_w=-0.75)                         # the parent's env.yaml values (each asserted underneath before a move)
LEG_GROUPS = ("hip_yaw", "hip_pitch_roll", "knee", "ankle_pitch", "ankle_roll")   # UNITREE_H1_2 actuator groups of the 12 leg joints


def _same(a, b) -> bool:
    return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(b)))


def _param(cfg, term: str, key: str, value, p0: float, lo: float, hi: float, lever: str, unit: str = "m"):
    """one reward parameter: the parent's value p0 asserted underneath, value inside [lo, hi]"""
    t = getattr(cfg.rewards, term)
    assert _same(t.params[key], p0), f"[s8] rewards.{term}.params.{key} = the parent's {p0} underneath, got {t.params[key]}"
    assert lo <= float(value) <= hi, f"[s8] {lever} {value} outside [{lo}, {hi}]"
    t.params[key] = float(value)
    print(f"[s8] {lever}: rewards.{term}.params.{key} {p0:g} -> {float(value):g} {unit}", flush=True)


def gene_walk_nominal_y(cfg, y: float):
    t = cfg.rewards.foot_stance_tracking
    nw = [[float(a) for a in p] for p in t.params["nominal_walk"]]
    y0 = P0["walk_nominal_y"]
    assert nw == [[0.0, y0], [0.0, -y0]], f"[s8] foot_stance_tracking nominal_walk {nw} underneath"
    assert 0.05 <= float(y) <= 0.20, f"[s8] walk_nominal_y {y} outside [0.05, 0.20]"
    t.params["nominal_walk"] = [[0.0, float(y)], [0.0, -float(y)]]
    print(f"[s8] walk_nominal_y: foot_stance_tracking nominal_walk (0, +-{y0:g}) -> (0, +-{float(y):g}) m (walking width target "
          f"{2 * float(y):.2f} m)", flush=True)


def gene_lin_l1(cfg, weight: float):
    R = cfg.rewards
    assert getattr(R, "track_lin_l1", None) is None, "[s8] rewards.track_lin_l1 absent on the parent"
    assert -20.0 <= float(weight) < 0.0, f"[s8] lin_l1_w is a price in [-20, 0), got {weight}"
    R.track_lin_l1 = RewTerm(func=mdp.track_lin_err_l1, weight=float(weight), params={"command_name": "base_velocity"})
    print(f"[s8] lin_l1_w: NEW rewards.track_lin_l1 = |v_xy,cmd - v_xy| at w {float(weight):g} (a 0.05 m/s crab costs "
          f"{0.05 * abs(float(weight)):.2f} /s)", flush=True)


POSE_LEGS_STD = 0.15                                               # rad: the kernel earns ~0.45 at the parent's rest (mdp/s8.py)
POSE_LEGS_JOINTS = [".*_hip_.*_joint", ".*_knee_joint", ".*_ankle_.*_joint", "torso_joint"]   # = stance_bonus_legs_torso's joints


def gene_pose_legs(cfg, weight: float):
    R = cfg.rewards
    assert getattr(R, "standing_pose_legs", None) is None, "[s8] rewards.standing_pose_legs absent on the parent"
    assert list(R.stance_bonus_legs_torso.params["asset_cfg"].joint_names) == POSE_LEGS_JOINTS, "[s8] the legs + torso joint set underneath"
    assert _same(R.standing_pose.params["cmd_thr"], 0.03), "[s8] the parent's standing gate 0.03 underneath"
    assert 0.0 < float(weight) <= 20.0, f"[s8] pose_legs_w is an income in (0, 20], got {weight}"
    R.standing_pose_legs = RewTerm(func=mdp.standing_pose_legs_bonus, weight=float(weight),
                                   params={"std": POSE_LEGS_STD, "asset_cfg": SceneEntityCfg("robot", joint_names=list(POSE_LEGS_JOINTS)),
                                           "command_name": "base_velocity", "cmd_thr": 0.03})
    print(f"[s8] pose_legs_w: NEW rewards.standing_pose_legs = exp(-sum_legs+torso (q - q0)^2 / {POSE_LEGS_STD}^2) at a zero command, "
          f"w {float(weight):g} (a stand 0.018 rad^2 off earns {float(weight) * 0.45:.2f} /s while standing)", flush=True)


def gene_torso_dev(cfg, weight: float):
    t = cfg.rewards.joint_deviation_torso
    assert t.func is mdp.joint_deviation_l1 and _same(t.weight, P0["torso_dev_w"]), f"[s8] joint_deviation_torso L1 at {P0['torso_dev_w']} underneath"
    assert -20.0 <= float(weight) < 0.0, f"[s8] torso_dev_w is a price in [-20, 0), got {weight}"
    t.weight = float(weight)
    print(f"[s8] torso_dev_w: rewards.joint_deviation_torso {P0['torso_dev_w']:g} -> {float(weight):g} (a 4 deg torso offset costs "
          f"{0.0698 * abs(float(weight)):.2f} /s)", flush=True)


# ── the plant DR genes ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
def _plant_actuators(cfg):
    """every actuator group -> S8PlantActuatorCfg (same gains / limits / armature; delay and friction OFF) once; idempotent"""
    robot = cfg.scene.robot
    assert set(LEG_GROUPS) <= set(robot.actuators), f"[s8] leg actuator groups {LEG_GROUPS} in {sorted(robot.actuators)}"
    for name, a in list(robot.actuators.items()):
        if isinstance(a, mdp.S8PlantActuatorCfg):
            continue
        assert a.class_type is IdealPDActuator, f"[s8] actuator {name}: IdealPDActuator underneath, got {a.class_type}"
        kw = {f.name: getattr(a, f.name) for f in dataclasses.fields(a) if f.name != "class_type"}
        robot.actuators[name] = mdp.S8PlantActuatorCfg(**kw, physics_dt=float(cfg.sim.dt))
    return robot.actuators


def gene_dr_gain(cfg, s: float):
    rng = R8.gain_ranges(s)
    ev = cfg.events.randomize_motor_strength
    assert ev.mode == "reset" and tuple(ev.params["stiffness_distribution_params"]) == (1.0, 1.0) \
        and tuple(ev.params["damping_distribution_params"]) == (1.0, 1.0), "[s8] the trunk's gain event at scale 1 underneath (it resets to default first)"
    assert getattr(cfg.events, "s8_gain", None) is None, "[s8] events.s8_gain already exists"
    cfg.events.s8_gain = EventTerm(func=mdp.s8_randomize_motor_gain, mode="reset", params={"scale_range_per_joint": rng})
    print(f"[s8] dr_gain {s:g}: actuator kp AND kd x U(lo, hi) per env per leg joint at every reset: "
          + ", ".join(f"{j} {lo:g}-{hi:g}" for j, (lo, hi) in rng.items()), flush=True)


def gene_dr_fric(cfg, s: float):
    fmax = R8.fric_max(s)
    acts = _plant_actuators(cfg)
    for g in LEG_GROUPS:
        acts[g].coulomb = True
        acts[g].coulomb_va = R8.FRIC_VA
    assert getattr(cfg.events, "s8_fric", None) is None, "[s8] events.s8_fric already exists"
    cfg.events.s8_fric = EventTerm(func=mdp.s8_randomize_coulomb, mode="reset", params={"fs_max_per_joint": fmax})
    print(f"[s8] dr_fric {s:g}: Coulomb friction Fs ~ U(0, Fmax) per env per leg joint at every reset (tanh, va {R8.FRIC_VA:g} rad/s, capped "
          f"at armature |qd| / dt): " + ", ".join(f"{j} {f:g} Nm" for j, f in fmax.items()), flush=True)


def gene_dr_delay(cfg, s: float):
    dmax = R8.delay_max(s)
    for a in _plant_actuators(cfg).values():
        a.max_delay_steps = dmax
    assert getattr(cfg.events, "s8_delay", None) is None, "[s8] events.s8_delay already exists"
    cfg.events.s8_delay = EventTerm(func=mdp.s8_randomize_delay, mode="reset", params={"max_steps": dmax})
    print(f"[s8] dr_delay {s:g}: command delay d ~ U(0, {dmax:g}) physics steps (0-{dmax * cfg.sim.dt * 1e3:.1f} ms) per env at every reset, "
          f"fractional, the same d on all {len(cfg.scene.robot.actuators)} groups", flush=True)


def gene_dr_com(cfg, s: float):
    com, mass = R8.com_ranges(s)
    assert getattr(cfg.events, "s8_torso_com_mass", None) is None, "[s8] events.s8_torso_com_mass already exists"
    ab = cfg.events.add_base_mass
    assert ab.mode == "startup" and tuple(ab.params["mass_distribution_params"]) == (0.0, 0.0), "[s8] the trunk's torso mass event adds 0 underneath"
    cfg.events.s8_torso_com_mass = EventTerm(func=mdp.s8_randomize_torso_com_mass, mode="startup",
                                             params={"asset_cfg": SceneEntityCfg("robot", body_names="torso_link"), "com_range": com,
                                                     "mass_scale": mass})
    print(f"[s8] dr_com {s:g}: torso_link CoM + U{com['x']} m x, U{com['y']} m y, mass x U{mass} per env at startup", flush=True)


def gene_dr_enc_ankle(cfg, s: float, ap_top: float, floor: float):
    """the ankle roll / pitch targets widened through a NEW per-joint ladder from the parent's rung 0 (module doc)"""
    tgt, held, rungs = R8.enc_plan(s, ap_top, floor)
    ev = cfg.events.encoder_offset
    lad = getattr(cfg.curriculum, "enc_ladder", None)
    t7, h7, r7 = R8.B7.plan(ap_top, floor)
    assert ev.params["offset_range_per_joint"] == h7 == held, f"[s8] the event's table = s7's held rung 0 {h7} underneath"
    if r7:
        assert lad is not None and [dict(x) for x in lad.params["levels"]] == [dict(x) for x in r7], "[s8] s7's ladder underneath"
        delattr(cfg.curriculum, "enc_ladder")
    gene_enc_ladder_joint(cfg, rungs, parent_it=S8_PARENT["it"])
    print(f"[s8] dr_enc_ankle {s:g}: encoder target ankle pitch {t7[R8.AP]:g} -> {tgt[R8.AP]:g}, ankle roll {t7[R8.AR]:g} -> {tgt[R8.AR]:g} rad "
          f"(sum b^2 {R8.sum_b2(t7) * 1e3:.2f}e-3 -> {R8.sum_b2(tgt) * 1e3:.2f}e-3; enc03 broke training at 11.7e-3); ladder {len(rungs) - 1} rung(s) "
          f"from the parent's rung 0, no promotion before {S8_PARENT['it']} + 400", flush=True)


def gene_dr_misc(cfg, s: float):
    arm, imu = R8.misc_ranges(s)
    for k in ("s8_leg_armature", "s8_imu_mount"):
        assert getattr(cfg.events, k, None) is None, f"[s8] events.{k} already exists"
    cfg.events.s8_leg_armature = EventTerm(func=mdp.s8_randomize_leg_armature, mode="startup",
                                           params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(R8.LEG_JOINTS)), "scale_range": arm})
    cfg.events.s8_imu_mount = EventTerm(func=mdp.s8_randomize_imu_mount, mode="reset",
                                        params={"roll_range": imu["roll"], "pitch_range": imu["pitch"]})
    P = cfg.observations.policy
    assert P.projected_gravity.func is mdp.projected_gravity and P.base_ang_vel.func is mdp.base_ang_vel, "[s8] isaaclab's gravity / gyro underneath"
    assert not P.projected_gravity.params and not P.base_ang_vel.params, "[s8] no params on the policy's gravity / gyro underneath"
    P.projected_gravity.func = mdp.projected_gravity_imu_mount_env
    P.base_ang_vel.func = mdp.base_ang_vel_imu_mount_env
    print(f"[s8] dr_misc {s:g}: leg armature x U{arm} per env per joint at startup; IMU mount roll U{imu['roll']}, pitch U{imu['pitch']} rad "
          f"per env at every reset (the POLICY's gravity / gyro; the critic keeps the truth)", flush=True)


def study_s8(cfg, walk_nominal_y=P0["walk_nominal_y"], width_target=P0["width_target"], width_std=P0["width_std"], near_walk=P0["near_walk"],
             lin_cref=P0["lin_cref"], ang_cref=P0["ang_cref"], lin_l1_w=P0["lin_l1_w"], pose_legs_w=P0["pose_legs_w"], torso_dev_w=P0["torso_dev_w"],
             stance_anchor="hold", dr_gain=0.0, dr_fric=0.0, dr_delay=0.0, dr_com=0.0, dr_enc_ankle=0.0, dr_misc=0.0,
             stop_place_w=S7_OF_PARENT["stop_place_w"], feet_step_price_w=S7_OF_PARENT["feet_step_price_w"], vy_roll_w=S7_OF_PARENT["vy_roll_w"],
             yaw_l1_w=S7_OF_PARENT["yaw_l1_w"], stand_roll_w=S7_OF_PARENT["stand_roll_w"], enc_ap_top=S7_OF_PARENT["enc_ap_top"],
             enc_floor=S7_OF_PARENT["enc_floor"], stop_place_sigma=S7_OF_PARENT["stop_place_sigma"], stop_place_c=S7_OF_PARENT["stop_place_c"],
             vy_roll_sigma=S7_OF_PARENT["vy_roll_sigma"], vy_roll_vref=S7_OF_PARENT["vy_roll_vref"],
             stand_roll_sigma=S7_OF_PARENT["stand_roll_sigma"]):
    """the parent's env (study_s7 at s7_t27_a's overrides) + the s8 levers. Every keyword at its default = the parent's env.yaml."""
    dr = {k: R8.check_scale(k, v) for k, v in dict(dr_gain=dr_gain, dr_fric=dr_fric, dr_delay=dr_delay, dr_com=dr_com,
                                                     dr_enc_ankle=dr_enc_ankle, dr_misc=dr_misc).items()}
    study_s7(cfg, stop_place_w=stop_place_w, feet_step_price_w=feet_step_price_w, stance_anchor=stance_anchor, vy_roll_w=vy_roll_w,
             yaw_l1_w=yaw_l1_w, stand_roll_w=stand_roll_w, enc_ap_top=enc_ap_top, enc_floor=enc_floor, plant_pin="stock",
             stop_place_sigma=stop_place_sigma, stop_place_c=stop_place_c, vy_roll_sigma=vy_roll_sigma, vy_roll_vref=vy_roll_vref,
             stand_roll_sigma=stand_roll_sigma)
    moved = {k: v for k, v in dict(stop_place_w=stop_place_w, feet_step_price_w=feet_step_price_w, vy_roll_w=vy_roll_w, yaw_l1_w=yaw_l1_w,
                                   stand_roll_w=stand_roll_w, enc_ap_top=enc_ap_top, enc_floor=enc_floor, stop_place_sigma=stop_place_sigma,
                                   stop_place_c=stop_place_c, vy_roll_sigma=vy_roll_sigma, vy_roll_vref=vy_roll_vref,
                                   stand_roll_sigma=stand_roll_sigma).items() if not _same(v, S7_OF_PARENT[k])}
    print(f"[s8] the parent s7_t27_a re-applied (study_s7, stance_anchor {stance_anchor!r}, plant stock)"
          + (f"; s7 settings OFF the parent's: {moved}" if moved else ""), flush=True)
    # reward / posture levers
    if not _same(walk_nominal_y, P0["walk_nominal_y"]):
        gene_walk_nominal_y(cfg, walk_nominal_y)
    if not _same(width_target, P0["width_target"]):
        _param(cfg, "feet_width_walking", "target", width_target, P0["width_target"], 0.25, 0.40, "width_target")
    if not _same(width_std, P0["width_std"]):
        _param(cfg, "feet_width_walking", "std", width_std, P0["width_std"], 0.02, 0.10, "width_std")
    if not _same(near_walk, P0["near_walk"]):
        _param(cfg, "feet_too_near", "threshold_walk", near_walk, P0["near_walk"], 0.18, 0.32, "near_walk")
    if not _same(lin_cref, P0["lin_cref"]):
        _param(cfg, "track_lin_vel_xy", "cref", lin_cref, P0["lin_cref"], 0.05, 0.30, "lin_cref", "m/s")
    if not _same(ang_cref, P0["ang_cref"]):
        _param(cfg, "track_ang_vel_z", "cref", ang_cref, P0["ang_cref"], 0.05, 0.30, "ang_cref", "rad/s")
    if float(lin_l1_w) != 0.0:
        gene_lin_l1(cfg, lin_l1_w)
    if float(pose_legs_w) != 0.0:
        gene_pose_legs(cfg, pose_legs_w)
    if not _same(torso_dev_w, P0["torso_dev_w"]):
        gene_torso_dev(cfg, torso_dev_w)
    # plant DR levers
    if dr["dr_gain"]:
        gene_dr_gain(cfg, dr["dr_gain"])
    if dr["dr_fric"]:
        gene_dr_fric(cfg, dr["dr_fric"])
    if dr["dr_delay"]:
        gene_dr_delay(cfg, dr["dr_delay"])
    if dr["dr_com"]:
        gene_dr_com(cfg, dr["dr_com"])
    if dr["dr_enc_ankle"]:
        gene_dr_enc_ankle(cfg, dr["dr_enc_ankle"], enc_ap_top, enc_floor)
    if dr["dr_misc"]:
        gene_dr_misc(cfg, dr["dr_misc"])
    if not any(dr.values()):
        print("[s8] plant DR: all six groups OFF (the parent's plant)", flush=True)
    assert cfg.observations.policy.joint_pos_rel.func is mdp.joint_pos_rel_encoder, "[s8] the policy reads the encoder frame"
