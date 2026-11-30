"""study s7 (2026-11-30): stopping + upright sideways + sim2real on s6_seed_cover -- the study gene. Design: aspired-isaac-lab
scripts/study/S7_DESIGN.md, space scripts/study/space_s7.yaml. J = the Exam #4 score in the fitted plant (operator 2026-11-30: "Should the
Exam score BE the objective?"), the mean of two seeds per setting.

PARENT = s6_seed_cover_2026-11-24 @184949 (the robot pick of 2026-11-30): study_s6(parent="t58", enc_ap_top 0.038, enc_hr_top 0.025,
enc_floor 0.020) = t58's nine s5 weights + s6's per-joint encoder ladder from +-0.015. Its ladder reached the top rung (ankle pitch 0.038)
at +1925 and held it to the end, so the centre HOLDS that rung (s7_bands.PARENT_TABLE) with the ladder removed -- the s6 convention for a
ladder parent (a resumed ladder restarts at rung 0: --resume_curriculum restores only the step counter). The centre's env.yaml therefore
differs from the milestone's in exactly: events.encoder_offset.params.offset_range_per_joint (rung 0 -> the top rung, 7 values) and
curriculum.enc_ladder (removed).

LEVERS (all keywords; the default = the parent's env):
  stop_place_w       NEW rewards.stop_place (mdp.s7.stop_place_reward, weight >= 0; 0 = absent): per touchdown at a zero command
                     exp(-|p_foot - p_nominal|^2 / sigma^2) - c, p_nominal = [0.01, +-0.16] (the parent's nominal stand)
  feet_step_price_w  rewards.feet_step_price.weight (the parent's -1.4917: 0.4 x 1.4917 = 0.60 per standing touchdown)
  stance_anchor      "hold" (the parent: feet_width_hold_standing re-anchors at every stop) | "nominal" (its anchor fixed at the nominal
                     width 0.32 m = foot_stance_tracking's +-0.16: the two stance terms agree at a stop)
  vy_roll_w          NEW rewards.vy_roll (mdp.s7.vy_roll_penalty, weight <= 0; 0 = absent): clip(|vy_cmd| / v_ref, 0, 1) x (1 - exp(-|roll| / sigma))
  enc_ap_top, enc_floor   the band (s7_bands): ankle pitch top, the floor of the other joints; hip roll fixed 0.025; None = the parent's
  plant_pin          "stock" (the parent) | "pinned" = gene_plant_pin: what the plant fits agree on AND Isaac can express -- command delay
                     2 physics steps (10 ms; plant H 9.0 ms, n3 10.4 ms), hip Coulomb friction 2 Nm (H / n3 fric_hip 1.98), torso_link
                     CoM +1.4 cm forward (H 1.32, n3 1.47 cm), torso IMU pitch -0.018 rad (H -0.0185, n3 -0.0176)
  yaw_l1_w           (added 2026-11-30 evening) rewards.track_yaw_l1.weight = the parent's LINEAR yaw-rate price |wz_cmd - wz|
                     (lm7u.track_yaw_err_l1, ungated, <= 0; the parent's -15.0, s3's strong bound). Its slope is |w| at every error size,
                     where the angular kernel's slope vanishes at e -> 0: a 0.10 rad/s turn command ignored costs 0.10 |w| /s (1.5 at -15).
                     Under the rollouts' exploration noise (yaw rate sd 0.21 rad/s, measured on the parent) its slope at the dead zone's
                     mean error 0.054 rad/s is erf(0.054 / (0.21 sqrt 2)) |w| = 0.20 |w| (test_s7_terms 7)
  stand_roll_w       (added 2026-11-30 evening) NEW rewards.stand_roll (mdp.s7.stand_roll_penalty, weight <= 0; 0 = absent): at a zero
                     command 1 - exp(-|roll| / sigma), gated 1[|cmd| < 0.03] x (1 - clip(|vy_cmd| / v_ref, 0, 1)) so that with vy_roll the
                     two scales sum to <= 1 at every step (v_ref = vy_roll_vref)
Design constants (job.fixed in the space, stated in every job; NOT levers): stop_place_sigma, stop_place_c, vy_roll_sigma, vy_roll_vref,
stand_roll_sigma.
"""
import dataclasses
import math

from isaaclab.actuators import IdealPDActuator
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg

from unitree_rl_lab.tasks.locomotion import mdp

from . import s7_bands as B7
from .lm7t_env_cfg import gene_enc_ladder_joint
from .s6_env_cfg import study_s6

S7_PARENT = dict(milestone="s6_seed_cover_2026-11-24", it=184949, task="Unitree-H1_2-LM7U")
STEP_PRICE_W0 = -1.4917                       # rewards.feet_step_price.weight in the parent's env.yaml (asserted underneath)
STOP_PLACE_SIGMA = 0.04                       # m -- OPEN (S7_DESIGN 3.1): Rule 31, MEASURED on the parent (liveness smoke 2026-11-30, 256 envs,
                                              # actor frozen): zero-command touchdowns e median 27-37 mm, p90 70-114 mm -> earned E[k] 0.43-0.57
STOP_PLACE_C = 1.0                            # OPEN: r = k - c. c = 1 makes the term a PLACEMENT PRICE (a step that lands the stance costs ~0,
                                              # one 6 cm off costs 0.89 w) that can never be farmed, so its weight can be sized for grip: an event
                                              # term is paid once per touchdown x dt 0.02, ~40x weaker than the continuous stance terms at w ~1.
                                              # c < 1 (the first proposal: a good step PAYS 1 - c) needs 0.4 |w_step| >= w (1 - c) at every corner,
                                              # which forces the step price far outside its parent's -1.49 at a grip-sized w (S7_DESIGN 3.1)
VY_ROLL_SIGMA = 0.026                         # rad (1.5 deg) -- OPEN: the laplace width; the exam's allowance for vy roll was 1.5 deg
VY_ROLL_VREF = 0.3                            # m/s -- the training box's |vy| top (commands.base_velocity.ranges.lin_vel_y +-0.3)
YAW_L1_W0 = -15.0                             # rewards.track_yaw_l1.weight in the parent's env.yaml (asserted underneath)
STAND_ROLL_SIGMA = 0.026                      # rad (1.49 deg) -- OPEN: vy_roll's width (one family). Rule 31, MEASURED on the parent (Isaac probe
                                              # 2026-11-30, zero command, pushes off, 96 envs): |roll| 0.58-0.60 deg per step (mean and noisy actor)
                                              # -> E[p] 0.29-0.30; 13 % of the slope at 0 is left at 3 deg (the exam row's zero-point line)
STAND_CMD_THR = 0.03                          # the line's standing gate (upright_bonus thr, the stand terms' cmd_thr)
PIN = dict(delay_steps=2, hip_coulomb_nm=2.0, hip_coulomb_va=0.1, torso_com_dx=0.014, imu_roll=0.0, imu_pitch=-0.018)   # OPEN: the pin
HIP_GROUPS = ("hip_yaw", "hip_pitch_roll")    # UNITREE_H1_2_CFG actuator groups of the six hip joints


def seed_cover_env(cfg):
    """the parent's env with its final rung HELD: study_s6(t58, cover genes) builds t58's env + the ladder 0.015 -> PARENT_TABLE; the
    ladder is removed and its top rung set as the band (no climb: the parent's world at iteration 0)"""
    study_s6(cfg, parent="t58", enc_ap_top=B7.S6_COVER["ap_top"], enc_hr_top=B7.S6_COVER["hr_top"], enc_floor=B7.S6_COVER["floor"])
    lad = getattr(cfg.curriculum, "enc_ladder", None)
    assert lad is not None, "[s7] study_s6 built the cover ladder underneath"
    top = dict(lad.params["levels"][-1])
    assert top == B7.PARENT_TABLE, f"[s7] the cover ladder's top rung {top} = s7_bands.PARENT_TABLE {B7.PARENT_TABLE}"
    delattr(cfg.curriculum, "enc_ladder")
    cfg.events.encoder_offset.params["offset_range_per_joint"] = dict(top)


def gene_step_price(cfg, weight: float):
    R = cfg.rewards
    assert R.feet_step_price.weight == STEP_PRICE_W0, f"[s7] feet_step_price {R.feet_step_price.weight} underneath, the parent's is {STEP_PRICE_W0}"
    assert float(weight) < 0.0, f"[s7] feet_step_price_w is a price (< 0), got {weight}"
    R.feet_step_price.weight = float(weight)


def gene_stance_nominal(cfg):
    """stance_anchor 'nominal': feet_width_hold_standing -> mdp.feet_width_hold_nominal, target = the nominal stand width (2 x 0.16)"""
    R = cfg.rewards
    t = R.feet_width_hold_standing
    assert t.func is mdp.feet_width_hold_standing and t.weight == 3.0 and t.params["std"] == 0.03, "[s7] lm7j's feet_width_hold_standing 3.0 @ .03 underneath"
    ns = [list(x) for x in R.foot_stance_tracking.params["nominal_stand"]]
    assert ns == [list(x) for x in mdp.S7_NOMINAL_STAND], f"[s7] foot_stance_tracking nominal_stand {ns} underneath"
    t.func = mdp.feet_width_hold_nominal
    t.params["target"] = round(ns[0][1] - ns[1][1], 6)                       # 0.16 - (-0.16) = 0.32 m
    print(f"[s7] stance_anchor nominal: feet_width_hold_standing anchored at {t.params['target']} m (not the width of the last stop)", flush=True)


def gene_stop_place(cfg, weight: float, sigma: float = STOP_PLACE_SIGMA, c: float = STOP_PLACE_C):
    R = cfg.rewards
    assert getattr(R, "stop_place", None) is None, "[s7] rewards.stop_place already exists"
    assert float(weight) > 0.0 and 0.005 <= float(sigma) <= 0.2 and 0.0 <= float(c) <= 1.0, f"[s7] stop_place w {weight} > 0, sigma {sigma}, c {c}"
    assert R.feet_step_price.params["cmd_thr"] == 0.03, "[s7] the step price's standing gate .03 (the same gate here)"
    feet = list(mdp.S7_FEET)
    R.stop_place = RewTerm(func=mdp.stop_place_reward, weight=float(weight),
                           params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=feet, preserve_order=True),
                                   "asset_cfg": SceneEntityCfg("robot", body_names=feet, preserve_order=True),
                                   "sigma": float(sigma), "c": float(c), "nominal": tuple(tuple(x) for x in mdp.S7_NOMINAL_STAND),
                                   "command_name": "base_velocity", "cmd_thr": 0.03})
    print(f"[s7] rewards.stop_place: w {float(weight):g}, sigma {1e3 * float(sigma):g} mm, c {float(c):g} (per touchdown: a perfect one "
          f"{float(weight) * (1 - float(c)):+.3f}, one 6 cm off {float(weight) * (0.1054 - float(c)):+.3f}; the step price {-0.4 * abs(R.feet_step_price.weight):+.3f}; "
          f"each x dt in the return)", flush=True)


def gene_vy_roll(cfg, weight: float, sigma: float = VY_ROLL_SIGMA, v_ref: float = VY_ROLL_VREF):
    R = cfg.rewards
    assert getattr(R, "vy_roll", None) is None, "[s7] rewards.vy_roll already exists"
    assert float(weight) < 0.0 and 0.002 <= float(sigma) <= 0.2 and 0.05 <= float(v_ref) <= 1.0, f"[s7] vy_roll w {weight} < 0, sigma {sigma}, v_ref {v_ref}"
    R.vy_roll = RewTerm(func=mdp.vy_roll_penalty, weight=float(weight),
                        params={"asset_cfg": SceneEntityCfg("robot"), "sigma": float(sigma), "v_ref": float(v_ref), "command_name": "base_velocity"})
    print(f"[s7] rewards.vy_roll: w {float(weight):g}, sigma {float(sigma):g} rad, v_ref {float(v_ref):g} m/s", flush=True)


def gene_yaw_l1(cfg, weight: float):
    """rewards.track_yaw_l1.weight: the parent's linear yaw-rate price |wz_cmd - wz| (lm7u.track_yaw_err_l1, ungated, never pays)"""
    t = cfg.rewards.track_yaw_l1
    assert t.func is mdp.track_yaw_err_l1 and t.weight == YAW_L1_W0, \
        f"[s7] track_yaw_l1 = track_yaw_err_l1 at {YAW_L1_W0} underneath, got {getattr(t.func, '__name__', t.func)} at {t.weight}"
    assert float(weight) < 0.0, f"[s7] yaw_l1_w is a price (< 0), got {weight}"
    t.weight = float(weight)
    print(f"[s7] rewards.track_yaw_l1: w {YAW_L1_W0:g} -> {float(weight):g} (a 0.10 rad/s turn command ignored costs {0.1 * abs(float(weight)):.2f} /s, "
          f"the parent {0.1 * abs(YAW_L1_W0):.2f})", flush=True)


def gene_stand_roll(cfg, weight: float, sigma: float = STAND_ROLL_SIGMA, v_ref: float = VY_ROLL_VREF):
    R = cfg.rewards
    assert getattr(R, "stand_roll", None) is None, "[s7] rewards.stand_roll already exists"
    assert float(weight) < 0.0 and 0.002 <= float(sigma) <= 0.2 and 0.05 <= float(v_ref) <= 1.0, f"[s7] stand_roll w {weight} < 0, sigma {sigma}, v_ref {v_ref}"
    assert R.upright_bonus.params["thr"] == STAND_CMD_THR, f"[s7] the stand gate {STAND_CMD_THR} = upright_bonus's thr underneath"
    R.stand_roll = RewTerm(func=mdp.stand_roll_penalty, weight=float(weight),
                           params={"asset_cfg": SceneEntityCfg("robot"), "sigma": float(sigma), "cmd_thr": STAND_CMD_THR, "v_ref": float(v_ref),
                                   "command_name": "base_velocity"})
    p = 1.0 - math.exp(-math.radians(2.65) / float(sigma))
    print(f"[s7] rewards.stand_roll: w {float(weight):g}, sigma {float(sigma):g} rad, gate |cmd| < {STAND_CMD_THR} x (1 - |vy_cmd| / {float(v_ref):g}) "
          f"(a 2.65 deg stand costs {abs(float(weight)) * p:.2f} /s)", flush=True)


def gene_s7_band(cfg, ap_top=None, floor=None):
    """the band genes (s7_bands.plan): nothing moves -> the parent's held top rung; narrowing -> the table held; widening -> the narrowed
    table at iteration 0 + lm7t's per-joint ladder to the target, timed from the parent's pick"""
    t, held, rungs = B7.plan(ap_top, floor)
    if not B7.moves(t):
        return None
    ev = cfg.events.encoder_offset
    assert ev.params["offset_range_per_joint"] == B7.PARENT_TABLE, "[s7] the parent's top rung held underneath"
    ev.params["offset_range_per_joint"] = dict(held)
    if rungs:
        gene_enc_ladder_joint(cfg, rungs, parent_it=S7_PARENT["it"])
    print(f"[s7] encoder band {B7.PARENT_TABLE} -> {t} (sum b^2 {B7.sum_b2(t) * 1e3:.2f}e-3): held at it 0 {held}"
          + (f", then {len(rungs) - 1} rung(s)" if rungs else ", no ladder"), flush=True)
    return t


def gene_plant_pin(cfg, delay_steps: int = PIN["delay_steps"], hip_coulomb_nm: float = PIN["hip_coulomb_nm"],
                   hip_coulomb_va: float = PIN["hip_coulomb_va"], torso_com_dx: float = PIN["torso_com_dx"], imu_roll: float = PIN["imu_roll"],
                   imu_pitch: float = PIN["imu_pitch"]):
    """the pinned plant: every actuator group -> CoulombDelayedPDActuatorCfg (same gains / limits / armature, command delay delay_steps
    physics steps), the hip groups with a Coulomb friction hip_coulomb_nm; a startup event shifts torso_link's CoM by torso_com_dx (its
    own frame, + forward); the POLICY's gravity + gyro read through the IMU mount (the critic keeps the truth)"""
    robot = cfg.scene.robot
    assert 0 <= int(delay_steps) <= 4 and 0.0 <= float(hip_coulomb_nm) <= 5.0 and abs(float(torso_com_dx)) <= 0.03 \
        and abs(float(imu_pitch)) <= 0.035 and abs(float(imu_roll)) <= 0.035, f"[s7] plant pin out of the fits' ranges: {locals()}"
    assert set(HIP_GROUPS) <= set(robot.actuators), f"[s7] hip actuator groups {HIP_GROUPS} in {sorted(robot.actuators)}"
    for name, a in list(robot.actuators.items()):
        assert a.class_type is IdealPDActuator, f"[s7] actuator {name}: IdealPDActuator underneath, got {a.class_type}"
        kw = {f.name: getattr(a, f.name) for f in dataclasses.fields(a) if f.name != "class_type"}
        robot.actuators[name] = mdp.CoulombDelayedPDActuatorCfg(**kw, min_delay=int(delay_steps), max_delay=int(delay_steps),
                                                                coulomb_nm=float(hip_coulomb_nm) if name in HIP_GROUPS else 0.0,
                                                                coulomb_va=float(hip_coulomb_va))
    assert getattr(cfg.events, "s7_torso_com", None) is None, "[s7] events.s7_torso_com already exists"
    cfg.events.s7_torso_com = EventTerm(func=mdp.randomize_rigid_body_com, mode="startup",
                                        params={"com_range": {"x": (float(torso_com_dx), float(torso_com_dx))},
                                                "asset_cfg": SceneEntityCfg("robot", body_names="torso_link")})
    P = cfg.observations.policy
    assert P.projected_gravity.func is mdp.projected_gravity and P.base_ang_vel.func is mdp.base_ang_vel, "[s7] isaaclab's gravity / gyro underneath"
    for term, fn in ((P.projected_gravity, mdp.projected_gravity_imu_mount), (P.base_ang_vel, mdp.base_ang_vel_imu_mount)):
        term.func = fn
        term.params = {**(term.params or {}), "roll": float(imu_roll), "pitch": float(imu_pitch)}
    print(f"[s7] plant PINNED: command delay {int(delay_steps)} physics steps ({int(delay_steps) * cfg.sim.dt * 1e3:.0f} ms) on "
          f"{len(robot.actuators)} groups, hip Coulomb {float(hip_coulomb_nm):g} Nm (tanh, va {float(hip_coulomb_va):g} rad/s), torso CoM "
          f"{1e3 * float(torso_com_dx):+.0f} mm x, IMU mount roll {float(imu_roll):+g} / pitch {float(imu_pitch):+g} rad (policy obs only)", flush=True)


def study_s7(cfg, stop_place_w=0.0, feet_step_price_w=None, stance_anchor="hold", vy_roll_w=0.0, enc_ap_top=None, enc_floor=None,
             plant_pin="stock", stop_place_sigma=STOP_PLACE_SIGMA, stop_place_c=STOP_PLACE_C, vy_roll_sigma=VY_ROLL_SIGMA,
             vy_roll_vref=VY_ROLL_VREF, yaw_l1_w=None, stand_roll_w=0.0, stand_roll_sigma=STAND_ROLL_SIGMA):
    """the parent's env (s6_seed_cover, its top rung held) + the s7 levers. Every lever at its default = the parent's env (up to the held
    rung, see the module docstring)."""
    assert stance_anchor in ("hold", "nominal") and plant_pin in ("stock", "pinned"), f"[s7] stance_anchor {stance_anchor!r}, plant_pin {plant_pin!r}"
    seed_cover_env(cfg)
    if feet_step_price_w is not None and float(feet_step_price_w) != STEP_PRICE_W0:
        gene_step_price(cfg, feet_step_price_w)
    if stance_anchor == "nominal":
        gene_stance_nominal(cfg)
    if float(stop_place_w) != 0.0:
        gene_stop_place(cfg, stop_place_w, stop_place_sigma, stop_place_c)
    if float(vy_roll_w) != 0.0:
        gene_vy_roll(cfg, vy_roll_w, vy_roll_sigma, vy_roll_vref)
    if yaw_l1_w is not None and float(yaw_l1_w) != YAW_L1_W0:
        gene_yaw_l1(cfg, yaw_l1_w)
    if float(stand_roll_w) != 0.0:
        gene_stand_roll(cfg, stand_roll_w, stand_roll_sigma, vy_roll_vref)   # the SAME v_ref as vy_roll: their scales sum to <= 1
    gene_s7_band(cfg, enc_ap_top, enc_floor)
    if plant_pin == "pinned":
        gene_plant_pin(cfg)
    assert cfg.observations.policy.joint_pos_rel.func is mdp.joint_pos_rel_encoder, "[s7] the policy reads the encoder frame"
