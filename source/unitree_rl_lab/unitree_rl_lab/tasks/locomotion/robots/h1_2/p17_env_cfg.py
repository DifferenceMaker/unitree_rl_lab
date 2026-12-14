"""p17 (2026-12-14): the BALANCE wave from bal1_t29 -- observation history, a wider encoder-offset LADDER with a stillness gate, the
offsets as privileged critic inputs, the walk -> balance handover bank, ADR over the stick friction. ONE composable gene, every option
OFF = study_bal1 (the parent's own call) bit for bit:

    study_p17(cfg, <bal1_t29's study_bal1 keywords>)                                  = study_bal1(cfg, ...): p17_ctrl
    study_p17(cfg, ..., history_length=5)                                            + the policy's last 5 frames (87 -> 435 inputs)
    study_p17(cfg, ..., enc_ladder=True)                                             + the BASE encoder ladder 0.010 -> the walk's own
                                                                                       ladder top (sr1_stick_hist_adr; 9 rungs)
    study_p17(cfg, ..., enc_ladder=True, enc_top="mid")                              the same rungs continued to ENC_MID_TOP (12 rungs)
    study_p17(cfg, ..., enc_ladder=True, enc_top="hi")                               ... and on to 1.5 x ENC_MID_TOP (14 rungs)
    study_p17(cfg, ..., imu_mount=True)                                              + the walk's IMU mount error on the policy's
                                                                                       gravity / gyro (sr1_stick_hist_adr's values)
    study_p17(cfg, ..., enc_ladder=True, critic_offset=True)                         + the 13 drawn offsets LAST in the critic (117 -> 130;
                                                                                       warm start = the padded transplant, see below)
    study_p17(cfg, ..., bank=True)                                                   + 30 % of the resets from the walk policy's stance
    study_p17(cfg, ..., adr=True)                                                    + ADR over the stick friction (quantile rule on the
                                                                                       stillness quality)
Options compose; a row's env = the union of its options' changes (each gene asserts the parent's state of what it touches).

Job line (the queue's edit_raw), the parent's keywords copied from milestone_checkpoints/bal1_t29_2026-11-28/overrides.json:
    __import__("unitree_rl_lab.tasks.locomotion.robots.h1_2.p17_env_cfg", fromlist=["x"]).study_p17(self, <bal1 keywords>, parent_it=84274, ...)

ORDER inside study_p17: the parent (study_bal1) -> encoder ladder -> IMU mount -> critic offset -> ADR -> bank (re-appends capture_spawn_state LAST
of the reset events: the anti-drift rewards measure from the bank pose) -> history (last: it only sets the policy group's two history
attributes, after every term of the group is final).

THE ENCODER LADDER (design: logs/p17_scaffold_2026-12-14/P17_DESIGN.md, decisions 1-2). ONE rung sequence, three ends (enc_top):
    base  rungs 0-6 = s6_bands' climb from the parent's +-0.010 (every joint x1.249 per rung, holding at its target) to the walk's rung 0,
          rungs 7-9 = the walk's rungs 1-3 verbatim (ENC_WALK_RUNGS, copied from sr1_stick_hist_adr's env.yaml): top ankle pitch 0.042,
          ankle roll 0.038, hip roll 0.025, the other four groups 0.0232 rad
    mid   + rungs 10-12, the same climb to ENC_MID_TOP (ankle pitch 0.060, hip pitch / knee 0.045, rolls 0.035 -- ankle roll keeps the
          walk's 0.038 --, hip yaw / torso 0.030)
    hi    + rungs 13-14, the same climb to 1.5 x ENC_MID_TOP
rung 0 = the parent's +-0.010 on all 13 leg + torso joints (iteration 0 is the parent's world); no joint widens more than x1.25 per rung
(the walk ladders' tested step). Gate = mdp/p17.py encoder_offset_ladder_still (survival >= 0.90 AND >= 90 % of the surviving episodes
at or above the rung-0 5 % quantile of the stillness income), scored only on episodes that began on the current rung. Timing: no
promotion before parent_it + 400 (critic warm-up 300 + 100); >= 200 iterations per rung, decided at the 125-it episode boundary -> 250
it per rung; bal1_t29 @84274: boundaries at +101, +226, ...; earliest promotions at +476, +726, ...; the tops at +2476 (base), +3226
(mid), +3726 (hi).

THE CRITIC OFFSET ROW: balance_env_cfg_hipsarm_dr.gene_critic_offset (2026-10-12, unchanged): the 13 offsets appended LAST in the
critic group. The warm start must be the padded transplant P17_CRIT_PARENT (critic mlp.0 117 -> 130, ZERO columns, Adam state kept
with m 0 / v = the row's joint_pos_rel mean at the new columns; logs/p17_scaffold_2026-12-14/pad_critic_keep_adam.py): the history
loader (utils/history_warmstart.py) then expands the actor and finds the critic width already equal.

THE BANK (decision 5): 30 % of the resets start from the walk policy's recorded stance (P17_BANK = the one-line switch to the new
bank); mdp/p17.py reset_from_pose_bank_arm also starts the IK arm command at the bank's arm pose (the robot: walk arm pose at the
switch, then the manipulation start pose at <= 0.75 rad/s; training: the next IK / default target at the trunk's 1.2 rad/s).

ADR (decision 3): events.adr = mdp.adr.adr_reset over the stick group only (per-side gantry centres, w 0 = x0.9-1.1, w 1 = x0.5-1.5),
the quantile rule; curriculum.adr = mdp/p17.py adr_gate_still (q = the stillness income), events.adr_count = adr_count_all.
"""
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg
from isaaclab.managers import SceneEntityCfg

from unitree_rl_lab.tasks.locomotion import mdp
from unitree_rl_lab.tasks.locomotion.mdp import p17 as P17

from .bal1_env_cfg import study_bal1
from .balance_env_cfg_hipsarm_dr import DR_LEG_JOINTS, gene_critic_offset
from .balance_env_cfg_p16d import _move_last, _tilt_termination, _trunk_reset_asserts

P17_PARENT = dict(milestone="bal1_t29_2026-11-28", it=84274, task="Unitree-H1_2-Balance-HipsArm-DR")
P17_CRIT_PARENT = "bal1_t29_enc13pad_2026-12-14"          # the padded transplant of bal1_t29 @84274 (critic 117 -> 130)
# THE BANK: ONE line to switch. A basename = aspired-isaac-lab/assets/pose_banks/<name> (ROBOT_ASSETS_DIR); an absolute path also works
# (mdp/lm7f._bank_path). The new walk bank (2026-12-14, from the current locomotion policy) replaces this name once it is validated.
P17_BANK = "walk_mix5_switchgate_2026-10-29.pt"
BANK_PROB = 0.3                                            # p16d / p16e's share (50 % detonated ~1k it earlier in p16e)

POLICY_TERMS = ("base_ang_vel", "projected_gravity", "joint_pos_rel", "joint_vel_rel", "last_action", "arm_pose_command")
POLICY_FRAME = 87                                          # 3 + 3 + 27 + 27 + 13 + 14
HISTORY_MAX = 15

ENC_BASE = 0.010                                           # rad, the parent's band (p16c_sw_enc01 / bal1) on every one of the 13 joints
JOINT_GROUPS = (".*_ankle_pitch_joint", ".*_hip_roll_joint", ".*_ankle_roll_joint", ".*_hip_yaw_joint", ".*_hip_pitch_joint",
                ".*_knee_joint", "torso_joint")             # the 7 groups of DR_LEG_JOINTS' 13 joints (the walk's ladder keys, in its order)
ENC_MAX_STEP = 1.252                                       # no joint widens more than this per rung (the walk ladders' x1.25 + rounding)
CLIMB_STEP = 1.249                                         # s6_bands.SIZE_STEP: the 6-decimal rounding never crosses x1.25
ENC_SURVIVE = 0.90
ENC_PASS = 0.90                                            # the 90 % share, as every gate of the project (adr-gate-stays-90)
ENC_REF_PCT = 0.05
ENC_HOLD_ITERS = 200                                       # >= 200 it on a rung; the clean window + the 125-it boundary = 250 it per rung
ENC_WARMUP_ITERS = 300 + 100                               # --critic_warmup_iters 300 + 100: no promotion under a frozen actor
STEPS_PER_IT = 24

# THE BASE LADDER (2026-12-14, third scope update: the wave's base = the walk's own ladder). The current walk (sr1_stick_hist_adr) ladder's
# four rungs, copied from milestone_checkpoints/sr1_stick_hist_adr_2026-12-08/params/env.yaml curriculum.enc_ladder.params.levels (its
# rung 0 = its events.encoder_offset.params.offset_range_per_joint), the same 7 joint groups. All four lie above 0.010, so all four are
# taken; the balance reaches the walk's rung 0 from the parent's 0.010 by s6_bands' climb (every joint x1.249 per rung, holding at its
# target): rungs 0-6 = the climb (rung 6 = the walk's rung 0 exactly), rungs 7-9 = the walk's rungs 1-3 verbatim.
ENC_WALK_RUNGS = (
    {".*_ankle_pitch_joint": 0.0323, ".*_hip_roll_joint": 0.025, ".*_ankle_roll_joint": 0.02, ".*_hip_yaw_joint": 0.02,
     ".*_hip_pitch_joint": 0.02, ".*_knee_joint": 0.02, "torso_joint": 0.02},
    {".*_ankle_pitch_joint": 0.040343, ".*_hip_roll_joint": 0.025, ".*_ankle_roll_joint": 0.02498, ".*_hip_yaw_joint": 0.0232,
     ".*_hip_pitch_joint": 0.0232, ".*_knee_joint": 0.0232, "torso_joint": 0.0232},
    {".*_ankle_pitch_joint": 0.042035, ".*_hip_roll_joint": 0.025, ".*_ankle_roll_joint": 0.0312, ".*_hip_yaw_joint": 0.0232,
     ".*_hip_pitch_joint": 0.0232, ".*_knee_joint": 0.0232, "torso_joint": 0.0232},
    {".*_ankle_pitch_joint": 0.042035, ".*_hip_roll_joint": 0.025, ".*_ankle_roll_joint": 0.03794, ".*_hip_yaw_joint": 0.0232,
     ".*_hip_pitch_joint": 0.0232, ".*_knee_joint": 0.0232, "torso_joint": 0.0232},
)
# THE HIGHER TOPS (separate-axis rows p17_hist_enc_mid / p17_hist_enc_hi): the SAME rung sequence continued upward by the same climb, so
# the three ladders differ only in where they end. mid = the first brief's top; a joint already wider in the walk's top keeps the walk's
# value (ankle roll 0.03794 > 0.035: a ladder never narrows). hi = 1.5 x mid.
ENC_MID_TOP = {".*_ankle_pitch_joint": 0.060, ".*_hip_roll_joint": 0.035, ".*_ankle_roll_joint": 0.035, ".*_hip_yaw_joint": 0.030,
               ".*_hip_pitch_joint": 0.045, ".*_knee_joint": 0.045, "torso_joint": 0.030}
ENC_HI_SCALE = 1.5
ENC_HI_TOP = {j: round(ENC_HI_SCALE * v, 6) for j, v in ENC_MID_TOP.items()}   # 0.090 / 0.0525 / 0.0525 / 0.045 / 0.0675 / 0.0675 / 0.045


def climb(held: dict, target: dict, step: float = CLIMB_STEP) -> tuple:
    """rungs from `held` (rung 0) to `target`: every joint x step per rung, holding at its target (= s8_ranges.climb's rule; a joint
    whose target is below `held` keeps `held`)"""
    rungs = [{j: round(float(held[j]), 6) for j in target}]
    while any(rungs[-1][j] < float(target[j]) - 1e-12 for j in target):
        prev = rungs[-1]
        rungs.append({j: round(min(float(target[j]), prev[j] * step), 6) if float(target[j]) > prev[j] else prev[j] for j in target})
        assert len(rungs) < 20, "[p17] the climb does not converge"
    return tuple(rungs)


def sum_b2(table: dict) -> float:
    """sum of b_j^2 over the 13 joints (every group pattern but torso matches a left and a right joint)"""
    return sum(float(v) ** 2 * (1 if j == "torso_joint" else 2) for j, v in table.items())


ENC_LEVELS = climb({j: ENC_BASE for j in JOINT_GROUPS}, ENC_WALK_RUNGS[0]) + tuple(dict(x) for x in ENC_WALK_RUNGS[1:])
ENC_LEVELS_MID = ENC_LEVELS + climb(ENC_LEVELS[-1], ENC_MID_TOP)[1:]
ENC_LEVELS_HI = ENC_LEVELS_MID + climb(ENC_LEVELS_MID[-1], ENC_HI_TOP)[1:]
LADDERS = {"base": ENC_LEVELS, "mid": ENC_LEVELS_MID, "hi": ENC_LEVELS_HI}
assert len(ENC_LEVELS) == 10 and ENC_LEVELS[6] == ENC_WALK_RUNGS[0] and ENC_LEVELS[-1] == ENC_WALK_RUNGS[-1], \
    "[p17] base: the climb meets the walk's rung 0 at rung 6, the walk's rung 3 = rung 9"
assert ENC_LEVELS_MID[-1] == {j: max(ENC_MID_TOP[j], ENC_WALK_RUNGS[-1][j]) for j in JOINT_GROUPS} and ENC_LEVELS_HI[-1] == ENC_HI_TOP, \
    "[p17] mid ends at max(mid top, walk top), hi at 1.5 x mid"
for _lv in LADDERS.values():
    assert all(float(v) == ENC_BASE for v in _lv[0].values()), "[p17] rung 0 = the parent's band on every joint"
    assert all(a[j] <= b[j] <= ENC_MAX_STEP * a[j] for a, b in zip(_lv, _lv[1:]) for j in JOINT_GROUPS), "[p17] widen <= x1.252, never narrow"
    assert all(any(b[j] > a[j] for j in JOINT_GROUPS) for a, b in zip(_lv, _lv[1:])), "[p17] every rung widens a joint"
assert ENC_LEVELS_HI[:len(ENC_LEVELS_MID)] == ENC_LEVELS_MID and ENC_LEVELS_MID[:len(ENC_LEVELS)] == ENC_LEVELS, "[p17] one sequence"

# THE WALK'S IMU MOUNT (p17_hist_enc_imu, 2026-12-14 scope update): sr1_stick_hist_adr's events.s8_imu_mount, values copied from
# milestone_checkpoints/sr1_stick_hist_adr_2026-12-08/params/env.yaml (= s8_ranges.IMU_FULL x dr_misc 0.7825): per env at every reset
# roll ~ U(-0.003913, 0.003913), pitch ~ U(-0.027388, 0) rad; the POLICY's gravity / gyro are read through it (mdp.s8 *_imu_mount_env),
# the critic keeps the truth. Same sizes (3 + 3): the warm start is untouched.
IMU_ROLL = (-0.003913, 0.003913)
IMU_PITCH = (-0.027388, 0.0)


# ── genes ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def _policy_terms(group) -> list:
    return [k for k, v in group.__dict__.items() if isinstance(v, ObservationTermCfg)]


def gene_obs_history_p17(cfg, history_length: int = 5):
    """the POLICY group observes its last H frames (Isaac Lab's group history_length + flatten_history_dim; term-major, oldest first);
    the critic keeps one frame. H <= 1 = untouched. Same mechanism as the walk's s8_hist_env_cfg.gene_obs_history (whose term check is
    the walk's six terms), here with the balance policy's six terms incl. the arm command."""
    H = int(history_length)
    if H <= 1:
        return
    assert 2 <= H <= HISTORY_MAX, f"[p17 hist] history_length {H} outside [2, {HISTORY_MAX}]"
    P, C = cfg.observations.policy, cfg.observations.critic
    terms = _policy_terms(P)
    assert tuple(terms) == POLICY_TERMS, f"[p17 hist] the balance policy terms {POLICY_TERMS} underneath, got {terms}"
    assert P.history_length is None and all(getattr(P, n).history_length == 0 for n in terms), "[p17 hist] no history underneath"
    assert P.concatenate_terms and P.concatenate_dim == -1, "[p17 hist] one concatenated policy vector underneath"
    assert C.history_length is None, "[p17 hist] the critic has no history underneath (and keeps none)"
    P.history_length = H
    P.flatten_history_dim = True
    print(f"[p17 hist] policy observation history {H} frames: {POLICY_FRAME} -> {POLICY_FRAME * H} inputs (term-major, oldest first; "
          f"arm_pose_command included); the critic unchanged", flush=True)


def gene_enc_ladder_p17(cfg, parent_it: int = P17_PARENT["it"], levels: tuple = ENC_LEVELS, quality_terms: tuple = P17.QUALITY_TERMS):
    """the parent's +-0.010 reset event becomes rung 0 of the per-joint ladder (offset_range_per_joint, same draw count) + the
    curriculum term mdp/p17.py encoder_offset_ladder_still (module doc)"""
    ev = getattr(cfg.events, "encoder_offset", None)
    assert ev is not None and ev.func is mdp.randomize_encoder_offset and ev.mode == "reset", "[p17 enc] the parent's reset encoder event"
    assert tuple(ev.params["offset_range"]) == (-ENC_BASE, ENC_BASE) and not ev.params.get("offset_range_per_joint"), \
        f"[p17 enc] the parent's one band +-{ENC_BASE} underneath, got {ev.params}"
    assert list(ev.params["asset_cfg"].joint_names) == list(DR_LEG_JOINTS), "[p17 enc] the 13 leg + torso joints underneath"
    assert cfg.observations.policy.joint_pos_rel.func is mdp.joint_pos_rel_encoder, "[p17 enc] the policy reads the encoder frame"
    assert cfg.actions.JointPositionAction.class_type is mdp.RobustJointPositionAction, "[p17 enc] the action applies target - offset"
    assert getattr(cfg.curriculum, "enc_ladder", None) is None, "[p17 enc] no ladder underneath"
    assert len(levels) >= 2 and all(set(x) == set(JOINT_GROUPS) for x in levels), "[p17 enc] every rung names the 7 joint groups"
    assert all(float(v) == ENC_BASE for v in levels[0].values()), "[p17 enc] rung 0 = the parent's band on every joint"
    for i, (a, b) in enumerate(zip(levels, levels[1:])):
        assert all(a[j] <= b[j] <= ENC_MAX_STEP * a[j] for j in JOINT_GROUPS) and any(b[j] > a[j] for j in JOINT_GROUPS), \
            f"[p17 enc] rung {i + 1}: widens, never narrows, <= x{ENC_MAX_STEP} per joint"
    for t in quality_terms:
        c = getattr(cfg.rewards, t, None)
        assert c is not None and float(c.weight) != 0.0, f"[p17 enc] the gate reads rewards.{t}: present with a weight"
    ev.params["offset_range_per_joint"] = dict(levels[0])          # rung 0, visible in env.yaml (= the parent's draws)
    cfg.curriculum.enc_ladder = CurrTerm(func=P17.encoder_offset_ladder_still,
                                         params={"event_term_name": "encoder_offset", "levels": tuple(dict(x) for x in levels),
                                                 "survive_frac": ENC_SURVIVE, "pass_frac": ENC_PASS, "quality_terms": tuple(quality_terms),
                                                 "ref_pct": ENC_REF_PCT, "ref_min": P17.REF_MIN,
                                                 "min_hold_steps": ENC_HOLD_ITERS * STEPS_PER_IT,
                                                 "hold_until_step": (int(parent_it) + ENC_WARMUP_ITERS) * STEPS_PER_IT})
    print(f"[p17 enc] encoder ladder {len(levels) - 1} rungs, +-{ENC_BASE} -> {dict(levels[-1])} (sum b^2 {sum_b2(levels[0]) * 1e3:.1f}e-3 "
          f"-> {sum_b2(levels[-1]) * 1e3:.1f}e-3; p16_dr enc03 broke at 11.7e-3 as a FIXED band); gate survive >= {ENC_SURVIVE} AND >= "
          f"{ENC_PASS:.0%} of the surviving episodes at q >= the rung-0 Q{ENC_REF_PCT * 100:g} of {' + '.join(quality_terms)}; no "
          f"promotion before {int(parent_it)} + {ENC_WARMUP_ITERS}, >= {ENC_HOLD_ITERS} it per rung", flush=True)


def gene_imu_mount_p17(cfg, roll_range: tuple = IMU_ROLL, pitch_range: tuple = IMU_PITCH):
    """the walk's IMU mount error on the POLICY's gravity / gyro (s8_env_cfg.gene_dr_misc's IMU half, without its startup leg-armature
    event): events.s8_imu_mount (reset, appended last) + the policy's two IMU terms read through the env's mount"""
    P = cfg.observations.policy
    assert getattr(cfg.events, "s8_imu_mount", None) is None, "[p17 imu] no IMU mount event underneath"
    assert P.projected_gravity.func is mdp.projected_gravity and P.base_ang_vel.func is mdp.base_ang_vel, "[p17 imu] isaaclab's gravity / gyro"
    assert not P.projected_gravity.params and not P.base_ang_vel.params, "[p17 imu] no params on the policy's gravity / gyro underneath"
    C = cfg.observations.critic
    assert C.projected_gravity.func is mdp.projected_gravity and C.base_ang_vel.func is mdp.base_ang_vel, "[p17 imu] the critic keeps the truth"
    cfg.events.s8_imu_mount = EventTerm(func=mdp.s8_randomize_imu_mount, mode="reset",
                                        params={"roll_range": tuple(roll_range), "pitch_range": tuple(pitch_range)})
    P.projected_gravity.func = mdp.projected_gravity_imu_mount_env
    P.base_ang_vel.func = mdp.base_ang_vel_imu_mount_env
    print(f"[p17 imu] the walk's IMU mount: roll U{tuple(roll_range)}, pitch U{tuple(pitch_range)} rad per env at every reset on the "
          f"POLICY's gravity / gyro (sizes unchanged, 3 + 3); the critic keeps the truth", flush=True)


def gene_bank_p17(cfg, bank: str = P17_BANK, prob: float = BANK_PROB, arm_cmd: bool = True):
    """p16d / p16e's handover bank (reset order: the trunk's joints -> the bank -> capture_spawn_state re-appended last; tilt termination
    0.8 rad) with the event mdp/p17.py reset_from_pose_bank_arm (arm_cmd: the IK arm command starts at the bank's arm pose) or the plain
    mdp.reset_from_pose_bank (arm_cmd False = p16e's event)"""
    _trunk_reset_asserts(cfg)
    E = cfg.events
    assert getattr(E, "reset_pose_bank", None) is None and getattr(E, "capture_spawn_state", None) is not None, "[p17 bank] no bank underneath; capture present"
    assert 0.0 < float(prob) < 1.0, f"[p17 bank] prob in (0, 1), got {prob}"
    params = {"bank": str(bank), "prob": float(prob), "pos_noise": 0.03, "vel_noise": 0.3}
    if arm_cmd:
        assert type(cfg.commands.arm_pose_command).__name__ == "IKArmPoseCommandCfg", "[p17 bank] the IK arm command underneath"
        params["command_name"] = "arm_pose_command"
    E.reset_pose_bank = EventTerm(func=P17.reset_from_pose_bank_arm if arm_cmd else mdp.reset_from_pose_bank, mode="reset", params=params)
    _move_last(E, "capture_spawn_state")
    order = [k for k, v in E.__dict__.items() if isinstance(v, EventTerm) and v.mode == "reset"]
    assert order.index("reset_robot_joints") < order.index("reset_pose_bank") < order.index("capture_spawn_state") == len(order) - 1, \
        f"[p17 bank] reset order {order}"
    _tilt_termination(cfg)
    print(f"[p17 bank] {prob:.0%} of the resets from {bank}" + (" + the arm command starts at the bank's arm pose" if arm_cmd else ""),
          flush=True)


def gene_adr_p17(cfg, groups: tuple = ("stick",), q_pct: float = 0.05, ref_n: int = 2048, quality_terms: tuple = P17.ADR_QUALITY_TERMS):
    """ADR over the stick friction with the JOINT three-quality rule "quantile_multi" (mdp/p17.py module doc, 3; decision 2026-12-14).
    Reuses adr_env_cfg's plant check and the unchanged mdp/adr.py event body; the state class (AdrStateMulti, created by the reset event
    adr_reset_multi), the gate and the step counter are p17's. Selected only here: settings["rule"] = "quantile_multi"."""
    from unitree_rl_lab.tasks.locomotion.mdp import adr as ADR

    from . import adr_ranges as RA
    from .adr_env_cfg import COUNT_EVENT, EVENT, _prepare_plant

    groups = tuple(groups)
    assert groups == ("stick",), f"[p17 adr] the balance ADR is built for the stick group only (2026-12-14), got {groups}"
    assert getattr(cfg.events, EVENT, None) is None and getattr(cfg.curriculum, EVENT, None) is None, "[p17 adr] no ADR underneath"
    for t in quality_terms:
        c = getattr(cfg.rewards, t, None)
        sign = P17.ADR_QUALITY_SIGNS.get(t)
        assert c is not None and sign is not None and float(c.weight) * sign > 0.0, \
            f"[p17 adr] the gate reads rewards.{t}: present, weight sign {sign} (income higher = better), got {c}"
    spec = RA.merged(None)
    table = {g: RA.group_table(g, spec[g], float(cfg.sim.dt)) for g in groups}
    RA.check_table(table)
    settings = dict(RA.SETTINGS)
    settings.update(RA.rule_settings("quantile", q_pct, ref_n))          # q_pct / ref_n checked by the walk's own rule check
    settings.update(rule=P17.MULTI_RULE, quality_terms=list(quality_terms))
    assert settings["t_hi"] >= RA.T_HI_MIN, "[p17 adr] the widen gate stays at 90 %"
    _prepare_plant(cfg, groups, table)                     # stick: explicit leg / torso actuators, no joint friction anywhere underneath
    setattr(cfg.events, EVENT, EventTerm(func=P17.adr_reset_multi, mode="reset", params={
        "groups": list(groups), "table": table, "init": {g: 0.0 for g in groups}, "settings": settings, "track_term": quality_terms[0],
        "static_ratio": 1.0, "restore": True, "asset_cfg": SceneEntityCfg("robot")}))
    setattr(cfg.curriculum, EVENT, CurrTerm(func=P17.adr_gate_still, params={"event_term_name": EVENT, "quality_terms": tuple(quality_terms)}))
    setattr(cfg.events, COUNT_EVENT, EventTerm(func=P17.adr_count_all, mode="interval", interval_range_s=(0.0, 0.0), is_global_time=True,
                                               params={"event_term_name": EVENT}))
    inter = [n for n, t in vars(cfg.events).items() if isinstance(t, EventTerm) and t.mode == "interval"]
    assert inter[-1] == COUNT_EVENT, f"[p17 adr] {COUNT_EVENT} must be the last interval event, got {inter}"
    print(f"[p17 adr] ADR ON over {list(groups)} from w 0 (stick per side x0.9-1.1, w 1 = x0.5-1.5); rule {P17.MULTI_RULE} (q_pct {q_pct}, "
          f"ref_n {ref_n}): pass = time-out AND min rank over {list(quality_terms)} (income /s) >= the nominal Q{q_pct * 100:g} of that "
          f"min; widen at >= {settings['t_hi']:.0%} pass. Ranges:\n" + RA.describe(table, {g: 0.0 for g in groups}), flush=True)


def study_p17(cfg, history_length: int = 1, enc_ladder: bool = False, enc_top: str = "base", imu_mount: bool = False,
              critic_offset: bool = False, bank: bool = False, adr: bool = False, parent_it: int = P17_PARENT["it"],
              bank_file: str = P17_BANK, bank_prob: float = BANK_PROB, bank_arm_cmd: bool = True, **bal1_levers):
    """study_bal1(cfg, **bal1_levers) (= the parent's env) + the p17 options (module doc). Every option off = study_bal1 exactly.
    enc_top picks where the ONE rung sequence ends: "base" (the walk's own ladder, 9 rungs), "mid" (+3 rungs to ENC_MID_TOP), "hi"
    (+2 more to 1.5 x ENC_MID_TOP)."""
    if not bank:
        assert bank_file == P17_BANK and bank_prob == BANK_PROB and bank_arm_cmd is True, "[p17] bank_* keywords given with bank=False"
    assert enc_top in LADDERS, f"[p17] enc_top {enc_top!r} not in {sorted(LADDERS)}"
    assert enc_ladder or enc_top == "base", "[p17] enc_top picks the encoder ladder's end: enc_ladder=True"
    study_bal1(cfg, **bal1_levers)
    if enc_ladder:
        gene_enc_ladder_p17(cfg, parent_it=parent_it, levels=LADDERS[enc_top])
    if imu_mount:
        gene_imu_mount_p17(cfg)
    if critic_offset:
        assert getattr(cfg.observations.critic, "encoder_offset", None) is None, "[p17] no critic offset underneath"
        gene_critic_offset(cfg)
        print(f"[p17 crit] the 13 encoder offsets appended LAST to the critic (117 -> 130): warm start = {P17_CRIT_PARENT}", flush=True)
    if adr:
        gene_adr_p17(cfg)
    if bank:
        gene_bank_p17(cfg, bank_file, bank_prob, bank_arm_cmd)
    gene_obs_history_p17(cfg, history_length)
    print(f"[p17] options: history {int(history_length)}, enc_ladder {bool(enc_ladder)}"
          f"{f' ({enc_top}, {len(LADDERS[enc_top]) - 1} rungs)' if enc_ladder else ''}, "
          f"imu_mount {bool(imu_mount)}, critic_offset {bool(critic_offset)}, "
          f"bank {bool(bank)}{f' ({bank_file}, {bank_prob:g})' if bank else ''}, ADR {bool(adr)}; parent_it {int(parent_it)}", flush=True)
