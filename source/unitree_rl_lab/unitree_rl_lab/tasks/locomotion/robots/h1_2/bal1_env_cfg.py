"""study bal1 (2026-11-27): the first BALANCE study -- the study gene. Design: aspired-isaac-lab scripts/study/BAL1_DESIGN.md, space
scripts/study/space_bal1.yaml. Exam: the balance exam v1 (unitree_mujoco results/BALANCE_EXAM_SPEC.md), record contract v1.

Operator 2026-11-26: "i want the torso to be PERFECTLY still while the arms move ... I want to be really brutal".

PARENT (one): p16c_sw_enc01 @81275 (milestone p16c_sw_enc01_2026-10-22, the 11-06 robot victory, CURRENT_BALANCE). Its env is rebuilt
exactly as its job did on task Unitree-H1_2-Balance-HipsArm-DR (scripts/queue/p16c/p16c_sw_enc01.job):
    set_param feet_too_near.threshold 0.28
    set_param foot_stance_tracking.nominal_foot_pos_b [[0.0, 0.15], [0.0, -0.15]]
    edit_raw  balance_env_cfg_hipsarm_dr.gene_enc01(self)          (encoder offset +-0.01 rad, legs + torso -- KEPT in every trial)
The hand payload (add_hand_payload 0-3 kg at reset) is the trunk's and stays a fixed condition; physical DR (mass / friction / gains /
lag / CoM) stays OUT (3 of 3 robot sways on this line).

LEVERS (all optional keywords; None = the parent's value; the study's jobs state every lever):
  hand_still_w                 NEW rewards.hand_still = mdp.bal1.hand_still_penalty (the exam's d in rate form, a saturating kernel);
                               0 / None = the term ABSENT (the parent's env). NEGATIVE.
  upright_bonus_w, upright_bonus_std      rewards.upright_bonus weight (3.0) and params.std (0.05)
  torso_ang_vel_w              rewards.torso_ang_vel.weight (-2.0)
  torso_lin_vel_xy_w           rewards.torso_lin_vel_xy.weight (-3.0)
  base_pos_xy_l2_from_spawn_w  rewards.base_pos_xy_l2_from_spawn.weight (-0.75)
  feet_air_time_step_w         rewards.feet_air_time_step.weight (-1.0)
Fixed design constants of the new term (not searched; OPEN for the operator): hand_still_sigma (0.2 m/s), hand_still_beta (3.0: the
transition boost, the per-step penalty x (1 + beta m) while the COMMANDED arm travels; operator 2026-11-27 "WHILE the motion of
manipulating and changing end-effector poses are happening"; 0 = the plain term) -- the space states both in every job via job.fixed --
and hand_still_shape ("laplace"). NOT levers (the operator approved seven).
Every lever at its default = the parent's env.yaml key for key (smoke lineage 2026-11-27: EMPTY diff, up to two velocity-command fields
the trunk's code gained on 11-14 -- single_prob 0.0 = off, single_min -- which the parent's env.yaml predates; lineage_check_study.py
allows exactly those at their no-op values).
"""
from unitree_rl_lab.tasks.locomotion import mdp
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg

from .balance_env_cfg_hipsarm_dr import gene_enc01

BAL1_PARENT = dict(milestone="p16c_sw_enc01_2026-10-22", it=81275, task="Unitree-H1_2-Balance-HipsArm-DR")
# the parent's lever values, read from milestone_checkpoints/p16c_sw_enc01_2026-10-22/params/env.yaml (asserted underneath in study_bal1)
PARENT = dict(upright_bonus_w=3.0, upright_bonus_std=0.05, torso_ang_vel_w=-2.0, torso_lin_vel_xy_w=-3.0,
              base_pos_xy_l2_from_spawn_w=-0.75, feet_air_time_step_w=-1.0)
WEIGHT_TERMS = {"upright_bonus_w": "upright_bonus", "torso_ang_vel_w": "torso_ang_vel", "torso_lin_vel_xy_w": "torso_lin_vel_xy",
                "base_pos_xy_l2_from_spawn_w": "base_pos_xy_l2_from_spawn", "feet_air_time_step_w": "feet_air_time_step"}
P16C_FEET_TOO_NEAR = 0.28
P16C_NOMINAL_FOOT = ([0.0, 0.15], [0.0, -0.15])    # the job's set_param: json list -> tuple (outer), inner lists (env.yaml: !!python/tuple)
HAND_STILL_TERM = "hand_still"
HAND_STILL_SIGMA = 0.2                             # m/s -- OPEN: Rule 31, sized on the parent's MEASURED training |u| (smoke 2026-11-27,
                                                   # 1024 envs, actor frozen: median 0.19-0.23 m/s arm moving, 0.14-0.16 still) so the
                                                   # parent earns E[k] 0.33-0.51 (~37 %); deterministic push-free |u| 0.05-0.12 sits at
                                                   # x 0.25-0.6 where the slope e^-x / sigma is still 2.7-3.9 per m/s (BAL1_DESIGN.md 3)
HAND_STILL_SHAPE = "laplace"                       # OPEN: "laplace" (slope at stillness) | "gauss"
HAND_STILL_BETA = 3.0                              # OPEN: the transition boost (mdp.bal1: x (1 + beta m), m = clip(commanded arm speed / 0.3, 0, 1))


def p16c_sw_enc01_env(cfg):
    """the parent job's three edits on the HipsArm-DR trunk, loud if the trunk underneath moved"""
    R = cfg.rewards
    assert R.feet_too_near.params["threshold"] == 0.25, f"[bal1] HipsArm trunk feet_too_near 0.25 underneath, got {R.feet_too_near.params['threshold']}"
    assert [list(x) for x in R.foot_stance_tracking.params["nominal_foot_pos_b"]] == [[0.0, 0.13], [0.0, -0.13]], "[bal1] kitchen nominal +-0.13 underneath"
    assert getattr(cfg.events, "encoder_offset", None) is None, "[bal1] no encoder event in the trunk (gene_enc01 adds it)"
    R.feet_too_near.params["threshold"] = P16C_FEET_TOO_NEAR
    R.foot_stance_tracking.params["nominal_foot_pos_b"] = tuple(list(x) for x in P16C_NOMINAL_FOOT)
    gene_enc01(cfg)


def gene_hand_still(cfg, weight: float, sigma: float = HAND_STILL_SIGMA, shape: str = HAND_STILL_SHAPE, beta: float = HAND_STILL_BETA):
    """rewards.hand_still = hand_still_penalty(sigma, shape, beta) at `weight` (< 0). Loud if the term already exists."""
    assert getattr(cfg.rewards, HAND_STILL_TERM, None) is None, f"[bal1] rewards.{HAND_STILL_TERM} already exists"
    assert float(weight) < 0.0, f"[bal1] hand_still_w is a price (< 0), got {weight}"
    assert shape in mdp.HAND_SHAPES and 0.001 <= float(sigma) <= 0.5, f"[bal1] hand_still shape {shape!r} / sigma {sigma} m/s"
    assert 0.0 <= float(beta) <= 10.0, f"[bal1] hand_still beta in [0, 10], got {beta}"
    setattr(cfg.rewards, HAND_STILL_TERM, RewTerm(
        func=mdp.hand_still_penalty, weight=float(weight),
        params={"sigma": float(sigma), "shape": shape, "beta": float(beta),
                "torso_cfg": SceneEntityCfg("robot", body_names="torso_link"),
                "hand_cfg": SceneEntityCfg("robot", body_names=list(mdp.BAL1_HANDS), preserve_order=True)}))
    print(f"[bal1] rewards.{HAND_STILL_TERM}: w {float(weight):g}, sigma {1e3 * float(sigma):g} mm/s, shape {shape}, transition boost beta "
          f"{float(beta):g} (x (1 + beta m) while the commanded arm travels)", flush=True)


def study_bal1(cfg, hand_still_w=None, upright_bonus_w=None, upright_bonus_std=None, torso_ang_vel_w=None, torso_lin_vel_xy_w=None,
               base_pos_xy_l2_from_spawn_w=None, feet_air_time_step_w=None, hand_still_sigma=HAND_STILL_SIGMA, hand_still_shape=HAND_STILL_SHAPE,
               hand_still_beta=HAND_STILL_BETA):
    """the parent's env (p16c_sw_enc01: HipsArm-DR + stancewide set_params + encoder +-0.01) + the bal1 levers. Every lever at its default
    (None, or hand_still_w 0) = the parent's env bit for bit."""
    p16c_sw_enc01_env(cfg)
    R = cfg.rewards
    for k, term in WEIGHT_TERMS.items():                  # the parent's values underneath (a trunk drift would move the 'centre')
        assert getattr(R, term).weight == PARENT[k], f"[bal1] rewards.{term}.weight {getattr(R, term).weight} underneath, the parent's is {PARENT[k]}"
    assert R.upright_bonus.params["std"] == PARENT["upright_bonus_std"], f"[bal1] upright_bonus std {R.upright_bonus.params['std']} underneath"
    levers = dict(upright_bonus_w=upright_bonus_w, torso_ang_vel_w=torso_ang_vel_w, torso_lin_vel_xy_w=torso_lin_vel_xy_w,
                  base_pos_xy_l2_from_spawn_w=base_pos_xy_l2_from_spawn_w, feet_air_time_step_w=feet_air_time_step_w)
    for k, v in levers.items():
        if v is None or float(v) == PARENT[k]:
            continue
        sign = 1.0 if PARENT[k] > 0 else -1.0
        assert float(v) * sign > 0.0, f"[bal1] {k} keeps the parent's sign ({PARENT[k]}), got {v}"
        getattr(R, WEIGHT_TERMS[k]).weight = float(v)
    if upright_bonus_std is not None and float(upright_bonus_std) != PARENT["upright_bonus_std"]:
        assert 0.005 <= float(upright_bonus_std) <= 0.2, f"[bal1] upright_bonus_std in [0.005, 0.2] (|g_xy| ~ sin tilt), got {upright_bonus_std}"
        R.upright_bonus.params["std"] = float(upright_bonus_std)
    if hand_still_w is not None and float(hand_still_w) != 0.0:
        gene_hand_still(cfg, hand_still_w, hand_still_sigma, hand_still_shape, hand_still_beta)
    assert cfg.observations.policy.joint_pos_rel.func is mdp.joint_pos_rel_encoder and cfg.events.encoder_offset is not None, "[bal1] the encoder band kept"
