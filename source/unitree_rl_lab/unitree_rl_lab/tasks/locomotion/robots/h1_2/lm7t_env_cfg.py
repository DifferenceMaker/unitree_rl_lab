"""lm7t (2026-11-23): targeted encoder DR -- the robot's measured per-joint residuals brought INSIDE the training distribution, on the
encoder-trained parent lm7s_enc02 @183145, crossed with the s5 weights (t58, t94) transplanted onto it.

Operator 2026-11-23 (after robot-testing lm7s_enc02 "much better again ... still that lean right BUT very small", s5_t58, s5_t94): "I think
we need to go ahead with our targeted encoder dr"; on the coverage argument "This explains why the lean isn't fixed ... Those real
offsets aren't even in the distribution of the training"; "I see 3 groups here of runs. Each group has 3 runs (enc_02, t58 and t94).
Also the enc02 runs for s5 for checking"; "where are the runs of enc_02 + hyperparameters of t58 and t94"; "8k envs at 4k iters ...
All runs go now on VM."

COVERAGE. The reset event draws one constant offset per joint and episode, o ~ U(-b, b). The share of episodes that train at an offset at
least as large as the robot's measured residual r is P(|o| >= r) = 1 - r / b (0 when b <= r). At lm7s_enc02's uniform +-0.020 the hip
roll (r 0.020, the joint behind the roll) gets P = 0 and the ankle pitch (r 0.0305) lies outside the band. Per-joint bands
b_j = max(k r_j, floor) at k = 1.25 give both P = 0.20. A uniform +-0.03 broke training (p16_dr enc03, sum b^2 11.7e-3), so every group
climbs in rungs (the lm7p promotion rule, unchanged).

GRID (every row warmstarts lm7s_enc02 @183145; the weights via s5_env_cfg.study_s5, enc02 = its defaults = t28's, i.e. the parent's own):
  noise group  top rung                                           sum b^2 (13 j)   enc02            t58w             t94w
  hold         uniform +-0.020 (no ladder)                        5.2e-3           = lm7s_enc02     lm7t_t58w_hold   lm7t_t94w_hold
  uni          uniform 0.020 -> 0.0215 -> 0.0232 -> 0.025          8.1e-3           lm7t_enc02_uni   lm7t_t58w_uni    lm7t_t94w_uni
  cover        b_j = max(k r_j, 0.020), k .656 -> .8 -> 1.0 -> 1.25 7.8e-3          lm7t_enc02_cover lm7t_t58w_cover  lm7t_t94w_cover
  surg         = cover, the last rung's floor 0.010                5.4e-3           lm7t_enc02_surg  lm7t_t58w_surg   lm7t_t94w_surg
uni's top = cover's total noise; surg's total = hold's -> a 2 x 2 of amount x placement: uni vs cover (same amount, is it WHERE),
cover vs surg (same aim, is it HOW MUCH), hold vs surg (same amount, moved).
SFENS ("study first, encoder noise second", operator: "maybe it is still worth training the other way around too"): the s5 trial is the
parent and the lm7s ladder 0.015 -> 0.0175 -> 0.020 climbs on it -> lm7t_sfens_t58 / lm7t_sfens_t94, the order mirror of the hold rows.

TIMING (STEPS_PER_IT 24, episode 3000 steps = 125 it): 183145 mod 125 = 20 -> boundaries +105, +230, +355, +480, ...; hold_until +400,
>= 300 it per rung -> rung 1 at +480, rung 2 at +855, rung 3 at +1230 at the earliest (>= 2770 of 4000 it at the top).
"""
from isaaclab.managers import CurriculumTermCfg as CurrTerm

from unitree_rl_lab.tasks.locomotion import mdp

from .lm7l_env_cfg import SW_ENC01_JOINTS
from .lm7m_env_cfg import ENC_SURVIVE, ENC_HOLD_ITERS, ENC_WARMUP_ITERS, STEPS_PER_IT
from .lm7n_env_cfg import NODECAY_TOL
from .lm7q_env_cfg import gene_enc_ladder_up, NODECAY_TERM_UP
from .lm7s_env_cfg import ENC_LADDER_02
from .s5_env_cfg import study_s5, S5_BAND
from .study_env_cfg import RESID

PARENT, IT = "lm7s_enc02_2026-11-23", 183145        # model_183145, onnx dee7bb91; ended its ladder at +-0.020 (+854 .. +4999)
HOLD_BAND = 0.020                                   # lm7s_enc02's final rung = every lm7t row's iteration-0 world

# the s5 trials' nine levers, copied from aspired-isaac-lab scripts/study/jobs/s5_stillness/s5_stillness_t58.job / _t94.job
W_T58 = dict(track_lin_vel_xy_w=8.3361, base_angular_velocity_w=-0.8191, flat_orientation_l2_w=-23.2505, torso_roll_walk_w=-12.0944,
             torso_ang_vel_w=-1.1114, torso_pitch_w=1.747, joint_deviation_arms_w=-8.2896, arm_motion_walking_w=-0.8857, arm_adduct_w=-24.9252)
W_T94 = dict(track_lin_vel_xy_w=9.2597, base_angular_velocity_w=-0.1206, flat_orientation_l2_w=-9.3446, torso_roll_walk_w=-24.989,
             torso_ang_vel_w=-1.3795, torso_pitch_w=1.054, joint_deviation_arms_w=-9.1319, arm_motion_walking_w=-1.6289, arm_adduct_w=-6.7384)
WEIGHTS = {"enc02": {}, "t58w": W_T58, "t94w": W_T94}   # enc02 = study_s5's defaults = t28's weights = lm7s_enc02's own

# ── the noise groups ──
UNI = (0.020, 0.0215, 0.0232, 0.025)                # rad, uniform on the 13 joints: x1.075 / x1.079 / x1.078 per rung
TARGETS = (".*_ankle_pitch_joint", ".*_hip_roll_joint")
K_RUNGS = (HOLD_BAND / RESID[".*_ankle_pitch_joint"], 0.8, 1.0, 1.25)   # k0 = 0.656: max(k0 r_j, 0.020) = 0.020 on every joint


def resid_table(k: float, floor: float) -> dict:
    """b_j = max(k r_j, floor) per RESID group pattern (the 7 patterns = the 13 leg + torso joints)"""
    return {j: round(max(float(k) * float(r), float(floor)), 6) for j, r in RESID.items()}


COVER = tuple(resid_table(k, HOLD_BAND) for k in K_RUNGS)
# ankle pitch .020 / .0244 / .0305 / .038125 (x1.22, x1.25, x1.25), hip roll .020 / .020 / .020 / .025, the rest .020
SURG = COVER[:-1] + (resid_table(K_RUNGS[-1], 0.010),)
# = COVER until the last rung, which also lowers the floor: ankle roll .01625, hip yaw / hip pitch / knee / torso .010


def sum_b2(table: dict) -> float:
    """sum of b_j^2 over the 13 joints (every RESID pattern but torso matches a left and a right joint)"""
    return sum(v * v * (1 if j == "torso_joint" else 2) for j, v in table.items())


assert all(v == HOLD_BAND for v in COVER[0].values()), "[lm7t] cover rung 0 = the parent's uniform +-0.020 on every joint"
assert abs(sum_b2({j: HOLD_BAND for j in RESID}) - 5.2e-3) < 1e-9 and abs(sum_b2(COVER[-1]) - 7.757e-3) < 1e-6 \
    and abs(sum_b2(SURG[-1]) - 5.385e-3) < 1e-6 and abs(13 * UNI[-1] ** 2 - 8.125e-3) < 1e-9, "[lm7t] the proposal's sum b^2"


def gene_band_to(cfg, band: float = HOLD_BAND, under: float = S5_BAND):
    """study_s5 holds the band at its parent's +-0.015; lm7s_enc02 ended at +-0.020 -> re-set it, held (no ladder underneath)"""
    ev = getattr(cfg.events, "encoder_offset", None)
    assert ev is not None and ev.func is mdp.randomize_encoder_offset and ev.mode == "reset" and "offset_range_per_joint" not in ev.params \
        and tuple(ev.params["offset_range"]) == (-under, under), f"[lm7t] study_s5's held band +-{under} (one band, reset event) underneath"
    assert list(ev.params["asset_cfg"].joint_names) == list(SW_ENC01_JOINTS), "[lm7t] the 13 leg + torso joints underneath"
    assert getattr(cfg.curriculum, "enc_ladder", None) is None, "[lm7t] no ladder underneath"
    assert float(band) > float(under), f"[lm7t] the new band +-{band} is wider than +-{under}"
    ev.params["offset_range"] = (-float(band), float(band))


def gene_enc_ladder_joint(cfg, levels, parent_it: int = IT, nodecay_term: str = NODECAY_TERM_UP, max_step: float = 1.25):
    """The encoder ladder with PER-JOINT rungs (mdp.encoder_offset_ladder, dict rungs -> offset_range_per_joint). Same promotion rule,
    gate and timing as lm7q's gene_enc_ladder_up. Loud when rung 0 is not the band underneath on every joint (iteration 0 would not be
    the parent's world), when a rung does not widen anything, when a joint widens more than x max_step in one rung (lm7q climbed x1.20 /
    x1.25 clean, a x1.53 jump is untested), or when a target joint (ankle pitch, hip roll) narrows.
    s6 (2026-11-24): the band underneath may be a PER-JOINT table (offset_range_per_joint, a parent held at the final rung of its own
    per-joint ladder, lm7t_t58w_surg); then rung 0 must equal that table joint by joint. Without one (every lm7t row) nothing changes."""
    ev = getattr(cfg.events, "encoder_offset", None)
    assert ev is not None and ev.func is mdp.randomize_encoder_offset and ev.mode == "reset", "[lm7t] the reset encoder event underneath"
    under = ev.params.get("offset_range_per_joint")
    lo, hi = (float(x) for x in ev.params["offset_range"])
    assert lo == -hi and hi > 0, f"[lm7t] a symmetric band underneath, got {(lo, hi)}"
    assert list(ev.params["asset_cfg"].joint_names) == list(SW_ENC01_JOINTS), "[lm7t] the 13 leg + torso joints underneath"
    assert cfg.observations.policy.joint_pos_rel.func is mdp.joint_pos_rel_encoder, "[lm7t] the policy reads the encoder frame"
    assert getattr(cfg.curriculum, "enc_ladder", None) is None, "[lm7t] no ladder underneath"
    assert len(levels) >= 2 and all(set(t) == set(RESID) for t in levels), "[lm7t] every rung names the 7 RESID patterns (13 joints)"
    if under:                                                      # s6: a per-joint band underneath -> rung 0 = it, joint by joint
        assert set(under) == set(RESID) and all(abs(float(levels[0][j]) - float(under[j])) < 1e-12 for j in RESID), \
            f"[lm7t] rung 0 = the per-joint band underneath {under}"
    else:
        assert all(abs(float(v) - hi) < 1e-12 for v in levels[0].values()), f"[lm7t] rung 0 = the band underneath +-{hi} on every joint"
    for i, (a, b) in enumerate(zip(levels, levels[1:])):
        assert any(b[j] > a[j] for j in RESID), f"[lm7t] rung {i + 1} widens at least one joint"
        assert all(b[j] <= max_step * a[j] + 1e-9 for j in RESID), f"[lm7t] rung {i + 1}: no joint widens more than x{max_step}"
        assert all(b[j] >= a[j] for j in TARGETS), f"[lm7t] rung {i + 1}: the target joints {TARGETS} never narrow"
    t = getattr(cfg.rewards, nodecay_term, None)
    assert t is not None and t.weight < 0, f"[lm7t] rewards.{nodecay_term} = a live price (the no-decay guard divides by its weight)"
    ev.params["offset_range_per_joint"] = dict(levels[0])          # rung 0, visible in env.yaml (draws = the uniform band's)
    cfg.curriculum.enc_ladder = CurrTerm(func=mdp.encoder_offset_ladder,
                                         params={"event_term_name": "encoder_offset", "levels": tuple(dict(x) for x in levels),
                                                 "survive_frac": ENC_SURVIVE, "gate_term": "track_lin_vel_xy", "gate_frac": None,
                                                 "min_hold_steps": ENC_HOLD_ITERS * STEPS_PER_IT,
                                                 "hold_until_step": (parent_it + ENC_WARMUP_ITERS) * STEPS_PER_IT,
                                                 "nodecay_term": nodecay_term, "nodecay_tol": NODECAY_TOL})


def lm7t_row(cfg, weights: str, noise: str):
    """one grid cell: the weight set on lm7s_enc02's env (band +-0.020) + the noise group"""
    assert weights in WEIGHTS and noise in ("hold", "uni", "cover", "surg"), f"[lm7t] unknown row {weights} / {noise}"
    study_s5(cfg, **WEIGHTS[weights])
    gene_band_to(cfg, HOLD_BAND)
    if noise == "uni":
        gene_enc_ladder_up(cfg, levels=UNI, parent_it=IT)
    elif noise == "cover":
        gene_enc_ladder_joint(cfg, COVER)
    elif noise == "surg":
        gene_enc_ladder_joint(cfg, SURG)


# ── sfens: the s5 trial as the parent, the lm7s ladder on it ──
SFENS = {"t58": ("s5_stillness_t58_2026-11-21", 180950, W_T58),     # 180950 mod 125 = 75 -> 0.0175 at +425, 0.020 at +800 earliest
         "t94": ("s5_stillness_t94_2026-11-22", 181145, W_T94)}     # 181145 mod 125 = 20 -> +480 / +855


def lm7t_sfens(cfg, trial: str):
    """the s5 trial's env (study_s5 at its nine levers, band held +-0.015) + lm7s's ladder 0.015 -> 0.0175 -> 0.020 timed from its pick"""
    _, it, w = SFENS[trial]
    study_s5(cfg, **w)
    gene_enc_ladder_up(cfg, levels=ENC_LADDER_02, parent_it=it)
