"""study s6 (2026-11-24): encoder DR + s5's quality -- the study gene. Design: aspired-isaac-lab scripts/study/S6_DESIGN.md (sections 1, 2,
6, 7), space scripts/study/space_s6.yaml.

Operator 2026-11-24: "encoder DR + s5's quality = s6" ... "I am DONE with queueing the runs myself and trying to combine them ... find the
favourable combination ... is EXACTLY the job of a study."

PARENT = a categorical study parameter (the warmstart checkpoint), one of S6_PARENTS. Each parent's env is rebuilt from ITS OWN chain:
  t58 / t94   s5_stillness trials @180950 / @181145 = study_s5 at the trial's nine levers (lm7t_env_cfg.W_T58 / W_T94), band HELD at
              +-0.015 (no ladder). At every s6 gene's default the env.yaml is the milestone's, key for key.
  enc02_uni   lm7t_enc02_uni @187144 (the only policy confirmed good on the robot, 2026-11-24) = study_s5 at its defaults (t28's weights)
              + the uniform ladder 0.020 -> 0.025 it climbed; as an s6 parent its FINAL rung +-0.025 is HELD (s5's / lm7t's convention:
              iteration 0 = the parent's world; a ladder would restart at its rung 0). Its centre env.yaml differs from the milestone's in
              exactly that: events.encoder_offset.params.offset_range [-0.02, 0.02] -> [-0.025, 0.025], curriculum.enc_ladder removed.
              NOT in the space's parent list until the operator adds it (one line in space_s6.yaml); defined here so that line is all.

LEVERS (all optional keywords; absent / None = the parent's own value; the study's jobs state every lever):
  weights (absolute, the s5 lever names = <reward term>_w; the parent's values are the centre):
    track_lin_vel_xy_w      rewards.track_lin_vel_xy.weight  (study_s5's own lever; t58 8.3361, t94 9.2597, enc02 10.5824)
    joint_deviation_arms_w  rewards.joint_deviation_arms.weight (study_s5's; -8.2896 / -9.1319 / -8.5399)
    arm_motion_walking_w    rewards.arm_motion_walking.weight (study_s5's; -0.8857 / -1.6289 / -0.8474)
    track_ang_vel_z_w       rewards.track_ang_vel_z.weight (NEW as a lever; 14.0 in every parent; gene_ang_weight below)
    The other five s5 levers (base_angular_velocity_w, flat_orientation_l2_w, torso_roll_walk_w, torso_ang_vel_w, torso_pitch_w,
    arm_adduct_w) stay at the PARENT's values: they are not s6 levers (lever-grip check on the 119 s5 lever trials: none of them grips a
    quantity s6 scores, see space_s6.yaml).
  encoder genes (rad; s6_bands.py): enc_ap_top, enc_hr_top, enc_floor (0 = absent = that group keeps the parent's band), enc_hold_its
    (iterations on a rung before the next check, default lm7m's 300 = 375 in practice at the 125-it episode boundary). Any gene that
    moves a joint -> lm7t's per-joint ladder (lm7t_env_cfg.gene_enc_ladder_joint, unchanged) from the parent's band to the target
    table, timed from the parent's pick (no promotion before pick + 400 it: the critic warm-up + 100).
"""
from unitree_rl_lab.tasks.locomotion import mdp

from . import s6_bands as B
from .lm7m_env_cfg import ENC_HOLD_ITERS, STEPS_PER_IT
from .lm7t_env_cfg import W_T58, W_T94, UNI, SFENS, IT as LM7T_IT, gene_band_to, gene_enc_ladder_joint
from .s5_env_cfg import study_s5, S5_BAND
from .study_env_cfg import RESID

assert B.RESID == RESID, "[s6] s6_bands.RESID = study_env_cfg.RESID (the lineage check derives the rungs from s6_bands)"

S6_PARENTS = {   # name -> milestone, pick, the parent's study_s5 keywords, its encoder band (uniform half-width, held at iteration 0)
    "t58": dict(milestone=SFENS["t58"][0], it=SFENS["t58"][1], weights=W_T58, band=S5_BAND),
    "t94": dict(milestone=SFENS["t94"][0], it=SFENS["t94"][1], weights=W_T94, band=S5_BAND),
    "enc02_uni": dict(milestone="lm7t_enc02_uni_2026-11-23", it=187144, weights={}, band=UNI[-1]),
}
assert (S6_PARENTS["t58"]["it"], S6_PARENTS["t94"]["it"]) == (180950, 181145) and LM7T_IT == 183145, "[s6] the s5 picks; lm7t's parent"
WEIGHT_LEVERS = ("track_lin_vel_xy_w", "joint_deviation_arms_w", "arm_motion_walking_w")   # study_s5's own keywords
ANG_W0 = 14.0                                       # rewards.track_ang_vel_z.weight in every parent (study_env_cfg ledger)


def gene_ang_weight(cfg, weight: float, w0: float = ANG_W0):
    """rewards.track_ang_vel_z.weight = weight (an INCOME: > 0). Loud when the term is missing or not at the parents' 14.0 underneath. The
    std ladder (curriculum.track_std) gates on its income RELATIVE to its weight, so the gate is unchanged in kind."""
    t = getattr(cfg.rewards, "track_ang_vel_z", None)
    assert t is not None and t.weight == w0, f"[s6] rewards.track_ang_vel_z at the parents' {w0} underneath, got {None if t is None else t.weight}"
    assert float(weight) > 0.0, f"[s6] track_ang_vel_z_w is an income (> 0), got {weight}"
    t.weight = float(weight)


def gene_s6_bands(cfg, parent: dict, ap_top: float = 0.0, hr_top: float = 0.0, floor: float = 0.0, hold_its: int = ENC_HOLD_ITERS):
    """the encoder genes -> s6_bands' target table from the parent's band b0. Nothing moves -> nothing is touched (the parent's env).
    Something widens -> lm7t's per-joint ladder b0 -> table (rung 0 = b0 everywhere), the promotion hold = hold_its. Only narrowing (a
    parent wider than the genes, e.g. enc02_uni at 0.025 with every target <= 0.025) -> the narrowed table HELD as the band (no ladder: a
    narrower band is an easier world, nothing to climb)."""
    b0 = float(parent["band"])
    table = B.targets(b0, ap_top, hr_top, floor)
    if all(abs(v - b0) < 1e-12 for v in table.values()):
        return None
    rungs = B.ladder(b0, table)
    ev = cfg.events.encoder_offset
    if not rungs:
        assert "offset_range_per_joint" not in ev.params and tuple(ev.params["offset_range"]) == (-b0, b0), f"[s6] the parent's band +-{b0} underneath"
        ev.params["offset_range_per_joint"] = dict(table)
        print(f"[s6] encoder band NARROWED and held (nothing widens): {table}", flush=True)
        return table
    gene_enc_ladder_joint(cfg, rungs, parent_it=int(parent["it"]))
    hold = int(hold_its)
    assert 125 <= hold <= 1000, f"[s6] enc_hold_its in [125, 1000] (one 125-it episode .. 8), got {hold}"
    cfg.curriculum.enc_ladder.params["min_hold_steps"] = hold * STEPS_PER_IT
    print(f"[s6] encoder ladder {len(rungs) - 1} rungs from +-{b0} to {table} (sum b^2 {B.sum_b2(table) * 1e3:.2f}e-3), hold {hold} it, "
          f"no promotion before it {int(parent['it']) + 400}", flush=True)
    return rungs


def study_s6(cfg, parent: str = "t58", track_lin_vel_xy_w=None, joint_deviation_arms_w=None, arm_motion_walking_w=None,
             track_ang_vel_z_w=None, enc_ap_top=0.0, enc_hr_top=0.0, enc_floor=0.0, enc_hold_its=ENC_HOLD_ITERS):
    """the parent's env (study_s5 at its own nine levers, its band held) + the s6 levers. Every lever at its default (None / 0 / 300) =
    the parent's env bit for bit (enc02_uni: + its final rung held, see the module docstring)."""
    assert parent in S6_PARENTS, f"[s6] unknown parent {parent!r} (known {sorted(S6_PARENTS)})"
    P = S6_PARENTS[parent]
    w = dict(P["weights"])
    for k, v in zip(WEIGHT_LEVERS, (track_lin_vel_xy_w, joint_deviation_arms_w, arm_motion_walking_w)):
        if v is not None:
            w[k] = float(v)
    study_s5(cfg, **w)                                   # band held at +-0.015 underneath
    if P["band"] != S5_BAND:
        gene_band_to(cfg, P["band"], under=S5_BAND)      # enc02_uni: its final rung, held
    if track_ang_vel_z_w is not None and float(track_ang_vel_z_w) != ANG_W0:
        gene_ang_weight(cfg, track_ang_vel_z_w)
    gene_s6_bands(cfg, P, enc_ap_top, enc_hr_top, enc_floor, enc_hold_its)
    assert cfg.observations.policy.joint_pos_rel.func is mdp.joint_pos_rel_encoder, "[s6] the policy reads the encoder frame"
