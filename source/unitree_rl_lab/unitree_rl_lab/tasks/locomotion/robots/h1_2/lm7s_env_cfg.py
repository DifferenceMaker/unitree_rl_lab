"""lm7s (2026-11-23): the encoder ladder continued to +-0.020 rad on two lm7r policies (authored + smoked; the launch is the operator's word):
  lm7s_enc02      on lm7r_encup_t28w_2026-11-20 @178146 (the s5 parent, the 11-20 robot pick; exam 63.1)
  lm7s_t35_enc02  on lm7r_t35_enc_2026-11-20 @176146 (lm7r's only full YES, exam 67.1, never robot-tested)

Operator 2026-11-23 ~00:00: "encoder run for 0.02. Worth it? We tested 0.015 and it went well. The best. ... I think it is worth training
one run for that in order to see if it perhaps fixes the slight right lean we still have. I think use this work pc and train it
overnight. 4k envs 5k iters?"

Parent: lm7r_encup_t28w_2026-11-20 @178146 = lm7q_enc_up + t28's nine s4 weights, trained on the ladder +-0.010 -> 0.012 -> 0.015 rad
(~2650 of its 3500 it at 0.015). The operator's robot pick 11-20 ("much cleaner and organized") and the s5_stillness parent, so the robot
A/B is ONE variable: the band (same weights, same envs, same procedure as lm7q).

Chain: study_s4(**S4_T28) (= lm7r_encup_t28w's env, the band held at +-0.010 underneath) -> s5's gene_band_hold(0.015) (the parent's
final rung; iteration 0 = the parent's world) -> lm7q's gene_enc_ladder_up with rungs (0.015, 0.0175, 0.020) timed from @178146.
None of the three genes is modified here. So the smoke's env.yaml differs from the milestone's in the band only:
    events.encoder_offset.params.offset_range     (-0.010, 0.010) -> (-0.015, 0.015)   (the parent's ladder moved it at run time)
    curriculum.enc_ladder.params.levels           (0.010, 0.012, 0.015) -> (0.015, 0.0175, 0.020)
    curriculum.enc_ladder.params.hold_until_step  (174647 + 400) x 24 -> (178146 + 400) x 24

Why 0.020: the robot's measured residual (study_env_cfg.RESID) is hip roll 0.020, ankle pitch 0.0305, ankle roll 0.013 rad. +-0.020 is
the first band that covers the hip-roll residual (0.015 covered 75 %; the right lean is a roll asymmetry) and covers 66 % of the ankle
pitch (0.015: 49 %). A fixed +-0.03 broke training (p16_dr enc03), so the band grows by rungs again; the steps (x1.17, x1.14) are smaller
than lm7q's (x1.20, x1.25), which climbed clean (survival 0.996, std 0.55).

Timing (STEPS_PER_IT 24, episode 3000 steps = 125 it): 178146 mod 125 = 21 -> boundaries at +104, +229, +354, +479, +604, +729, +854;
hold_until = +400 -> 0.0175 at +479 at the earliest, then >= 300 it on the rung -> 0.020 at +854 at the earliest, which leaves ~4150 of
5000 iterations on the top rung.
"""
from .lm7q_env_cfg import gene_enc_ladder_up
from .lm7r_env_cfg import S4_T28, S4_T35
from .s5_env_cfg import gene_band_hold, S5_BAND, S5_PARENT_MILESTONE, S5_PARENT_IT
from .study_env_cfg import study_s4

PARENT, IT = "lm7r_encup_t28w_2026-11-20", 178146
T35E, T35E_IT = "lm7r_t35_enc_2026-11-20", 176146      # 176146 mod 125 = 21 too -> the same boundaries (+104, +479, +854)
ENC_LADDER_02 = (0.015, 0.0175, 0.020)   # rad: 0.86 / 1.00 / 1.15 deg per joint per episode, uniform; the first rung = the parent's final band

assert (PARENT, IT) == (S5_PARENT_MILESTONE, S5_PARENT_IT) and ENC_LADDER_02[0] == S5_BAND, "[lm7s] parent = the s5 parent @178146; first rung = its final band"


def lm7s_enc02(cfg):
    """lm7r_encup_t28w's env with its ladder replaced: the band starts at the parent's final +-0.015 and climbs to +-0.020"""
    study_s4(cfg, **S4_T28)
    gene_band_hold(cfg, ENC_LADDER_02[0])
    gene_enc_ladder_up(cfg, levels=ENC_LADDER_02, parent_it=IT)


def lm7s_t35_enc02(cfg):
    """lm7r_t35_enc's env (study_s4 at t35's nine weights; it climbed 0.010 -> 0.015 timed from 172647) with the ladder replaced the same
    way: +-0.015 (its final band) -> 0.0175 -> 0.020, timed from @176146. Operator 2026-11-23: "I remember there was one run which was
    better than the s5 parent in the exam score ... Maybe it is worth training another run with that too?" """
    study_s4(cfg, **S4_T35)
    gene_band_hold(cfg, ENC_LADDER_02[0])
    gene_enc_ladder_up(cfg, levels=ENC_LADDER_02, parent_it=T35E_IT)
