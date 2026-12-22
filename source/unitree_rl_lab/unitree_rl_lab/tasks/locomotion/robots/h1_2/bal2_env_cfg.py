"""bal2 (2026-12-22): the next BALANCE study from p17_hist_enc (decisions 2026-12-17 / 12-21; design: unitree_rl_lab-ik/logs/
bal2_scaffold_2026-12-17/BAL2_DESIGN.md). ONE gene, five levers; every lever at its centre = the parent's own call bit for bit:

    study_bal2(cfg)                                    = study_p17(cfg, <p17_hist_enc's keywords>): the parent's env
    study_bal2(cfg, bank_prob=p)        p >= 0.02     + p of the resets from the s10_t90 handover bank (+ the 0.8 rad tilt termination,
                                                        coupled as in p17), the IK arm command starts at the bank's arm pose
    study_bal2(cfg, adr_wmax=w)         w >= 0.005    + ADR over the stick friction (p17's quantile_multi gate at 90 %), from w 0
                                                        (x0.90 .. x1.10) up to w (half-width h = 0.10 + 0.40 w); w_max = the lever
    study_bal2(cfg, torso_lin_std=s)    s < 0.15      rewards.torso_stability_lin params.std_lin (the parent 0.15)
    study_bal2(cfg, upright_std=s)      s < 0.0314    rewards.upright_bonus params.std (via study_bal1's upright_bonus_std)
    study_bal2(cfg, hand_sigma=s)       s < 0.20      rewards.hand_still params.sigma (via study_bal1's hand_still_sigma)

Job line (the queue's edit_raw):
    __import__("unitree_rl_lab.tasks.locomotion.robots.h1_2.bal2_env_cfg", fromlist=["x"]).study_bal2(self, bank_prob=..., ...)
TASK = Unitree-H1_2-Balance-HipsArm-DR (no task of its own), WARMSTART = milestones/p17_hist_enc_2026-12-14 (model_88725).

FROZEN (decision 2026-12-17): history 5, the BASE encoder ladder (parent_it 84274 = the parent's own keyword, so the ladder's
hold_until_step = (84274 + 400) x 24 stays the parent's key; NOTE: a warm start from 88725 with --resume_curriculum is past that step,
so the warm-up guard is inert and the ladder re-climbs from rung 0 at the first scored boundaries -- BAL2_TRAINING_2026-12-22.md;
option c, PENDING decision, default off: study_bal2(cfg, enc_start_rung="top" / 9) starts it at the top rung, b_max 0.042, gene_enc_start),
every bal1 weight; the critic-offset trait OFF. The three widths may be frozen by the space file (variant A): the gene takes them as
keywords with the parent's values as defaults, so freezing needs no code.

ADR OFF (adr_wmax < 0.005) = the parent's world: p17_hist_enc has no ADR event and its checkpoint no ADR state, so there is no width a
warm start could restore and nothing to pin (s10's pin: gene_adr_off, an ADR underneath); the gene asserts none is underneath.
"""
from . import p17_env_cfg as P17E

BAL2_PARENT = dict(milestone="p17_hist_enc_2026-12-14", it=88725, task="Unitree-H1_2-Balance-HipsArm-DR",
                   model_md5="25f76328841e8aee42cf5c65a1d6f340")
# p17_hist_enc's study_p17 keywords, copied verbatim from milestone_checkpoints/p17_hist_enc_2026-12-14/overrides.json
PARENT_ARGS = dict(hand_still_w=-2.3477, upright_bonus_w=1.5, upright_bonus_std=0.0314, torso_ang_vel_w=-0.5054, torso_lin_vel_xy_w=-8.6099,
                   base_pos_xy_l2_from_spawn_w=-0.25, feet_air_time_step_w=-0.7624, hand_still_sigma=0.2, hand_still_beta=3.0,
                   parent_it=84274, history_length=5, enc_ladder=True)
# THE BANK: recorded 2026-12-22 from s10_t90 (s10_t90_2026-12-19 @204944, md5 8d7566453655bf57ed8c5f039d6bc9b7) with the 12-14 recorder
# (logs/bal2_scaffold_2026-12-17/bank/record_pose_bank_bal2.py, seed 11): 40000 states x 51 joints. A basename = aspired-isaac-lab/assets/
# pose_banks/<name> (mdp/lm7f._bank_path).
BAL2_BANK = "walk_s10_t90_handover_2026-12-22.pt"
BAL2_BANK_MD5 = "2265fa57ded2636da898c27257c4627a"

P0 = dict(bank_prob=0.0, adr_wmax=0.0, torso_lin_std=0.15, upright_std=0.0314, hand_sigma=0.20)
RANGE = dict(bank_prob=(0.0, 0.40), adr_wmax=(0.0, 1.0), torso_lin_std=(0.07, 0.15), upright_std=(0.016, 0.0314), hand_sigma=(0.05, 0.20))
BANK_OFF = 0.02            # bank_prob below this = no bank (the parent)
ADR_OFF = 0.005            # adr_wmax below this = no ADR (the parent's world: no joint friction)
ADR_EVENT = "adr"          # adr_env_cfg.EVENT: the reset event gene_adr_p17 adds; its params.settings build the AdrState
ADR_HALF0, ADR_HALF1 = 0.10, 0.50   # the stick band's half-width at w 0 / w 1 (adr_ranges stick: x0.9-1.1 .. x0.5-1.5)
TORSO_LIN = "torso_stability_lin"   # rewards.torso_stability_lin: torso_stability_bonus, w 3.0, std_lin 0.15, std_ang 1e6 (the parent)
TORSO_LIN_PARENT = dict(weight=3.0, std_lin=0.15, std_ang=1.0e6)
assert set(P0) == set(RANGE) and all(RANGE[k][0] <= P0[k] <= RANGE[k][1] for k in P0), "[bal2] every centre inside its range"
assert P0["upright_std"] == PARENT_ARGS["upright_bonus_std"] and P0["hand_sigma"] == PARENT_ARGS["hand_still_sigma"], "[bal2] centres = the parent"


def _same(a, b) -> bool:
    return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(b)))


def _check(name: str, v) -> float:
    lo, hi = RANGE[name]
    assert lo - 1e-12 <= float(v) <= hi + 1e-12, f"[bal2] {name} {v} outside [{lo}, {hi}]"
    return float(v)


def adr_half(w: float) -> float:
    """the stick band's half-width (a share of each joint's centre) at ADR width w"""
    return ADR_HALF0 + float(w) * (ADR_HALF1 - ADR_HALF0)


def gene_torso_lin_std(cfg, std_lin: float):
    """rewards.torso_stability_lin params.std_lin: the parent's term (asserted), only its width changes"""
    from unitree_rl_lab.tasks.locomotion.mdp import rewards as R

    t = getattr(cfg.rewards, TORSO_LIN, None)
    assert t is not None and t.func is R.torso_stability_bonus and _same(t.weight, TORSO_LIN_PARENT["weight"]) \
        and _same(t.params["std_lin"], TORSO_LIN_PARENT["std_lin"]) and _same(t.params["std_ang"], TORSO_LIN_PARENT["std_ang"]), \
        f"[bal2] rewards.{TORSO_LIN} = the parent's torso_stability_bonus (w 3.0, std_lin 0.15, std_ang 1e6) underneath, got {t}"
    t.params["std_lin"] = float(std_lin)
    print(f"[bal2] torso_lin_std {float(std_lin):g}: rewards.{TORSO_LIN} std_lin 0.15 -> {float(std_lin):g} m/s (w 3.0 kept; a 0.025 m/s rock "
          f"costs 3 x 0.025^2 / std^2 = {3 * 0.025 ** 2 / float(std_lin) ** 2:.3f} /s, the parent 0.083)", flush=True)


def enc_start_index(v, n_levels: int) -> int:
    """enc_start_rung -> the rung index: None / "off" / 0 = 0 (the parent's ladder from rung 0); "top" = the last rung; an integer (an
    integral float too: study.py writes job.fixed numbers as repr(float)) = that rung, a negative one counted from the top"""
    if v is None or (isinstance(v, str) and v.lower() == "off"):
        return 0
    if isinstance(v, str) and v.lower() == "top":
        return n_levels - 1
    assert float(v) == int(float(v)), f"[bal2] enc_start_rung {v!r}: a whole rung number"
    k = int(float(v))
    k = k + n_levels if k < 0 else k
    assert 0 <= k < n_levels, f"[bal2] enc_start_rung {v!r} outside the ladder's rungs 0..{n_levels - 1}"
    return k


def gene_enc_start(cfg, v) -> int:
    """(option c, 2026-12-22; PENDING decision, default off) the parent's encoder ladder starts at rung k instead of rung 0:
    curriculum.enc_ladder.func -> mdp/p17.encoder_offset_ladder_still_from + params.start_level k, and the reset event's
    offset_range_per_joint = rung k (the band in force from the first draw, visible in env.yaml). k 0 writes nothing."""
    from unitree_rl_lab.tasks.locomotion.mdp import p17 as P17

    t = getattr(cfg.curriculum, "enc_ladder", None)
    assert t is not None and t.func is P17.encoder_offset_ladder_still and "start_level" not in t.params, \
        f"[bal2] the parent's ladder (mdp/p17.encoder_offset_ladder_still, no start_level) underneath, got {t}"
    levels = t.params["levels"]
    k = enc_start_index(v, len(levels))
    if k == 0:
        return 0
    ev = getattr(cfg.events, t.params["event_term_name"])
    assert dict(ev.params["offset_range_per_joint"]) == dict(levels[0]), f"[bal2] the reset event at rung 0 underneath, got {ev.params}"
    t.func = P17.encoder_offset_ladder_still_from
    t.params["start_level"] = k
    ev.params["offset_range_per_joint"] = dict(levels[k])
    b0, bk = max(levels[0].values()), max(levels[k].values())
    print(f"[bal2] enc_start_rung {v!r}: the encoder ladder starts at rung {k} of {len(levels) - 1} (b_max {b0:.4f} -> {bk:.4f}"
          f"{', the TOP: no promotion left, the band stays fixed' if k == len(levels) - 1 else ''}); events.{t.params['event_term_name']} "
          f"offset_range_per_joint = rung {k}", flush=True)
    return k


def study_bal2(cfg, bank_prob=P0["bank_prob"], adr_wmax=P0["adr_wmax"], torso_lin_std=P0["torso_lin_std"], upright_std=P0["upright_std"],
               hand_sigma=P0["hand_sigma"], enc_start_rung=None):
    """the parent's job (study_p17 at p17_hist_enc's keywords) + the bal2 levers (module doc). Every keyword at its default = the parent.
    enc_start_rung (not a lever; PENDING decision): None / 0 = the parent's ladder from rung 0; "top" / 9 / -1 = start at the top rung."""
    lv = {k: _check(k, v) for k, v in dict(bank_prob=bank_prob, adr_wmax=adr_wmax, torso_lin_std=torso_lin_std, upright_std=upright_std,
                                             hand_sigma=hand_sigma).items()}
    kw = dict(PARENT_ARGS)
    kw.update(upright_bonus_std=lv["upright_std"], hand_still_sigma=lv["hand_sigma"])   # study_bal1 applies them only off the parent's value
    bank_on, adr_on = lv["bank_prob"] >= BANK_OFF, lv["adr_wmax"] >= ADR_OFF
    if bank_on:
        kw.update(bank=True, bank_file=BAL2_BANK, bank_prob=lv["bank_prob"])
    if adr_on:
        kw.update(adr=True)
    else:
        assert getattr(cfg.events, ADR_EVENT, None) is None, f"[bal2] no events.{ADR_EVENT} underneath (the parent's world has none to pin)"
    P17E.study_p17(cfg, **kw)
    print(f"[bal2] the parent {BAL2_PARENT['milestone']} @{BAL2_PARENT['it']} re-applied: study_p17 with "
          f"{', '.join(f'{k} {v}' for k, v in PARENT_ARGS.items())}", flush=True)
    if adr_on:
        ev = getattr(cfg.events, ADR_EVENT, None)
        assert ev is not None and "settings" in ev.params, f"[bal2] events.{ADR_EVENT} built by gene_adr_p17"
        st = ev.params["settings"]
        assert _same(st["w_max"], 1.0) and _same(st["w_min"], 0.0) and all(_same(w, 0.0) for w in ev.params["init"].values()), \
            f"[bal2] p17's ADR (w in [0, 1] from 0) underneath, got settings {st}, init {ev.params['init']}"
        st["w_max"] = lv["adr_wmax"]
        print(f"[bal2] adr_wmax {lv['adr_wmax']:g}: events.{ADR_EVENT} settings w_max 1 -> {lv['adr_wmax']:g}: the band starts at w 0 = "
              f"x{1 - adr_half(0):.2f} .. x{1 + adr_half(0):.2f} and widens by {st['delta']:g} per pass up to x{1 - adr_half(lv['adr_wmax']):.3f} .. "
              f"x{1 + adr_half(lv['adr_wmax']):.3f}", flush=True)
    if not _same(lv["torso_lin_std"], P0["torso_lin_std"]):
        gene_torso_lin_std(cfg, lv["torso_lin_std"])
    gene_enc_start(cfg, enc_start_rung)                                                 # None / 0: nothing written
    off = [k for k, v in lv.items() if _same(v, P0[k]) or (k == "bank_prob" and not bank_on) or (k == "adr_wmax" and not adr_on)]
    print(f"[bal2] levers {', '.join(f'{k} {v:g}' for k, v in lv.items())}; at the parent's value / off: {off if off else 'none'}"
          f"{f'; bank {BAL2_BANK} (md5 {BAL2_BANK_MD5})' if bank_on else ''}", flush=True)
