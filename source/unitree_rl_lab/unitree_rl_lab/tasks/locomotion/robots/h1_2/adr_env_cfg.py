"""ADR gene (2026-12-07): automatic domain randomisation of the plant on top of the s8 / stick genes. A NEW cfg variant, default OFF:
nothing calls it unless a job does, and study_s8_adr(cfg, adr=False, **kw) IS study_s8_stick(cfg, **kw) (proof: the lineage dumps of
scripts/stick/dump_env_cfg.py, byte-identical env.yaml). The mechanism: mdp/adr.py + mdp/adr_state.py; the ranges: adr_ranges.py.

    study_s8_adr(cfg)                                  ADR over all five groups (stick, gain, delay, com, misc) from w = 0, the s8 parent's
                                                       rewards; the encoder band keeps its own ladder (s8's dr_enc_ankle)
    study_s8_adr(cfg, adr_groups=("stick", "delay"), adr_init={"stick": 0.2})
    study_s8_adr(cfg, adr_ranges={"delay": {"centre_ms": 8.0}}, dr_enc_ankle=0.5, lin_l1_w=-5.0)   any study_s8 / study_s8_stick keyword
    study_s8_adr(cfg, adr_plant="g3", stick_centre="side")    (2026-12-09) the w = 0 bands of gain / delay / com / misc centred on a
                                                       FITTED PLANT ("n3best", "g3", or "span" = the hull of both): fitted_plants.py.
                                                       The four groups must be ADR-driven; the plant sets their centre / half0 keys (an
                                                       adr_ranges key it sets too is refused); friction stays the gantry's (the stick
                                                       group or the stick gene, untouched). env.yaml records it: events.adr.params.plant
    study_s8_adr(cfg, adr_rule="quantile")            (2026-12-09) the QUANTILE pass rule (mdp/adr_state.py's doc): an edge episode passes
                                                       if it did not fall and tracks at least as well as the worst 5 % of the recent
                                                       nominal episodes GIVEN its standing share f_s; adr_q_pct (0.05..0.08), adr_ref_n
                                                       (2048) its settings. Adds events.adr_count (the per-step standing count, an
                                                       interval event appended last) and rule / q_pct / ref_n to events.adr.params.settings.
                                                       The default adr_rule="rho" writes neither: env.yaml byte-identical to before.

Job line (the queue's edit_raw):
    __import__("unitree_rl_lab.tasks.locomotion.robots.h1_2.adr_env_cfg", fromlist=["x"]).study_s8_adr(self)

What ADR on changes in the cfg (and nothing else): events.adr (mdp.adr.adr_reset, reset mode, after the trunk's randomize_motor_strength)
and curriculum.adr (mdp.adr.adr_gate); for the delay group every actuator group becomes s8's S8PlantActuatorCfg with a history for the
widest delay; for the misc group the policy's projected_gravity / base_ang_vel read through the IMU mount (s8's dr_misc observation swap);
for the com group the reset-time mass event add_hand_payload moves after events.adr (same term, same params: it reads PhysX fresh, so the
ADR's cached mass rows -- mdp/adr.py _physx -- never overwrite its wrists). No reward term is added or changed: ADR moves the plant's
ranges only, and its gate reads the reward manager's existing planar-tracking episode sum.

Refused (adr_ranges.check_settings): a group both ADR-driven and given a fixed s8 scale > 0 (dr_gain / dr_delay / dr_com / dr_misc), stick
ADR with stick_scale > 0 or a stick_band, s8's dr_fric with stick ADR, p_boundary outside (0, 1), t_lo >= t_hi, t_hi below 0.9 (the
standing 90 % decision, 2026-12-07), adr_init outside [w_min, w_max] or naming a group that is not ADR-driven; with adr=False, any adr_*
keyword away from its default; (adr_ranges.rule_settings) an unknown adr_rule, adr_q_pct / adr_ref_n with the rho rule, adr_q_pct outside
0.05..0.08, adr_ref_n < 256; the quantile rule on a tracking term without the standing split (cmd_thr / std_stand).
"""
from isaaclab.actuators import IdealPDActuator
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg

from unitree_rl_lab.tasks.locomotion import mdp
from unitree_rl_lab.tasks.locomotion.mdp import adr as ADR

from . import adr_ranges as RA
from . import fitted_plants as FP

EVENT = "adr"
COUNT_EVENT = "adr_count"
ADR_DEFAULTS = dict(adr_groups=RA.GROUPS, adr_init=None, adr_ranges=None, adr_track_term="track_lin_vel_xy", adr_restore=True,
                    adr_plant=None, **{f"adr_{k}": v for k, v in RA.SETTINGS.items()},
                    **{f"adr_{k}": v for k, v in RA.RULE_SETTINGS.items()})


def _check_track_term(cfg, term: str, quantile: bool = False):
    t = getattr(cfg.rewards, term, None)
    assert t is not None and float(t.weight) > 0.0, f"[adr] the gate reads rewards.{term}: present with a weight > 0"
    if quantile:                         # f_s = the reward's own standing gate (|cmd| < cmd_thr switches its kernel to std_stand)
        assert "cmd_thr" in t.params and "std_stand" in t.params, \
            f"[adr] adr_rule 'quantile' models q by the standing split of rewards.{term} (params cmd_thr / std_stand): it has {sorted(t.params)}"


def _add_count_event(cfg, track_term: str):
    """events.adr_count (mdp/adr.py adr_count), every step, appended LAST: after every interval event that writes the command (lm7h's
    handover_command_hold); the trunk's own pattern for an every-step event (interval 0 s, global time)"""
    assert getattr(cfg.events, COUNT_EVENT, None) is None, f"[adr] events.{COUNT_EVENT} exists"
    setattr(cfg.events, COUNT_EVENT, EventTerm(func=ADR.adr_count, mode="interval", interval_range_s=(0.0, 0.0), is_global_time=True,
                                               params={"event_term_name": EVENT}))
    inter = [n for n, t in vars(cfg.events).items() if t is not None and t.mode == "interval"]
    assert inter[-1] == COUNT_EVENT, f"[adr] {COUNT_EVENT} must be the last interval event, got {inter}"
    print(f"[adr] quantile rule: events.{COUNT_EVENT} counts the standing steps (|cmd| < rewards.{track_term}.cmd_thr) after the interval "
          f"events {inter[:-1]}", flush=True)


def _prepare_plant(cfg, groups, table: dict):
    """the plant underneath each ADR group, checked / made ready (the s8 / stick genes' own checks)"""
    from .s8_env_cfg import _plant_actuators
    from .stick_env_cfg import _check_plant

    robot = cfg.scene.robot
    if "stick" in groups:
        _check_plant(cfg)                                  # explicit leg / torso actuators, no friction configured, no s8 Coulomb
    if "gain" in groups:
        ev = cfg.events.randomize_motor_strength
        assert ev.mode == "reset" and tuple(ev.params["stiffness_distribution_params"]) == (1.0, 1.0) \
            and tuple(ev.params["damping_distribution_params"]) == (1.0, 1.0), "[adr gain] the trunk's gain event at scale 1 underneath"
        for name, a in robot.actuators.items():
            assert issubclass(a.class_type, IdealPDActuator), f"[adr gain] actuator {name}: an explicit PD (IdealPD) underneath"
    if "delay" in groups:
        dmax = float(table["delay"]["delay_steps"][3])
        for a in _plant_actuators(cfg).values():
            a.max_delay_steps = max(float(a.max_delay_steps), dmax)
    if "com" in groups:
        ab = cfg.events.add_base_mass
        assert ab.mode == "startup" and tuple(ab.params["mass_distribution_params"]) == (0.0, 0.0), "[adr com] the trunk's torso mass event adds 0"
        assert getattr(cfg.events, "s8_torso_com_mass", None) is None, "[adr com] s8's CoM event is off"
    if "misc" in groups:
        P = cfg.observations.policy
        assert getattr(cfg.events, "s8_imu_mount", None) is None, "[adr misc] s8's IMU mount event is off"
        assert P.projected_gravity.func is mdp.projected_gravity and P.base_ang_vel.func is mdp.base_ang_vel, "[adr misc] isaaclab's gravity / gyro underneath"
        assert not P.projected_gravity.params and not P.base_ang_vel.params, "[adr misc] no params on the policy's gravity / gyro underneath"
        P.projected_gravity.func = mdp.projected_gravity_imu_mount_env
        P.base_ang_vel.func = mdp.base_ang_vel_imu_mount_env
    if "enc" in groups:
        # (2026-12-09) the ADR's enc group IS the encoder band: the trunk's reset event and every ladder writing it go, so that
        # env.encoder_offset has ONE writer (s8's dr_enc_ankle > 0 next to the enc group is refused by adr_ranges.check_settings)
        from unitree_rl_lab.tasks.locomotion.mdp.lm7l import ArmGravityFFEncJointPositionAction
        ev = getattr(cfg.events, "encoder_offset", None)
        assert ev is not None and ev.func is mdp.randomize_encoder_offset and ev.mode == "reset", \
            "[adr enc] the trunk's reset encoder event underneath"
        assert cfg.observations.policy.joint_pos_rel.func is mdp.joint_pos_rel_encoder, "[adr enc] the policy observes q + e"
        acts = [n for n, t in vars(cfg.actions).items() if t is not None and getattr(t, "class_type", None) is not None]
        assert acts and all(issubclass(getattr(cfg.actions, n).class_type, (mdp.RobustJointPositionAction, ArmGravityFFEncJointPositionAction))
                            for n in acts), f"[adr enc] the action term(s) {acts} apply the target - e"
        lad = [n for n, t in vars(cfg.curriculum).items() if t is not None and (t.params or {}).get("event_term_name") == "encoder_offset"]
        for n in lad:
            delattr(cfg.curriculum, n)
        delattr(cfg.events, "encoder_offset")
        other = [n for n, t in vars(cfg.events).items() if t is not None and t.func is mdp.randomize_encoder_offset]
        assert not other, f"[adr enc] another encoder event {other}: two writers of env.encoder_offset"
        print(f"[adr] enc: the trunk's encoder event (per joint +-{ev.params.get('offset_range_per_joint') or ev.params['offset_range']}) "
              f"and its ladder(s) {lad} REMOVED: the ADR enc group draws env.encoder_offset", flush=True)


def gene_adr(cfg, groups, init: dict, table: dict, settings: dict, track_term: str, static_ratio: float, restore: bool,
             plant: str | None = None):
    """add events.adr + curriculum.adr (module doc) on a cfg whose ADR groups are otherwise OFF"""
    assert getattr(cfg.events, EVENT, None) is None and getattr(cfg.curriculum, EVENT, None) is None, "[adr] events / curriculum.adr exist"
    quantile = settings.get("rule", "rho") == "quantile"
    _check_track_term(cfg, track_term, quantile)
    _prepare_plant(cfg, groups, table)
    params = {"groups": list(groups), "table": table, "init": dict(init), "settings": dict(settings), "track_term": track_term,
              "static_ratio": float(static_ratio), "restore": bool(restore), "asset_cfg": SceneEntityCfg("robot")}
    if plant is not None:                                  # provenance only (no plant: the params, and env.yaml, exactly as before)
        params["plant"] = FP.provenance(plant)
        print(f"[adr] fitted plant {plant!r}: the w = 0 bands of {list(FP.GROUPS)} centred on it ({FP.provenance(plant)}):\n"
              + FP.describe(plant).replace("; ", "\n  "), flush=True)
    setattr(cfg.events, EVENT, EventTerm(func=ADR.adr_reset, mode="reset", params=params))
    setattr(cfg.curriculum, EVENT, CurrTerm(func=ADR.adr_gate, params={"event_term_name": EVENT}))
    if "com" in groups:                  # the reset-time mass events (add_hand_payload) run AFTER events.adr: they read PhysX fresh, so the
        moved = []                       # ADR's cached mass / inertia rows (mdp/adr.py _physx) never overwrite their wrists
        for name, t in list(vars(cfg.events).items()):
            if t is not None and t.mode == "reset" and getattr(t.func, "__name__", "") == "randomize_rigid_body_mass":
                delattr(cfg.events, name)
                setattr(cfg.events, name, t)
                moved.append(name)
        names = [n for n, t in vars(cfg.events).items() if t is not None]
        assert all(names.index(n) > names.index(EVENT) for n in moved), "[adr com] the reset mass events after events.adr"
        print(f"[adr] com: reset-time mass event(s) {moved} moved after events.adr (they read PhysX fresh; no other change)", flush=True)
    if quantile:
        _add_count_event(cfg, track_term)
    print(f"[adr] ADR ON over {list(groups)} from w {init}; settings {settings}; the gate reads rewards.{track_term}; restore from a "
          f"checkpoint {restore}. Ranges at the initial widths:\n" + RA.describe(table, init), flush=True)


def study_s8_adr(cfg, adr: bool = True, adr_groups=RA.GROUPS, adr_init: dict | None = None, adr_ranges: dict | None = None,
                 adr_track_term: str = "track_lin_vel_xy", adr_restore: bool = True, adr_p_boundary: float = RA.SETTINGS["p_boundary"],
                 adr_rho: float = RA.SETTINGS["rho"], adr_n_buffer: int = RA.SETTINGS["n_buffer"], adr_t_hi: float = RA.SETTINGS["t_hi"],
                 adr_t_lo: float = RA.SETTINGS["t_lo"], adr_delta: float = RA.SETTINGS["delta"], adr_w_min: float = RA.SETTINGS["w_min"],
                 adr_w_max: float = RA.SETTINGS["w_max"], adr_nominal_window: int = RA.SETTINGS["nominal_window"],
                 adr_plant: str | None = None, adr_rule: str = RA.RULE_SETTINGS["rule"], adr_q_pct: float = RA.RULE_SETTINGS["q_pct"],
                 adr_ref_n: int = RA.RULE_SETTINGS["ref_n"], **stick_kwargs):
    """study_s8_stick(cfg, **stick_kwargs) (the s8 gene + the stick gene, unchanged) + ADR over adr_groups (module doc); the stick_load*
    keywords (stick_env_cfg.LOAD_KEYS) add the load term after the ADR (2026-12-10)"""
    from .stick_env_cfg import LOAD_KEYS, stick_load_option, study_s8_stick

    given = dict(adr_groups=adr_groups, adr_init=adr_init, adr_ranges=adr_ranges, adr_track_term=adr_track_term, adr_restore=adr_restore,
                 adr_p_boundary=adr_p_boundary, adr_rho=adr_rho, adr_n_buffer=adr_n_buffer, adr_t_hi=adr_t_hi, adr_t_lo=adr_t_lo,
                 adr_delta=adr_delta, adr_w_min=adr_w_min, adr_w_max=adr_w_max, adr_nominal_window=adr_nominal_window,
                 adr_plant=adr_plant, adr_rule=adr_rule, adr_q_pct=adr_q_pct, adr_ref_n=adr_ref_n)
    if not adr:
        moved = {k: v for k, v in given.items() if v != ADR_DEFAULTS[k] and not (k == "adr_groups" and tuple(v) == RA.GROUPS)}
        assert not moved, f"[adr] adr=False with ADR settings {moved}: contradictory (drop them or set adr=True)"
        study_s8_stick(cfg, **stick_kwargs)
        return
    settings = {k: given[f"adr_{k}"] for k in RA.SETTINGS}
    s8_scales = {k: v for k, v in stick_kwargs.items() if k.startswith("dr_")}
    groups, init = RA.check_settings(adr_groups, adr_init, s8_scales, stick_kwargs.get("stick_scale"), "stick_band" in stick_kwargs, **settings)
    settings.update(RA.rule_settings(adr_rule, adr_q_pct, adr_ref_n))       # {} for the default rule: the settings exactly as before
    kw = dict(stick_kwargs)
    load_kw = {k: kw.pop(k) for k in LOAD_KEYS if k in kw}  # (2026-12-10) the load term goes on AFTER events.adr: its base may be the ADR's
    if "stick" in groups:
        kw["stick_scale"] = 0.0                            # the ADR owns the friction: the stick gene's fixed band stays off
    if adr_plant is not None:                              # the fitted plant's centres / half-widths (refusals: fitted_plants.merge)
        adr_ranges = FP.merge(adr_plant, adr_ranges, groups)
    study_s8_stick(cfg, **kw)
    spec = RA.merged(adr_ranges)
    if "stick" in groups:                                  # the friction centre: adr_ranges["stick"]["centre"] or stick_centre, not both
        c_kw, c_ar = kw.get("stick_centre"), (adr_ranges or {}).get("stick", {}).get("centre")
        assert c_kw is None or c_ar is None or c_kw == c_ar, f"[adr] stick centre given twice: stick_centre {c_kw!r}, adr_ranges {c_ar!r}"
        spec["stick"]["centre"] = c_ar or c_kw or spec["stick"]["centre"]
    table = {g: RA.group_table(g, spec[g], float(cfg.sim.dt)) for g in groups}
    RA.check_table(table)
    gene_adr(cfg, groups, init, table, settings, adr_track_term, float(kw.get("stick_static_ratio", 1.0)), adr_restore, adr_plant)
    if load_kw:                                            # stick_load=True ...: load-dependent friction on the stick / ADR base
        stick_load_option(cfg, **load_kw)
