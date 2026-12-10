"""stick gene (2026-12-07): joint friction that STICKS at rest -- PhysX's native joint friction (static / dynamic effort, Nm) per env per
joint, drawn around the gantry measurement. A NEW cfg variant: nothing calls it unless a job does, so every existing task (the s8 task
and its parent included) resolves to exactly the cfg it had (proof: scripts/stick/dump_env_cfg.py, empty env.yaml diff before / after).
The law: mdp/stick.py; the numbers: stick_ranges.py; the acceptance check: scripts/stick/gantry_replay.py + compare_gantry.py.

    gene_stick_friction(cfg)                                    the band x0.7-1.3 around each joint's own measured value, startup draw
    gene_stick_friction(cfg, scale=0.5, band=(0.8, 1.2), centre="pair_mean", event_mode="reset")
    gene_stick_friction(cfg, mode="fixed", values={"left_ankle_pitch_joint": 1.19})        exact values (the rest 0)
    study_s8_stick(cfg, stick_scale=1.0, **study_s8 keywords)   the s8 gene, then this one (s8's own friction lever dr_fric must stay 0)

Job line (the queue's edit_raw):
    __import__("unitree_rl_lab.tasks.locomotion.robots.h1_2.stick_env_cfg", fromlist=["x"]).gene_stick_friction(self)

event_mode "startup" (default): one draw per env for the whole run, written once (PhysX joint properties are CPU writes; Isaac Lab's
advice, and s8's convention for its PhysX-side groups). "reset": redrawn for the resetting envs at every reset (each call moves the
whole (num_envs, num_joints, 3) friction tensor through the CPU).

LOAD-DEPENDENT friction (2026-12-10, default OFF): Fs = Fs0 + mu |tau_m| on the four hip pitch / roll joints, every physics step, on top
of the base friction a row already has (this gene's event or the ADR's stick group). The law: mdp/stick_load.py; the numbers:
stick_load_ranges.py; the bench: scripts/stick/gantry_replay.py --laws physx_mu.

    gene_stick_load(cfg)                                        mu ~ U(x0.5, x1.5) of each side's "moving" slope, written every physics step
    gene_stick_load(cfg, band=(0.8, 1.2), read="all", period="control")
    study_s8_stick(cfg, ..., stick_load=True)                   the same through the option keywords (study_s8_adr / study_s8_sr pass them:
                                                                stick_load, stick_load_band, stick_load_read, stick_load_period)
Without stick_load (or stick_load=False) nothing of it is imported or added: the cfg, and env.yaml, exactly as before.
"""
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg

from unitree_rl_lab.tasks.locomotion.mdp import stick as ST

from . import stick_ranges as RS

EVENT = "stick_friction"
LOAD_EVENT = "stick_load"
LOAD_KEYS = ("stick_load", "stick_load_band", "stick_load_read", "stick_load_period")             # the option keywords (module doc)
LEG_TORSO_GROUPS = ("hip_yaw", "hip_pitch_roll", "knee", "ankle_pitch", "ankle_roll", "torso")   # UNITREE_H1_2's 13 leg + torso joints


def _check_plant(cfg):
    """the plant underneath: explicit actuators on every leg / torso joint, no friction configured anywhere, no s8 Coulomb on"""
    robot = cfg.scene.robot
    assert set(LEG_TORSO_GROUPS) <= set(robot.actuators), f"[stick] actuator groups {LEG_TORSO_GROUPS} in {sorted(robot.actuators)}"
    for name, a in robot.actuators.items():
        if name in LEG_TORSO_GROUPS:
            assert not getattr(a.class_type, "is_implicit_model", False), f"[stick] {name}: an explicit actuator underneath"
        for k in ("friction", "dynamic_friction", "viscous_friction"):
            v = getattr(a, k, None)
            assert v in (None, 0.0) or (isinstance(v, dict) and not any(v.values())), \
                f"[stick] actuator {name}.{k} = {v} underneath (the lineage trained with joint friction 0)"
        assert not getattr(a, "coulomb", False), f"[stick] actuator {name} has s8's Coulomb law on (dr_fric > 0): one friction law only"
    assert getattr(cfg.events, EVENT, None) is None, f"[stick] events.{EVENT} already exists"


def gene_stick_friction(cfg, mode: str = "band", scale: float = 1.0, band: tuple = RS.BAND, centre: str = "side",
                        values: dict | None = None, static_ratio: float = 1.0, event_mode: str = "startup"):
    """add events.stick_friction (mdp/stick.py) with the ranges of stick_ranges.ranges(...) (module doc)"""
    assert event_mode in ("startup", "reset"), f"[stick] event_mode startup / reset, got {event_mode!r}"
    _check_plant(cfg)
    table = RS.ranges(mode, scale, band, centre, values)
    setattr(cfg.events, EVENT, EventTerm(func=ST.stick_friction, mode=event_mode,
                                         params={"fs_range_per_joint": {j: [lo, hi] for j, (lo, hi) in table.items()},
                                                 "static_ratio": float(static_ratio), "asset_cfg": SceneEntityCfg("robot")}))
    what = f"fixed {values}" if mode == "fixed" else f"band x{band[0]:g}-{band[1]:g} about the {centre} value, scale {float(scale):g}"
    print(f"[stick] joint friction (PhysX static {float(static_ratio):g} x Fs / dynamic Fs, Nm) per env per joint at {event_mode}, {what}: "
          + RS.describe(table), flush=True)


def _friction_base(cfg) -> tuple:
    """-> (what writes the base friction Fs0, its static_ratio): this gene's event or the ADR's stick group, exactly one of them"""
    ev = getattr(cfg.events, EVENT, None)
    adr = getattr(cfg.events, "adr", None)
    adr_stick = adr is not None and "stick" in tuple(adr.params.get("groups", ()))
    assert (ev is not None) != adr_stick, (f"[stick load] the load term adds to a base friction: events.{EVENT} or the ADR's stick group, "
                                           f"exactly one (found stick event {ev is not None}, ADR stick group {adr_stick})")
    if ev is not None:
        return f"events.{EVENT}", float(ev.params["static_ratio"])
    return "events.adr (stick group)", float(adr.params["static_ratio"])


def gene_stick_load(cfg, band: tuple = (0.5, 1.5), read: str = "moving", period: str = "physics"):
    """add events.stick_load (mdp/stick_load.py): mu ~ U(band x each side's measured slope) per env per joint at every reset, the hook
    writes Fs = Fs0 + mu |tau_m| into PhysX every physics step ("control": once per control step). Needs the base friction (module doc)."""
    from unitree_rl_lab.tasks.locomotion.mdp import stick_load as SL

    from . import stick_load_ranges as RL
    assert period in RL.PERIODS, f"[stick load] period {period!r} not in {RL.PERIODS}"
    assert getattr(cfg.events, LOAD_EVENT, None) is None, f"[stick load] events.{LOAD_EVENT} already exists"
    base, ratio = _friction_base(cfg)
    table = RL.band_ranges(band, read)
    setattr(cfg.events, LOAD_EVENT, EventTerm(func=SL.stick_load, mode="reset",
                                              params={"mu_range_per_joint": {j: [lo, hi] for j, (lo, hi) in table.items()},
                                                      "static_ratio": ratio, "period": period, "asset_cfg": SceneEntityCfg("robot")}))
    print(f"[stick load] Fs = Fs0 + mu |tau_m| (Fs0 = {base}, static {ratio:g} x Fs; tau_m = the previous physics step's applied torque), "
          f"written {'every physics step' if period == 'physics' else 'once per control step'}; mu per env per joint at reset, band "
          f"x{float(band[0]):g}-{float(band[1]):g} about each side's '{read}' slope (gantry {RL.MEASURED_ON}): " + RL.describe(table)
          + "; every other joint: constant friction as before", flush=True)


def stick_load_option(cfg, stick_load: bool = False, stick_load_band: tuple = (0.5, 1.5), stick_load_read: str = "moving",
                      stick_load_period: str = "physics"):
    """the option keywords of study_s8_stick / study_s8_adr: off = nothing (a stick_load_* setting with it off is refused), on =
    gene_stick_load(cfg, band, read, period). Call it AFTER the base friction's gene."""
    if not stick_load:
        moved = {k: v for k, v, d in (("stick_load_band", tuple(stick_load_band), (0.5, 1.5)), ("stick_load_read", stick_load_read, "moving"),
                                      ("stick_load_period", stick_load_period, "physics")) if v != d}
        assert not moved, f"[stick load] stick_load=False with {moved}: contradictory (drop them or set stick_load=True)"
        return
    gene_stick_load(cfg, stick_load_band, stick_load_read, stick_load_period)


def study_s8_stick(cfg, stick_scale: float = 1.0, stick_band: tuple = RS.BAND, stick_centre: str = "side",
                   stick_static_ratio: float = 1.0, stick_event_mode: str = "startup", **s8_kwargs):
    """study_s8(cfg, **s8_kwargs) (the s8 gene, unchanged) + gene_stick_friction at the given band. stick_scale 0 = s8 alone.
    The LOAD_KEYS keywords (stick_load=True ...) add the load term after the stick gene (stick_load_option)."""
    from .s8_env_cfg import study_s8
    load_kw = {k: s8_kwargs.pop(k) for k in LOAD_KEYS if k in s8_kwargs}
    assert float(s8_kwargs.get("dr_fric", 0.0)) == 0.0, "[stick] s8's dr_fric is a second friction law: keep it 0 with the stick gene"
    study_s8(cfg, **s8_kwargs)
    if float(stick_scale) > 0.0:
        gene_stick_friction(cfg, "band", stick_scale, stick_band, stick_centre, None, stick_static_ratio, stick_event_mode)
    if load_kw:
        stick_load_option(cfg, **load_kw)
