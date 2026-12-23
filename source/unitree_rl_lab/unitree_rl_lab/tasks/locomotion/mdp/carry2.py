"""carry2 (wave carry2, 2026-12-23, smoked locally, not enqueued): the Isaac Lab side of the walk that HOLDS THE ARM POSE IT WAS HANDED. The
maths, the families, the statics and the ADR gate: mdp/carry2_core.py (pure torch, scripts/test_carry2_terms.py); the gene:
robots/h1_2/carry2_env_cfg.py; the design: aspired-isaac-lab scripts/queue/carry2/CARRY2_DESIGN.md. Default OFF: nothing imports this
module unless a carry2 job does. Reused from carry1 (mdp/carry.py, unchanged): the per-hand payload point mass and its PhysX writer
(payload_link_props, the cache), the offsets event carry_payload, the payload-blind arm feed-forward, the critic's mass / offset inputs and
the bank start with the arms at the default.

THE HOLD POSE IS THE DEFAULT (per env). events.carry2_hold_pose (the FIRST reset event) draws an entry of the hold bank (built once, at the
first reset, from the families FRONT / SIDE / NOMINAL / BANK) and writes its 14 arm angles into asset.data.default_joint_pos[env]. Every
consumer of the default then follows by construction: the policy's joint_pos_rel (dr.joint_pos_rel_encoder) and the critic's, the reward
joint_deviation_arms (L1 to the default) and standing_pose (all 27 joints), reset_robot_joints (default x 1), the bank start (arms at the
default + noise) -- and the action offset: Carry2ArmFFJointPositionAction copies the env's default row into its _offset at every reset
(the action manager resets AFTER the reset events). Env 0 always holds the walk's own default (bank entry 0): the exporter reads env 0
(utils/export_deploy_cfg.py), so deploy.yaml keeps the walk's nominal arm default (the deploy side overwrites the arm entries at the
switch: CARRY2_DESIGN.md, the deploy contract).

THE ABSOLUTE HOLD INPUTS. carry2_hold_x / carry2_hold_out / carry2_hold_z: the grip point of each hand in the torso frame as three (left,
right) pairs, appended LAST to the policy (5 frames: 450 -> 480) and the critic (+ carry1's mass / offset: 120 -> 130); the mirror swaps
each pair (registered below). feat_on 0 writes zeros (the row that tests offsets alone at the same width).

THE LOAD. The ADR group "carry2_load" draws a FRACTION f_h ~ U(0, rho(w)) per hand; the writer turns it into a mass m_h = f_h C_h mask_h,
C_h = the statics cap of THIS hold pose at the drawn offset (carry2_core.capacity: |a_j + b_j m| <= eta L_j at every arm joint, at most
m_abs), mask_h = 0 for an empty hand (p_one / p_none). The mass is written exactly like carry1's (link + point mass, the payload-blind
feed-forward reads carry_state). env.adr is carry2_core's AdrStateHold: the stick group keeps the walk's cap, the load group may reach 1,
and a high-edge episode of the load group passes only if it ALSO held (episode mean of the worst loaded hand's grip error <= hold tol).

THE HOLD INCOME. rewards.carry2_hold = mean over both hands of exp(-(e_h / sigma)^2), e_h = |grip(q) - grip(q_hold)| from the measured arm
joint angles (observable: the encoders and the hold input); no gate, no load weighting (the load is hidden from the policy).
THE SWAY COST (2026-12-23, after the carry1 box video). rewards.carry2_still = -w_still x sum_h |v_h|^2, v_h = (g_h(q_t) - g_h(q_{t-4})) / (4 dt)
the grip point's mean velocity in the torso frame over the last 4 policy steps (carry2_core.window_velocity; the first smoke's J(q) qd read
the Isaac wrist chatter, carry2_core.STILL_WINDOW): the box bobbed at the stride frequency with the arms swinging against the torso, which
the position kernel prices only at second order (an amplitude a costs ~ a^2 / (2 sigma^2) of the income).

Proof of life every PROOF_EVERY env steps ([carry2 proof]): the hold error by family and by load-fraction bin, the load ADR width and the
high-edge held share, the caps and masses per family, the torso roll against the left-right load difference, the forward drift of
standing envs against the front load, the grip speed rms (torso frame) by family walking / standing.
"""
from __future__ import annotations

import inspect
import math
from types import SimpleNamespace

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from . import adr as ADR
from . import carry as CA
from . import carry2_core as C2
from . import symmetry as SYM
from .adr_state import AdrState
from .lm7f import _bank_path

__all__ = ["AdrStateHold", "HOLD_TERMS", "carry2_state", "carry2_hold_pose", "carry2_count", "carry2_hold", "carry2_still", "carry2_hold_x", "carry2_hold_out",
           "carry2_hold_z", "Carry2ArmFFJointPositionAction", "Carry2ArmFFJointPositionActionCfg", "adr_gate_hold", "adr_reset_hold",
           "get_adr_hold"]

AdrStateHold = C2.make_adr_state_hold(AdrState)
HOLD_TERMS = ("carry2_hold_x", "carry2_hold_out", "carry2_hold_z")
EVENT_POSE = "carry2_hold_pose"
EVENT_COUNT = "carry2_count"
PROOF_EVERY = 480                    # env steps (20 iterations of 24): a 90-iteration smoke prints 4 proof blocks
LOADED_KG = 0.05                     # a hand counts as loaded above this

# the mirror map (mdp/symmetry.py, keyed by the term NAME): each hold input is a (left, right) pair -> swapped (carry2_core.hold_features)
SYM._TERM_KIND.setdefault("carry2_hold_x", ("pair", None))
SYM._TERM_KIND.setdefault("carry2_hold_out", ("pair", None))
SYM._TERM_KIND.setdefault("carry2_hold_z", ("pair", None))
for _t in HOLD_TERMS:
    assert SYM._TERM_KIND[_t] == ("pair", None), f"[carry2] symmetry._TERM_KIND[{_t!r}] is {SYM._TERM_KIND[_t]}, not a (left, right) pair"


def _ids(env, env_ids) -> torch.Tensor:
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)
    return torch.as_tensor(env_ids, device=env.device, dtype=torch.long)


# ── state ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def carry2_state(env) -> SimpleNamespace:
    """env.carry2: the hold bank, each env's hold entry and its derived tensors, the load draw, the proof accumulators"""
    s = getattr(env, "carry2", None)
    if s is None:
        N, dev = env.num_envs, env.device
        z2 = lambda *t: torch.zeros(N, *t, device=dev)  # noqa: E731
        s = SimpleNamespace(bank=None, arm_ids=None, idx=torch.zeros(N, dtype=torch.long, device=dev), q_hold=z2(2, 7), grip=z2(2, 3),
                            feat=(z2(2), z2(2), z2(2)), a=z2(2, 7), b0=z2(2, 7), b1=z2(2, 7), fam=torch.zeros(N, 2, dtype=torch.long, device=dev),
                            frac=z2(2), cap=z2(2), mask=torch.ones(N, 2, device=dev), log=C2.HoldLog(dev), steps=0, writes=0, poses=0,
                            ring=None)
        env.carry2 = s
    return s


def _pose_params(env) -> dict:
    return env.event_manager.get_term_cfg(EVENT_POSE).params


def _arm_ids(env, asset) -> torch.Tensor:
    names = list(asset.joint_names)
    return torch.tensor([names.index(f"{sd}_{j}_joint") for sd in C2.SIDES for j in C2.ARM_JOINTS], dtype=torch.long, device=env.device)


def _arm_q(env, s, asset) -> torch.Tensor:
    return asset.data.joint_pos[:, s.arm_ids].reshape(env.num_envs, 2, 7)


def _arm_qd(env, s, asset) -> torch.Tensor:
    return asset.data.joint_vel[:, s.arm_ids].reshape(env.num_envs, 2, 7)


def _check_order(env):
    """the hold pose must be written before anything reads the default at reset (reset_robot_joints, the bank start) and before the ADR
    writer reads its statics (events.adr)"""
    names = list(env.event_manager.active_terms.get("reset", []))
    i = names.index(EVENT_POSE)
    for later in ("reset_robot_joints", "reset_pose_bank", CA.EVENT, "adr"):
        assert later not in names or names.index(later) > i, f"[carry2] reset order {names}: {EVENT_POSE} must come before {later}"


def _ensure_bank(env, s, p: dict, asset):
    if s.bank is not None:
        return
    _check_order(env)
    s.arm_ids = _arm_ids(env, asset)
    mix = tuple(float(x) for x in p["mix"])
    arms = None
    if mix[C2.BANK] > 0.0:
        d = torch.load(_bank_path(p["balance_bank"]), map_location="cpu", weights_only=False)
        arms = C2.bank_arm_poses(torch.as_tensor(d["q"]).double(), d["joint_names"])
    B = C2.build_hold_bank(int(p["bank_n"]), mix=mix, p_sym=float(p["p_sym"]), bank_arms=arms, seed=int(p["seed"]), device=env.device,
                           chunk=int(p["chunk"]))
    s.bank = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in B.items()}
    st = B["stats"]
    acc = {k: f"{v['kept']}/{v['drawn']}" for k, v in st.items() if v["want"]}
    cap = s.bank["m_feas_hi"]
    print(f"[carry2] hold bank: {len(B['q'])} entries (entry 0 = the walk's default arms), seed {int(p['seed'])}, families {C2.FAMILIES} mix "
          f"{mix} -> realised left {[round(x, 3) for x in B['mix_left']]}, both {[round(x, 3) for x in B['mix_both']]}; symmetric share "
          f"{float(B['sym'].float().mean()):.3f}; accepted per class {acc}; load cap at r {C2.R_RANGE[1]} m p10 / p50 / p90 "
          f"{[round(float(x), 2) for x in torch.quantile(cap.reshape(-1).cpu(), torch.tensor([0.1, 0.5, 0.9]))]} kg; body margin p05 "
          f"{float(torch.quantile(B['body_gap'].reshape(-1).double().cpu(), 0.05)):.3f} m; arm-arm gap min {float(B['pair_gap'].min()):.3f} m", flush=True)


# ── the hold pose (reset event, FIRST) ────────────────────────────────────────────────────────────────────────────────────────────
def carry2_hold_pose(env, env_ids, bank_n: int = 65536, mix: tuple = C2.MIX, p_sym: float = C2.P_SYM, balance_bank: str = "", seed: int = 0,
                     chunk: int = 2048, nominal_env0: bool = True, feat_on: bool = True, p_one: float = C2.P_ONE, p_none: float = C2.P_NONE,
                     eta: float = C2.ETA, m_abs: float = C2.M_ABS, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """reset event: each resetting env draws a hold-bank entry; its arm angles become the env's default arm joint positions (module
    doc). p_one / p_none / eta / m_abs are read by the load writer (one place for the carry2 settings)."""
    s = carry2_state(env)
    asset = env.scene[asset_cfg.name]
    p = _pose_params(env)
    _ensure_bank(env, s, p, asset)
    ids = _ids(env, env_ids)
    B = s.bank
    idx = torch.randint(B["q"].shape[0], (len(ids),), device=env.device)
    if nominal_env0:
        idx = torch.where(ids == 0, torch.zeros_like(idx), idx)
    s.idx[ids] = idx
    q = B["q"][idx]
    asset.data.default_joint_pos[ids[:, None], s.arm_ids[None, :]] = q.reshape(-1, 14)
    s.q_hold[ids] = q
    s.grip[ids] = B["grip"][idx]
    s.fam[ids] = B["fam"][idx]
    for k in ("a", "b0", "b1"):
        getattr(s, k)[ids] = B[k][idx]
    f = C2.hold_features(B["grip"][idx])
    for dst, src in zip(s.feat, f):
        dst[ids] = src if feat_on else torch.zeros_like(src)
    s.poses += 1
    if s.poses == 1:
        d = (asset.data.default_joint_pos[ids][:, s.arm_ids] - q.reshape(-1, 14)).abs().max()
        print(f"[carry2] hold poses written into default_joint_pos for {len(ids)} envs (max |default - drawn| {float(d):.1e} rad); env 0 = "
              f"{'the walk default' if nominal_env0 else 'a random entry'}; hold inputs {'ON' if feat_on else 'OFF (zeros)'}", flush=True)


# ── the action term: the offset follows the per-env default ───────────────────────────────────────────────────────────────────────
class Carry2ArmFFJointPositionAction(CA.CarryArmFFJointPositionAction):
    """carry1's payload-blind arm-ff action whose offset is the env's CURRENT default row (copied at every reset, after the reset
    events wrote the hold pose). Without carry2_hold_pose (defaults never changed) it is carry1's term bit for bit."""

    cfg: "Carry2ArmFFJointPositionActionCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        assert cfg.use_default_offset and isinstance(self._offset, torch.Tensor), "[carry2] the action offset must be the default (use_default_offset)"
        jid = self._joint_ids
        self._c2_cols = torch.arange(self._asset.num_joints, device=self.device) if isinstance(jid, slice) else \
            torch.as_tensor(jid, dtype=torch.long, device=self.device)
        assert self._offset.shape[1] == len(self._c2_cols), (self._offset.shape, len(self._c2_cols))
        self._c2_resets = 0

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None or isinstance(env_ids, slice) else \
            torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        self._offset[ids] = self._asset.data.default_joint_pos[ids][:, self._c2_cols]
        self._c2_resets += 1
        if self._c2_resets == 1:
            names = list(self._asset.joint_names)
            cols = self._c2_cols.tolist()
            arm = [cols.index(names.index(f"{sd}_{j}_joint")) for sd in C2.SIDES for j in C2.ARM_JOINTS]
            print(f"[carry2] action offset = the per-env default at every reset ({len(ids)} envs now; env 0 offset arm entries, left then "
                  f"right, {C2.ARM_JOINTS} order: {[round(float(x), 3) for x in self._offset[0, arm]]})", flush=True)


@configclass
class Carry2ArmFFJointPositionActionCfg(CA.CarryArmFFJointPositionActionCfg):
    class_type: type = Carry2ArmFFJointPositionAction


# ── the ADR: AdrStateHold on the env, the load group's writer ─────────────────────────────────────────────────────────────────────
def get_adr_hold(env, event_term_name: str = "adr") -> AdrStateHold:
    """env.adr created as AdrStateHold from the event's params (settings carry w_cap and hold); mdp/adr.py's get_adr then finds it"""
    a = getattr(env, "adr", None)
    if a is None:
        p = env.event_manager.get_term_cfg(event_term_name).params
        st = dict(p["settings"])
        w_cap, hold = st.pop("w_cap", None), st.pop("hold", None)
        a = AdrStateHold(p["groups"], p["table"], env.num_envs, env.device, init=p["init"], w_cap=w_cap, hold=hold, **st)
        a.event_term_name = event_term_name
        a.track_term = p["track_term"]
        a.static_ratio = float(p["static_ratio"])
        a.restore = bool(p["restore"])
        a.asset_name = p["asset_cfg"].name
        a.cache = {}
        a.calls = 0
        env.adr = a
        print(f"[carry2 adr] state created on the env (AdrStateHold, rule {a.rule}): groups {a.groups}, widths {a.w}, caps {a.w_cap}; hold "
              f"gate {'ON' if a.hold_on else 'OFF'} on the {a.hold_group} high edge (episode mean of the worst loaded hand's grip error <= "
              f"{a.hold_tol * 100:g} cm)", flush=True)
    assert isinstance(a, AdrStateHold), f"[carry2 adr] env.adr is a {type(a).__name__}: the hold gate is not running"
    return a


def adr_gate_hold(env, env_ids, event_term_name: str = "adr") -> dict:
    """curriculum term, in place of mdp/adr.py adr_gate. Isaac Lab's _reset_idx runs the curriculum BEFORE the reset events (the first
    reset included), so this term -- not events.adr -- creates env.adr; adr_gate's own get_adr would build a plain AdrState from settings
    that carry w_cap / hold (a TypeError). AdrStateHold first, then adr_gate unchanged."""
    get_adr_hold(env, event_term_name)
    return ADR.adr_gate(env, env_ids, event_term_name)


def adr_reset_hold(env, env_ids, groups: list, table: dict, init: dict, settings: dict, track_term: str = "track_lin_vel_xy",
                   static_ratio: float = 1.0, restore: bool = True, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), plant: dict | None = None):
    """reset event (the LAST): env.adr created as AdrStateHold, then mdp/adr.py's own adr_reset (tag + draw + write, unchanged). The same
    parameters as adr_reset (restore_from_infos calls adr_reset with them)."""
    get_adr_hold(env, "adr")
    return ADR.adr_reset(env, env_ids, groups, table, init, settings, track_term=track_term, static_ratio=static_ratio, restore=restore,
                         asset_cfg=asset_cfg, plant=plant)


def write_load(env, a, ids: torch.Tensor, vals: torch.Tensor):
    """the ADR writer of group carry2_load: vals (n, 2) = the drawn fractions -> masses (module doc) -> PhysX (carry1's link law)"""
    s, cs, p = carry2_state(env), CA.carry_state(env), _pose_params(env)
    gi = a.groups.index(C2.LOAD_GROUP)
    edge = (a.env_group[ids] == gi) & (a.env_side[ids] == 1)
    mask = C2.draw_load_mask(len(ids), float(p["p_one"]), float(p["p_none"]), edge, device=env.device)
    r = cs.offset[ids]
    cap = C2.capacity(s.a[ids], s.b0[ids], s.b1[ids], r, float(p["eta"]), float(p["m_abs"]))
    f = vals.float().clamp(0.0, 1.0)
    m = f * cap * mask
    s.frac[ids], s.cap[ids], s.mask[ids] = f, cap, mask
    asset = env.scene[a.asset_name]
    C = CA._cache(env, asset)
    cs.mass[ids] = m
    ic = ids.cpu()
    md, rd = m.detach().double().cpu(), r.double().cpu()
    M, c, I = CA.payload_link_props(C["m0"][ic].double(), C["c0"][ic].double(), C["I0"][ic].double(), md, rd, float(CA._settings(env)["sphere_r"]))
    for k, bi in enumerate(C["b"]):
        C["masses"][ic, bi] = M[:, k].to(C["masses"].dtype)
        C["coms"][ic, bi, :3] = c[:, k].to(C["coms"].dtype)
        C["inert"][ic, bi] = I[:, k].reshape(-1, 9).to(C["inert"].dtype)
    v = asset.root_physx_view
    v.set_masses(C["masses"], ic)
    v.set_coms(C["coms"], ic)
    v.set_inertias(C["inert"], ic)
    s.writes += 1
    if s.writes == 1 or s.writes % 500 == 0:
        ml = v.get_masses()[ic][:, C["b"]].double()
        dm = float((ml - C["m0"][ic].double() - md).abs().max())
        lo, hi = a.bounds(C2.LOAD_GROUP)
        fam = s.fam[ids]
        per = {C2.FAMILIES[k]: (round(float(cap[fam == k].mean()), 2) if bool((fam == k).any()) else None) for k in range(len(C2.FAMILIES))}
        print(f"[carry2] load write {s.writes}: {len(ids)} envs, w {a.w[C2.LOAD_GROUP]:g} -> f ~ U({float(lo[0]):g}, {float(hi[0]):g}); high edge "
              f"x{int(edge.sum())}; empty hands: one {float((mask.sum(1) == 1).float().mean()):.3f}, both {float((mask.sum(1) == 0).float().mean()):.3f}; "
              f"cap mean per family {per} kg; mass mean {float(m.mean()):.2f} max {float(m.max()):.2f} kg; max |tau| / L at the drawn load "
              f"{float(((s.a[ids] + (s.b0[ids] + r[..., None] * s.b1[ids]) * m[..., None]).abs() / C2.effort_limits(dtype=m.dtype, device=m.device)).max()):.3f} "
              f"(eta {float(p['eta'])}); PhysX read-back max |m_live - m0 - m| {dm:.1e} kg", flush=True)


def live_load(env, a, ids: torch.Tensor) -> torch.Tensor:
    """(n, 2): the drawn fractions (the masses are checked against PhysX in write_load's proof)"""
    return carry2_state(env).frac[ids]


def install_adr_group():
    """wrap adr.write_group / adr.live_values (on top of carry1's wrapper): group carry2_load -> here, every other group -> as before"""
    if getattr(ADR, "_carry2_group_installed", False):
        return
    for fn, want in ((ADR.write_group, ["env", "a", "g", "ids", "vals"]), (ADR.live_values, ["env", "a", "g", "ids"])):
        got = list(inspect.signature(fn).parameters)
        assert got == want, f"[carry2] mdp/adr.py {fn.__name__}{tuple(got)} is not the {tuple(want)} this registration wraps"
    w0, l0 = ADR.write_group, ADR.live_values

    def write_group(env, a, g, ids, vals):
        if g == C2.LOAD_GROUP:
            return write_load(env, a, ids, vals)
        return w0(env, a, g, ids, vals)

    def live_values(env, a, g, ids):
        if g == C2.LOAD_GROUP:
            return live_load(env, a, ids)
        return l0(env, a, g, ids)

    write_group.__wrapped__, live_values.__wrapped__ = w0, l0
    ADR.write_group, ADR.live_values = write_group, live_values
    ADR._carry2_group_installed = True


install_adr_group()


# ── observations ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def carry2_hold_x(env) -> torch.Tensor:
    """(num_envs, 2): the hold grip point's x of (left, right), (x - 0.20) x 4 (carry2_core.FEAT_CENTRE / FEAT_SCALE)"""
    return carry2_state(env).feat[0]


def carry2_hold_out(env) -> torch.Tensor:
    """(num_envs, 2): the outward coordinate (y left, -y right) of the hold grip point, centred and scaled"""
    return carry2_state(env).feat[1]


def carry2_hold_z(env) -> torch.Tensor:
    """(num_envs, 2): the hold grip point's z, centred and scaled"""
    return carry2_state(env).feat[2]


# ── reward ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def carry2_hold(env, sigma: float = C2.SIGMA_HOLD, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """(num_envs,): mean over both hands of exp(-(e_h / sigma)^2), e_h = |grip(q) - grip(q_hold)| (torso frame, measured joint angles)"""
    s = carry2_state(env)
    if s.arm_ids is None:
        return torch.zeros(env.num_envs, device=env.device)
    e = C2.hold_error(_arm_q(env, s, env.scene[asset_cfg.name]), s.grip)
    return C2.hold_kernel(e, sigma).mean(-1)


def carry2_still(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """(num_envs,): sum over both hands of |v_h|^2 (m^2 / s^2), v_h = (g_h(q_t) - g_h(q_{t-4})) / (4 dt) the grip point's mean velocity
    in the TORSO frame over the last 4 policy steps (80 ms), from the measured arm joint ANGLES (carry2_core.window_velocity; the grips of the
    past steps are in env.carry2.ring, pushed by carry2_count after every step's resets). Not J(q) qd: the Isaac wrist group chatters in qd
    (carry2_core.STILL_WINDOW). A cost: the gene gives it the weight -w_still. Observable: the policy sees every arm joint's angle in each of
    its 5 frames, t-4 .. t. No gate, every hand. Before the first carry2_count call: 0"""
    s = carry2_state(env)
    if s.arm_ids is None or s.ring is None:
        return torch.zeros(env.num_envs, device=env.device)
    g = C2.grip_points(_arm_q(env, s, env.scene[asset_cfg.name]))
    return C2.still_cost(C2.window_velocity(g, s.ring.oldest(), env.step_dt))


# ── the per-step count (interval event) + the proof ────────────────────────────────────────────────────────────────────────────────
def carry2_count(env, env_ids, command_name: str = "base_velocity", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """every env step: the worst LOADED hand's grip error into the ADR hold gate (0 if no hand is loaded); the proof accumulators"""
    s = carry2_state(env)
    if s.arm_ids is None:
        return
    asset = env.scene[asset_cfg.name]
    q = _arm_q(env, s, asset)
    e = C2.hold_error(q, s.grip)
    loaded = CA.carry_state(env).mass > LOADED_KG
    get_adr_hold(env).count_hold((e * loaded).amax(-1))
    s.log.add(e, s.fam, s.frac * s.mask)
    walking = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) >= 0.03
    # the sway window (carry2_still): this step's grip after the resets; an env reset this step restarts its window
    g = C2.grip_points(q)
    if s.ring is None:
        s.ring = C2.GripRing(g)
    fresh = env.episode_length_buf == 0
    s.log.add_still(C2.window_velocity(g, s.ring.oldest(), env.step_dt), s.fam, walking, valid=~fresh)
    s.ring.push(g, fresh)
    s.steps += 1
    if s.steps % PROOF_EVERY == 0:
        _proof(env, s, asset, command_name)
        s.log.reset()


def _proof(env, s, asset, command_name):
    a = get_adr_hold(env)
    sm = s.log.summary()
    fam = ", ".join(f"{k} n {v[0]} e {v[1] * 1e3:.1f} mm <=1 cm {v[2]:.2f} <=3 cm {v[3]:.2f}" for k, v in sm["family"].items() if v[0])
    frc = ", ".join(f"{k} e {v[1] * 1e3:.1f} mm <=3 cm {v[3]:.2f}" for k, v in sm["fraction"].items() if v[0])
    stl = ", ".join(f"{k} walking {v[1] * 1e3:.0f} standing {v[3] * 1e3:.0f}" for k, v in sm["still"].items() if v[0] or v[2])
    m = CA.carry_state(env).mass
    asym = (m[:, 0] - m[:, 1])
    gy = asset.data.projected_gravity_b[:, 1]
    roll = torch.rad2deg(torch.asin(gy.clamp(-1, 1))).abs()
    bins = ((0.0, 1.0), (1.0, 3.0), (3.0, 99.0))
    rl = []
    for lo, hi in bins:
        k = (asym.abs() >= lo) & (asym.abs() < hi)
        rl.append(f"|dm| {lo:g}-{hi:g} kg {float(roll[k].mean()) if bool(k.any()) else float('nan'):.2f} deg x{int(k.sum())}")
    va = asym - asym.mean()
    slope = float((va * (gy - gy.mean())).sum() / (va * va).sum().clamp(min=1e-9))
    cmd = env.command_manager.get_command(command_name)
    still = torch.linalg.norm(cmd, dim=1) < 0.03
    front_kg = (m * (s.fam == C2.FRONT).float()).sum(1)
    vx = asset.data.root_lin_vel_b[:, 0]
    cr = []
    for lo, hi in ((0.0, 0.5), (0.5, 3.0), (3.0, 99.0)):
        k = still & (front_kg >= lo) & (front_kg < hi)
        cr.append(f"front {lo:g}-{hi:g} kg {float(vx[k].mean()) * 100 if bool(k.any()) else float('nan'):+.1f} cm/s x{int(k.sum())}")
    he = a.hold_edge
    print(f"[carry2 proof] step {env.common_step_counter}: HOLD error by family: {fam}; by load fraction: {frc}; LOAD w {a.w[C2.LOAD_GROUP]:g} "
          f"(cap {a.w_cap[C2.LOAD_GROUP]:g}), stick w {a.w.get('stick', float('nan')):g}; high edges held {he['held']}/{he['n']}, failed by the hold "
          f"{he['failed_by_hold']}; mass mean {float(m.mean()):.2f} kg, max {float(m.max()):.2f}; LEAN |roll| by |m_L - m_R|: {'; '.join(rl)}; "
          f"slope d g_y / d(m_L - m_R) {slope:+.4f} /kg; CREEP standing envs base vx by front load: {'; '.join(cr)}; STILL grip speed rms (torso frame, 80 ms window) by family, mm/s: {stl}", flush=True)
