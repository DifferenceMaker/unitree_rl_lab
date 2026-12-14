"""carry (2026-12-14): the CARRY walk line's terms -- the H1-2 walks holding a box in front of it with both arms (wave carry1). The gene:
robots/h1_2/carry_env_cfg.py (default OFF: nothing imports this module unless a carry job does). Unit tests: scripts/test_carry_terms.py.

THE PAYLOAD. Per hand, independent, drawn at every reset: a point mass m_h on the hand's wrist_yaw_link (= the wrist yaw link with the
Inspire hand base merged into it by the URDF import), its centre of mass r_h past the wrist yaw joint along the link's +x axis (= along the
forearm and the hand at wrist pitch / yaw 0), r_h ~ U(r_lo, r_hi) (default 0.05 .. 0.15 m). The written link is the exact sum of the link
and the point mass (+ a solid sphere's own inertia, radius sphere_r), in the link frame:

    M = m0 + m,   c = (m0 c0 + m p) / M,   p = (r, 0, 0)
    I_c = I0 + m0 PA(c0 - c) + m PA(p - c) + (2/5) m sphere_r^2 E,     PA(d) = (d . d) E - d d^T   (parallel axis, about the new CoM c)

m0, c0, I0 = the link's own values read from PhysX once, at the first write (after the startup events); m = 0 writes them back bit for bit.

THE ADR AXIS (group "payload", registered into mdp/adr.py from HERE, adr.py unchanged): the UPPER bound of the mass. The table row per hand
[lo0, hi0, lo1, hi1] = [0, 2, 0, 4] kg -> m_h ~ U(0, M(w)), M(w) = 2 + 2 w; the 90 % gate, the buffer, the pass rule (the walk's quantile
rule) and the boundary sampling are adr_state's, unchanged. ONE moving bound: the floor 0 kg does not move with w, so the group's LOW-side
boundary episodes (both hands at 0 kg) are left UNSCORED (env_valid False, exactly like the episodes of the initial reset): only the top
corner (M, M) votes. Without that, every unloaded lo-side pass would vote "widen" for a bound it never tested. Curriculum/adr/payload_lo_*
therefore stays at fill 0 / gate -1.
  Registration: install_adr_group() wraps adr.write_group / adr.live_values (module globals, looked up at call time by adr_reset / _proof):
  group "payload" -> write_payload / live_payload here, every other group -> the original function unchanged. Installed at import.

THE ARM FEED-FORWARD IS PAYLOAD-BLIND (CarryArmFFJointPositionAction). The walk's action adds PhysX's gravity compensation of the 14 arm
joints every physics step (lm7j); PhysX's includes any mass written into the links, so it would hold the box for the policy. The robot's
feed-forward (ActionModule gravity_ff.py: pinocchio g(q) of the URDF) and the MuJoCo rig's (scene_payload.py: "the arm controller's gravity
feed-forward does not know it") do not know the box. So the payload's own gravity torque is subtracted, per arm joint j of the hand's side:

    tau_ff,j = g_PhysX,j(q) - m g (z_j x (p - o_j))_z       z_j, o_j = joint j's world axis and origin, p = the payload point (world)

-> exactly the feed-forward of the robot without the payload (unit test: PhysX with the payload minus this = PhysX without it).

PRIVILEGED CRITIC INPUTS: carry_payload_mass (m_L, m_R) and carry_payload_offset (r_L, r_R), appended LAST to the critic group (the actor's
observations do not change). Both are (left, right) pairs: the mirror augmentation swaps them (registered into mdp/symmetry.py's _TERM_KIND
from HERE, symmetry.py unchanged).

THE HANDOVER BANK START (reset_from_pose_bank_hold_arms_default): lm7h's bank reset + hold, then the picked envs' 14 arm joints are put at
the DEFAULT pose (+ the bank's own position / velocity noise): on the robot MovementModule parks the arms at the walk's action offset
(= the default) BEFORE the balance -> walk switch, so a bank start never has the box elsewhere.
"""
from __future__ import annotations

import inspect
import math
from types import SimpleNamespace

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils import math as math_utils

from . import adr as ADR
from . import symmetry as SYM
from .lm7h import reset_from_pose_bank_hold
from .lm7l import ArmGravityFFEncJointPositionAction, ArmGravityFFEncJointPositionActionCfg

__all__ = ["PAYLOAD", "EVENT", "carry_state", "payload_offsets_reset", "payload_link_props", "unscore_floor_edge", "write_payload", "live_payload", "payload_gravity_torque",
           "carry_payload_mass", "carry_payload_offset", "reset_from_pose_bank_hold_arms_default", "CarryArmFFJointPositionAction",
           "CarryArmFFJointPositionActionCfg", "install_adr_group", "install_mirror_rules"]

PAYLOAD = "payload"                       # the ADR group name
EVENT = "carry_payload"                   # the reset event that holds the payload settings and draws the offsets
SIDES = ("left", "right")
BODIES = ("left_wrist_yaw_link", "right_wrist_yaw_link")
MASS_PARAMS = ("left_mass", "right_mass")   # the ADR table's parameter names (order = SIDES)
PROOF_EVERY = 500
_AXIS = {"pitch": (0.0, 1.0, 0.0), "roll": (1.0, 0.0, 0.0), "yaw": (0.0, 0.0, 1.0)}


# ── state ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def carry_state(env) -> SimpleNamespace:
    """env.carry: the drawn payload per env and hand (zeros until the first reset) and the PhysX caches of the payload writer"""
    s = getattr(env, "carry", None)
    if s is None:
        s = SimpleNamespace(mass=torch.zeros(env.num_envs, 2, device=env.device), offset=torch.zeros(env.num_envs, 2, device=env.device),
                            cache=None, writes=0)
        env.carry = s
    return s


def _settings(env) -> dict:
    return env.event_manager.get_term_cfg(EVENT).params


def payload_offsets_reset(env, env_ids, offset_range: tuple = (0.05, 0.15), sphere_r: float = 0.03, ff: str = "blind",
                          bodies: tuple = BODIES):
    """reset event, right BEFORE events.adr: draw each resetting env's two CoM offsets r ~ U(offset_range) (m past the wrist yaw joint).
    The masses are drawn by the ADR group "payload" (events.adr), which writes mass + CoM + inertia (write_payload). sphere_r = the payload's
    own inertia radius; ff = "blind" (the action term subtracts the payload's gravity torque) or "oracle" (it does not) and bodies = the
    two links: provenance in env.yaml (the gene picks the action class; the writer checks bodies against BODIES)."""
    assert tuple(bodies) == BODIES, f"[carry] payload bodies {bodies} != {BODIES}"
    s = carry_state(env)
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None or isinstance(env_ids, slice) else env_ids
    lo, hi = float(offset_range[0]), float(offset_range[1])
    s.offset[ids] = lo + (hi - lo) * torch.rand(len(ids), 2, device=env.device)


# ── the ADR group's writer / reader ──────────────────────────────────────────────────────────────────────────────────────────────────
def _pa(d: torch.Tensor) -> torch.Tensor:
    """parallel-axis term (..., 3) -> (..., 3, 3): (d . d) E - d d^T"""
    eye = torch.eye(3, dtype=d.dtype, device=d.device)
    return (d * d).sum(-1)[..., None, None] * eye - d[..., :, None] * d[..., None, :]


def _cache(env, asset) -> dict:
    """the full CPU PhysX mass / CoM / inertia tensors, read ONCE (the first write, after the startup events), kept current by this
    writer's own writes; the payload links' own m0 / c0 / I0 at that read. Valid while nothing else writes these at reset (the gene
    refuses another reset-time mass / CoM writer)."""
    s = carry_state(env)
    if s.cache is None:
        v = asset.root_physx_view
        b = [asset.body_names.index(n) for n in BODIES]
        masses, coms, inert = v.get_masses().clone(), v.get_coms().clone(), v.get_inertias().clone()
        s.cache = {"b": b, "masses": masses, "coms": coms, "inert": inert, "m0": masses[:, b].clone(), "c0": coms[:, b, :3].clone(),
                   "I0": inert[:, b].reshape(-1, 2, 3, 3).clone()}
        print(f"[carry] payload links {list(BODIES)} (body ids {b}): own mass {[round(float(x), 4) for x in masses[0, b]]} kg, CoM "
              f"{[[round(float(y), 4) for y in coms[0, i, :3]] for i in b]} m (link frame), CoM quat {[[round(float(y), 4) for y in coms[0, i, 3:]] for i in b]}",
              flush=True)
    return s.cache


def payload_link_props(m0, c0, I0, m, r, sphere_r: float):
    """(M, c, I) of link + point mass m at p = (r, 0, 0) (module doc); m0 (...,), c0 (..., 3), I0 (..., 3, 3), m / r (...,). m = 0 -> the
    link's own values exactly"""
    p = torch.zeros_like(c0)
    p[..., 0] = r
    M = m0 + m
    c = (m0[..., None] * c0 + m[..., None] * p) / M[..., None]
    I = I0 + m0[..., None, None] * _pa(c0 - c) + m[..., None, None] * _pa(p - c) \
        + (0.4 * m * sphere_r ** 2)[..., None, None] * torch.eye(3, dtype=c0.dtype)
    on = (m > 0)
    return torch.where(on, M, m0), torch.where(on[..., None], c, c0), torch.where(on[..., None, None], I, I0)


def unscore_floor_edge(a, ids: torch.Tensor) -> torch.Tensor:
    """the payload group's LOW-side boundary envs among `ids` (both hands at the floor 0 kg, which does not move with w): their episodes
    are marked unscored (env_valid False, the state's own flag for the initial reset's episodes), so only the top corner votes.
    -> the bool mask over ids"""
    gi = a.groups.index(PAYLOAD)
    lo_edge = (a.env_group[ids] == gi) & (a.env_side[ids] == 0)
    a.env_valid[ids[lo_edge]] = False
    return lo_edge


def write_payload(env, a, ids: torch.Tensor, vals: torch.Tensor):
    """the ADR writer of group "payload": vals (len(ids), 2) = the drawn masses (kg) of (left, right); the offsets = carry_state's (drawn
    by events.carry_payload just before). Leaves the group's LOW-side boundary episodes unscored (module doc). Writes mass, CoM (position;
    the CoM frame's rotation untouched) and inertia of the two links into PhysX for the envs `ids` only."""
    st = _settings(env)
    s = carry_state(env)
    asset = env.scene[a.asset_name]
    C = _cache(env, asset)
    lo_edge = unscore_floor_edge(a, ids)
    s.mass[ids] = vals.float()
    ic = ids.cpu()
    m, r = vals.detach().double().cpu(), s.offset[ids].double().cpu()
    b = C["b"]
    m0, c0, I0 = C["m0"][ic].double(), C["c0"][ic].double(), C["I0"][ic].double()
    M, c, I = payload_link_props(m0, c0, I0, m, r, float(st["sphere_r"]))
    for k, bi in enumerate(b):
        C["masses"][ic, bi] = M[:, k].to(C["masses"].dtype)
        C["coms"][ic, bi, :3] = c[:, k].to(C["coms"].dtype)
        C["inert"][ic, bi] = I[:, k].reshape(-1, 9).to(C["inert"].dtype)
    v = asset.root_physx_view
    v.set_masses(C["masses"], ic)
    v.set_coms(C["coms"], ic)
    v.set_inertias(C["inert"], ic)
    s.writes += 1
    if s.writes == 1 or s.writes % PROOF_EVERY == 0:
        _proof(env, a, ids, vals, lo_edge, C)


def live_payload(env, a, ids: torch.Tensor) -> torch.Tensor:
    """(len(ids), 2): the payload mass PhysX holds NOW on the two links (live mass - the link's own), for adr._proof"""
    asset = env.scene[a.asset_name]
    C = _cache(env, asset)
    ic = ids.cpu()
    return (asset.root_physx_view.get_masses()[ic][:, C["b"]] - C["m0"][ic]).to(env.device)


def _proof(env, a, ids, vals, lo_edge, C):
    """read back from PhysX: mass and the implied CoM offset r = (M c_x - m0 c0_x) / m of every loaded hand vs what was drawn"""
    s = carry_state(env)
    asset = env.scene[a.asset_name]
    ic = ids.cpu()
    v = asset.root_physx_view
    ml = v.get_masses()[ic][:, C["b"]].double()
    cl = v.get_coms()[ic][:, C["b"], :3].double()
    m = vals.detach().double().cpu()
    dm = (ml - C["m0"][ic].double() - m).abs().max()
    on = m > 1e-3
    r_live = (ml * cl[..., 0] - C["m0"][ic].double() * C["c0"][ic][..., 0].double()) / m.clamp(min=1e-3)
    dr = (r_live - s.offset[ids].double().cpu()).abs()[on].max() if bool(on.any()) else torch.tensor(0.0)
    lo, hi = a.bounds(PAYLOAD)
    gi = a.groups.index(PAYLOAD)
    k = a.env_group[ids]
    hi_edge = (k == gi) & (a.env_side[ids] == 1)
    print(f"[carry] payload write {s.writes}: {len(ids)} envs, w {a.w[PAYLOAD]:g} -> m ~ U({float(lo[0]):g}, {float(hi[0]):g}) kg per hand; "
          f"top corner (both at {float(hi[0]):g} kg) x{int(hi_edge.sum())}, floor corner x{int(lo_edge.sum())} (unscored); drawn mass mean "
          f"{float(m.mean()):.3f} max {float(m.max()):.3f} kg, offsets {float(s.offset[ids].min()):.3f}..{float(s.offset[ids].max()):.3f} m; "
          f"PhysX read-back max |m_live - m0 - m| {float(dm):.1e} kg, max |r_live - r| {float(dr):.1e} m", flush=True)


# ── registration into adr.py / symmetry.py (both files unchanged) ───────────────────────────────────────────────────────────────────────
def install_adr_group():
    """wrap adr.write_group / adr.live_values: group "payload" -> this module, every other group -> the original (idempotent)"""
    if getattr(ADR, "_carry_group_installed", False):
        return
    for fn, want in ((ADR.write_group, ["env", "a", "g", "ids", "vals"]), (ADR.live_values, ["env", "a", "g", "ids"])):
        got = list(inspect.signature(fn).parameters)
        assert got == want, f"[carry] mdp/adr.py {fn.__name__}{tuple(got)} is not the {tuple(want)} this registration wraps: re-check it"
    w0, l0 = ADR.write_group, ADR.live_values

    def write_group(env, a, g, ids, vals):
        if g == PAYLOAD:
            return write_payload(env, a, ids, vals)
        return w0(env, a, g, ids, vals)

    def live_values(env, a, g, ids):
        if g == PAYLOAD:
            return live_payload(env, a, ids)
        return l0(env, a, g, ids)

    write_group.__doc__, live_values.__doc__ = w0.__doc__, l0.__doc__
    write_group.__wrapped__, live_values.__wrapped__ = w0, l0
    ADR.write_group, ADR.live_values = write_group, live_values
    ADR._carry_group_installed = True


def install_mirror_rules():
    """the two critic pairs (left, right) -> swapped by the mirror augmentation"""
    for name in ("carry_payload_mass", "carry_payload_offset"):
        kind = SYM._TERM_KIND.setdefault(name, ("pair", None))
        assert kind == ("pair", None), f"[carry] symmetry._TERM_KIND[{name!r}] is {kind}, not a (left, right) pair"


install_adr_group()
install_mirror_rules()


# ── critic observations ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
def carry_payload_mass(env) -> torch.Tensor:
    """(num_envs, 2): the payload mass of (left, right) hand, kg (critic only)"""
    return carry_state(env).mass


def carry_payload_offset(env) -> torch.Tensor:
    """(num_envs, 2): the payload's CoM distance past the wrist yaw joint of (left, right) hand, m (critic only)"""
    return carry_state(env).offset


# ── the payload-blind arm feed-forward ───────────────────────────────────────────────────────────────────────────────────────────────
def payload_gravity_torque(link_pos, link_quat, axes, side, wrist_pos, wrist_quat, mass, offset, g: float = 9.81) -> torch.Tensor:
    """(N, J): the gravity-compensation torque a point mass needs at the J joints, tau_j = m g (z_j x (p - o_j))_z (module doc).
    link_pos / link_quat (N, J, 3 / 4) = joint j's CHILD link frame (= the joint frame: URDF), axes (J, 3) local, side (J,) long 0 / 1,
    wrist_pos / wrist_quat (N, 2, 3 / 4), mass / offset (N, 2)."""
    N, J = link_pos.shape[:2]
    z = math_utils.quat_apply(link_quat.reshape(-1, 4), axes.expand(N, J, 3).reshape(-1, 3)).reshape(N, J, 3)
    loc = torch.zeros(N, 2, 3, device=wrist_pos.device, dtype=wrist_pos.dtype)
    loc[..., 0] = offset
    p = wrist_pos + math_utils.quat_apply(wrist_quat.reshape(-1, 4), loc.reshape(-1, 3)).reshape(N, 2, 3)
    ps, ms = p[:, side], mass[:, side]                     # (N, J, 3), (N, J): the payload of each joint's own arm
    lever = torch.linalg.cross(z, ps - link_pos, dim=-1)
    return ms * g * lever[..., 2]


class CarryArmFFJointPositionAction(ArmGravityFFEncJointPositionAction):
    """ArmGravityFFEncJointPositionAction whose arm feed-forward does not know the payload (module doc): PhysX's gravity compensation
    minus payload_gravity_torque. Without a payload (carry_state zeros) it is the parent's term bit for bit (the subtraction is 0)."""

    cfg: "CarryArmFFJointPositionActionCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        names = [self._asset.joint_names[i] for i in self._ff_ids]
        links, axes, side = [], [], []
        for n in names:
            sd = next((k for k, s in enumerate(SIDES) if n.startswith(s + "_")), None)
            typ = next((t for t in _AXIS if f"_{t}_" in n), None)
            assert sd is not None and typ is not None, f"[carry] arm ff joint {n}: no side / axis type"
            links.append(self._asset.body_names.index(n.replace("_joint", "_link")))
            axes.append(_AXIS[typ])
            side.append(sd)
        self._pl_links = torch.tensor(links, dtype=torch.long, device=self.device)
        self._pl_axes = torch.tensor(axes, dtype=torch.float32, device=self.device)
        self._pl_side = torch.tensor(side, dtype=torch.long, device=self.device)
        self._pl_wrist = torch.tensor([self._asset.body_names.index(b) for b in BODIES], dtype=torch.long, device=self.device)
        gz = float(env.sim.cfg.gravity[2])
        assert gz < 0 and abs(env.sim.cfg.gravity[0]) + abs(env.sim.cfg.gravity[1]) == 0.0, f"[carry] gravity {env.sim.cfg.gravity}: -z expected"
        self._pl_g = -gz
        self._pl_n = 0
        print(f"[carry] arm ff PAYLOAD-BLIND: {len(names)} joints {names} -> child links {[self._asset.body_names[i] for i in links]}, "
              f"payload on {list(BODIES)}, g {self._pl_g}", flush=True)

    def payload_torque(self) -> torch.Tensor:
        d = self._asset.data
        s = carry_state(self._env)
        return payload_gravity_torque(d.body_link_pos_w[:, self._pl_links], d.body_link_quat_w[:, self._pl_links], self._pl_axes,
                                      self._pl_side, d.body_link_pos_w[:, self._pl_wrist], d.body_link_quat_w[:, self._pl_wrist],
                                      s.mass, s.offset, self._pl_g)

    def _arm_gravity(self) -> torch.Tensor:
        g = super()._arm_gravity()
        tp = self.payload_torque()
        self._pl_n += 1
        if self._env.common_step_counter % 2400 == 1 and self._pl_n % int(getattr(self._env.cfg, "decimation", 1)) == 1:
            print(f"[carry] arm ff: payload torque subtracted now mean |tau| {float(tp.abs().mean()):.3f} Nm, max {float(tp.abs().max()):.2f} Nm "
                  f"(per joint {[round(x, 2) for x in tp.abs().mean(dim=0).tolist()]})", flush=True)
        return g - tp


@configclass
class CarryArmFFJointPositionActionCfg(ArmGravityFFEncJointPositionActionCfg):
    class_type: type = CarryArmFFJointPositionAction


# ── the handover bank start with the arms at the default pose ───────────────────────────────────────────────────────────────────────
def reset_from_pose_bank_hold_arms_default(env, env_ids, bank: str, prob: float = 0.5, pos_noise: float = 0.03, vel_noise: float = 0.3,
                                           hold_s: float = 3.0, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                                           arm_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """lm7h.reset_from_pose_bank_hold, then the picked envs (= those it put in a handover hold) get arm_cfg's joints at the default + U(+-
    pos_noise) rad, velocity U(+-vel_noise) rad/s (the bank's own noise), clamped to the soft limits (module doc)"""
    assert int(round(hold_s / env.step_dt)) > 0, "[carry] the picked bank envs are found by their handover hold: hold_s > 0"
    reset_from_pose_bank_hold(env, env_ids, bank=bank, prob=prob, pos_noise=pos_noise, vel_noise=vel_noise, hold_s=hold_s, asset_cfg=asset_cfg)
    pick = env_ids[env._lm7h_hold[env_ids] > 0]
    if pick.numel() == 0:
        return
    asset = env.scene[arm_cfg.name]
    j = arm_cfg.joint_ids
    q = asset.data.default_joint_pos[pick][:, j]
    q = q + math_utils.sample_uniform(-pos_noise, pos_noise, q.shape, env.device)
    lim = asset.data.soft_joint_pos_limits[pick][:, j]
    q = q.clamp(lim[..., 0], lim[..., 1])
    qd = math_utils.sample_uniform(-vel_noise, vel_noise, q.shape, env.device)
    asset.write_joint_state_to_sim(q, qd, joint_ids=j, env_ids=pick)
    st = getattr(env, "_carry_bank", None)
    if st is None:
        env._carry_bank = st = {"n": 0, "next": 1}
    st["n"] += int(pick.numel())
    if st["n"] >= st["next"]:
        st["next"] = max(1, st["n"]) * 10
        print(f"[carry] bank starts with the arms at the default pose: {st['n']} so far (|q - default| <= {pos_noise} rad)", flush=True)
