"""carry2 (2026-12-23, smoked locally) unit tests, no simulator: the REAL mdp/carry2_core.py and mdp/adr_state.py (pure torch,
loaded by path), the REAL scripts/carry2_surgery.py on a SYNTHETIC checkpoint of the parent's shapes (the real parent only with --real),
and the names mdp/carry2.py / robots/h1_2/carry2_env_cfg.py use (read from their source, not imported: they import isaaclab).
mdp/carry2.py's Isaac Lab wrapper is exercised by the 90-iteration smokes (not run: scaffold).
  1. the URDF: CHAIN (origins, rpy, axes, limits, efforts, child masses and CoMs, the hand lumped into wrist_yaw) = the file, its md5.
  2. forward kinematics: carry1's points at all arm joints 0 (shoulder, elbow, wrist yaw, palm); the conventions (+ shoulder pitch swings
     the upper arm back; elbow pi/2 = forearm down).
  3. the mirror: FK of the right arm at mirror(q) = the left arm's FK at q reflected in y (every joint origin and the grip point).
  4. statics: carry1's numbers (forearm + hand 5.79 Nm; 3.82 kg at eta 1, 3.25 kg at eta 0.9, payload 0.10 m past the wrist); a_j and
     b_j(r) = the finite-difference gradient of the potential energy; feasible_mass = a brute-force scan.
  5. clearance: the box / segment distances vs brute force; the arm model is CONSERVATIVE on the 7 mesh-measured reference poses (model
     gap <= mesh distance, torso and lower separately); the walk's default arm pose is a valid hold pose.
  6. the hold bank (no BANK family): every entry re-checked valid; entry 0 = the walk's default; the per-class quotas; symmetric entries
     mirrored within the jitter; FRONT pairs 0.20 .. 0.50 m apart; arm-arm gaps >= CLEAR_PAIR; the same seed -> the same bank.
  7. the BANK family on the real balance bank (CPU torch.load, skipped if absent): its accepted share, its entries are bank rows.
  8. the hold inputs and the hold income: the mirror swaps the three pairs; e = 0 at the hold; an elbow sag of 0.1 rad -> 3.5 cm;
     exp(-(e / 0.03)^2): 1 cm 0.895, 3 cm 0.368.
  9. the load: the empty-hand mask frequencies (p_one, p_none, never both at an edge); m = f C mask <= the feasible mass; at f = 1 the
     binding joint sits exactly at eta L.
 10. the ADR state with caps and the hold gate (the walk's quantile rule): the stick group stays at its cap 0.2101 while the load group
     widens to 1.0; the load floor edge is never scored; the default gate is 5 cm; a high edge that tracked but sagged 7 cm FAILS (gate on) /
     passes (gate off); a 4 cm hold fails the 3 cm gate and passes the 5 cm one; the
     checkpoint round trip clamps a restored stick width 0.2771 to 0.2101.
 11. HoldLog: per family / per fraction bin means and shares.
 12. the surgery on a synthetic checkpoint of the parent's shapes: the padded actor / critic = the parent for random new inputs; Adam.
 13. bookkeeping: the observation terms the gene appends = the surgery's NEW_*_TERMS; the mirror rules carry2.py registers are "pair";
     the env cfg's P0 = the lineage check's; the 7 job rows and their levers; carry2_still added as a cost.
 14. the sway cost: grip_velocity = the central difference of the grip point (both arms), the mirror, qd = 0 -> 0, the worked number
     (elbow 0.5 rad/s, horizontal forearm: 0.173 m/s -> 0.30 per second at W_STILL 10).
Usage: python -I scripts/test_carry2_terms.py [--real]          -> "ALL PASS"
"""
import argparse
import ast
import hashlib
import importlib.util
import math
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
MDP = REPO / "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/mdp"
CFG = REPO / "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/h1_2/carry2_env_cfg.py"
AIL = REPO.parent / "aspired-isaac-lab"
URDF = AIL / "assets/robot/h1_2/h1_2_comx06_hand790.urdf"
BANK = AIL / "assets/pose_banks/balance_p16c_sw_enc01_2026-10-22_ff_2026-12-08.pt"
FAILS = []
D = torch.float64


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


C = load("carry2_core_by_path", MDP / "carry2_core.py")
A = load("adr_state_by_path", MDP / "adr_state.py")
S = load("carry2_surgery_by_path", HERE / "carry2_surgery.py")


def check(c, msg):
    print(("  ok  " if c else "  FAIL ") + msg)
    if not c:
        FAILS.append(msg)


def close(a, b, tol=1e-5):
    return abs(float(a) - float(b)) <= tol


def rand_q(n, side, gen, margin=0.1):
    lo, hi = C.soft_limits(side, margin=margin)
    return lo + (hi - lo) * torch.rand(n, 7, generator=gen, dtype=D)


# ── 1 ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def t1_urdf():
    print("1. the URDF")
    if not URDF.exists():
        check(True, f"(skipped: {URDF} absent)")
        return
    check(hashlib.md5(URDF.read_bytes()).hexdigest() == C.URDF_MD5, f"md5 {C.URDF_MD5}")
    root = ET.parse(URDF).getroot()
    links = {l.get("name"): l for l in root.findall("link")}
    joints = {j.get("name"): j for j in root.findall("joint")}
    kids = {}
    for j in root.findall("joint"):
        kids.setdefault(j.find("parent").get("link"), []).append(j)
    vec = lambda s: [float(x) for x in (s or "0 0 0").split()]  # noqa: E731

    def rpy(r, p, y):
        return C._rpy(r, p, y)

    def lump(l, R=torch.eye(3, dtype=D), p=torch.zeros(3, dtype=D)):
        i = links[l].find("inertial")
        m = float(i.find("mass").get("value")) if i is not None else 0.0
        c = torch.tensor(vec(i.find("origin").get("xyz")) if i is not None and i.find("origin") is not None else [0, 0, 0], dtype=D)
        M, Sm = m, m * (R @ c + p)
        for j in kids.get(l, []):
            o = j.find("origin")
            mm, ss = lump(j.find("child").get("link"), R @ rpy(*vec(o.get("rpy"))), p + R @ torch.tensor(vec(o.get("xyz")), dtype=D))
            M, Sm = M + mm, Sm + ss
        return M, Sm

    worst = 0.0
    for side in C.SIDES:
        for k, n in enumerate(C.ARM_JOINTS):
            j = joints[f"{side}_{n}_joint"]
            xyz, r, ax, lim, eff, m, com = C.CHAIN[side][k]
            o, li = j.find("origin"), j.find("limit")
            got = vec(o.get("xyz")) + vec(o.get("rpy")) + vec(j.find("axis").get("xyz")) + [float(li.get("lower")), float(li.get("upper")), float(li.get("effort"))]
            want = list(xyz) + list(r) + list(ax) + list(lim) + [eff]
            worst = max(worst, max(abs(a - b) for a, b in zip(got, want)))
            child = j.find("child").get("link")
            if n == "wrist_yaw":
                M, Sm = lump(child)
                cm = (Sm / M).tolist()
            else:
                i = links[child].find("inertial")
                M, cm = float(i.find("mass").get("value")), vec(i.find("origin").get("xyz"))
            worst = max(worst, abs(M - m), max(abs(a - b) for a, b in zip(cm, com)))
    check(worst < 1e-5, f"CHAIN = the URDF for both arms (origins, rpy, axes, limits, efforts, masses, CoMs; the hand lumped), max |diff| {worst:.1e}")


# ── 2 ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def t2_fk():
    print("2. forward kinematics")
    z = torch.zeros(1, 7, dtype=D)
    for side, s in (("left", 1.0), ("right", -1.0)):
        fk = C.arm_fk(z, side)
        o = fk["o"][0]
        pts = {"shoulder": (o[0], (0.0, s * 0.1481, 0.4233)), "elbow": (o[3], (0.006, s * 0.2424, 0.106)),
               "wrist yaw": (o[6], (0.232, s * 0.2095, 0.095)), "palm": (C.grip_point(z, side)[0], (0.352, s * 0.2095, 0.095))}
        err = max(float((p - torch.tensor(w, dtype=D)).abs().max()) for p, w in pts.values())
        check(err < 6e-4, f"{side} at arm joints 0: shoulder / elbow / wrist yaw / palm = carry1's points (max |diff| {err * 1e3:.2f} mm)")
    q = torch.tensor([[0.4, 0, 0, 0, 0, 0, 0]], dtype=D)
    check(float(C.arm_fk(q, "left")["o"][0, 3, 0]) < -0.1, "+0.4 shoulder pitch swings the upper arm BACK (elbow x < -0.1 m)")
    q = torch.tensor([[0, 0, 0, math.pi / 2, 0, 0, 0]], dtype=D)
    o = C.arm_fk(q, "left")["o"][0]
    check(close(o[6, 2] - o[3, 2], -0.226, 0.02) and abs(float(o[6, 0] - o[3, 0])) < 0.02, "elbow pi/2: the forearm hangs straight down (wrist 0.226 m below the elbow)")


# ── 3 ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def t3_mirror():
    print("3. the mirror")
    g = torch.Generator().manual_seed(3)
    q = rand_q(500, "left", g)
    fl, fr = C.arm_fk(q, "left"), C.arm_fk(C.mirror_q(q), "right")
    refl = torch.tensor([1.0, -1.0, 1.0], dtype=D)
    e1 = float((fr["o"] - fl["o"] * refl).abs().max())
    e2 = float((C.grip_point(C.mirror_q(q), "right") - C.grip_point(q, "left") * refl).abs().max())
    check(e1 < 1e-9 and e2 < 1e-9, f"FK right(mirror q) = reflect_y(FK left(q)) at 500 random poses (joint origins {e1:.1e}, grip {e2:.1e} m)")
    check(torch.equal(C.mirror_q(C.mirror_q(q)), q), "mirror_q is its own inverse")


# ── 4 ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def potential(q, side, r=None):
    """g x (sum m_i z(com_i)) of the arm's own links, or of a 1 kg point at r past the wrist yaw joint"""
    fk = C.arm_fk(q, side)
    if r is not None:
        p = fk["o"][..., 6, :] + r * fk["R"][..., 6, :, 0]
        return C.G * p[..., 2]
    m = torch.tensor([c[5] for c in C.CHAIN[side]], dtype=D)
    cl = torch.tensor([c[6] for c in C.CHAIN[side]], dtype=D)
    com = fk["p"] + (fk["R"] @ cl[..., None]).squeeze(-1)
    return C.G * (m * com[..., 2]).sum(-1)


def t4_statics():
    print("4. statics")
    z = torch.zeros(1, 7, dtype=D)
    a, b0, b1 = C.arm_statics(z, "left")
    check(close(a[0, 3].abs(), 5.79, 0.01), f"forearm + hand at the elbow, forearm horizontal: {float(a[0, 3].abs()):.3f} Nm (carry1 5.79)")
    m1 = C.feasible_mass(a, b0 + 0.10 * b1, eta=1.0, m_abs=99.0)
    m9 = C.feasible_mass(a, b0 + 0.10 * b1, eta=0.9, m_abs=99.0)
    check(close(m1, 3.82, 0.01) and close(m9, 3.25, 0.01), f"payload 0.10 m past the wrist: {float(m1):.3f} kg at eta 1 ((18 - 5.8) / (9.81 x 0.326)), "
          f"{float(m9):.3f} kg at eta 0.9 ((16.2 - 5.8) / 3.20)")
    g = torch.Generator().manual_seed(4)
    h = 1e-6
    worst_a = worst_b = 0.0
    for side in C.SIDES:
        q = rand_q(64, side, g)
        a, b0, b1 = C.arm_statics(q, side)
        r = 0.12
        for j in range(7):
            dq = torch.zeros(7, dtype=D)
            dq[j] = h
            ga = (potential(q + dq, side) - potential(q - dq, side)) / (2 * h)
            gb = (potential(q + dq, side, r) - potential(q - dq, side, r)) / (2 * h)
            worst_a = max(worst_a, float((ga - a[:, j]).abs().max()))
            worst_b = max(worst_b, float((gb - (b0[:, j] + r * b1[:, j])).abs().max()))
    check(worst_a < 1e-6 and worst_b < 1e-6, f"a_j = dV_arm/dq_j and b0_j + r b1_j = dV_payload/dq_j (1 kg, r 0.12) at 64 random poses per side "
          f"(central differences, max |diff| {worst_a:.1e} / {worst_b:.1e} Nm)")
    q = rand_q(200, "left", g)
    a, b0, b1 = C.arm_statics(q, "left")
    b = b0 + 0.15 * b1
    mf = C.feasible_mass(a, b, eta=0.9, m_abs=C.M_ABS)
    grid = torch.arange(0.0, C.M_ABS + 1e-9, 0.001, dtype=D)
    lim = 0.9 * C.effort_limits()
    ok = ((a[:, None, :] + b[:, None, :] * grid[None, :, None]).abs() <= lim).all(-1)          # (200, G)
    first_bad = torch.where(ok.all(-1), torch.full((200,), len(grid), dtype=torch.long), (~ok).double().argmax(-1))
    brute = torch.where(first_bad > 0, grid[(first_bad - 1).clamp(min=0)], torch.zeros(200, dtype=D))
    brute = torch.where(first_bad == len(grid), torch.full_like(brute, C.M_ABS), brute)
    err = float((mf - brute).abs().max())
    check(err <= 0.0011, f"feasible_mass = a brute-force scan of |a + b m| <= 0.9 L over m in 1 g steps at 200 random poses (max |diff| {err * 1e3:.2f} g)")


# ── 5 ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def t5_clearance():
    print("5. clearance")
    g = torch.Generator().manual_seed(5)
    p = (torch.rand(2000, 3, generator=g, dtype=D) - 0.5)
    c, h = (0.01, -0.02, 0.03), (0.07, 0.1, 0.05)
    ct, ht = torch.tensor(c, dtype=D), torch.tensor(h, dtype=D)
    near = torch.maximum(torch.minimum(p, ct + ht), ct - ht)
    out = (p - near).norm(dim=-1)
    inside = ((p - ct).abs() <= ht).all(-1)
    ref = torch.where(inside, -(ht - (p - ct).abs()).amin(-1), out)
    check(float((C._box_dist(p, c, h) - ref).abs().max()) < 1e-12, "box distance = the clamp construction (outside) / minus the depth (inside)")
    A_, B_ = torch.rand(5, 3, generator=g, dtype=D), torch.rand(5, 3, generator=g, dtype=D)
    t = torch.linspace(0, 1, 20001, dtype=D)
    seg = A_[:, None, :] + t[None, :, None] * (B_ - A_)[:, None, :]
    brute = (p[:200, None, None, :] - seg[None]).norm(dim=-1).amin(-1)
    check(float((C._seg_dist(p[:200], A_, B_) - brute).abs().max()) < 1e-4, "segment distance = a dense scan of the segment")
    worst = []
    for name, (q, (mt, ml)) in C.MESH_TRUTH.items():
        pts, rad = C.arm_points(torch.tensor([q], dtype=D), "left")
        tg, lg = C.body_gaps(pts, rad)
        worst.append((name, float(mt - tg), float(ml - lg)))
    check(all(a >= 0 and b >= 0 for _, a, b in worst), "the arm model is conservative on the 7 mesh-measured poses (mesh - model, torso / lower, cm): "
          + ", ".join(f"{n} {100 * a:+.1f} / {100 * b:+.1f}" for n, a, b in worst))
    legs = C.leg_capsules()
    q0 = torch.tensor([C.NOMINAL_Q], dtype=D)
    vl, _, dl = C.check_arm(q0, "left", torch.tensor([C.NOMINAL]), legs)
    vr, _, dr = C.check_arm(C.mirror_q(q0), "right", torch.tensor([C.NOMINAL]), legs)
    check(bool(vl.all() and vr.all()), f"the walk's default arm pose (0.4 / 0.3) is a valid hold pose (margin {float(dl['body_gap']):+.4f} m over "
          f"CLEAR_TORSO {C.CLEAR_TORSO} / CLEAR_LOWER {C.CLEAR_LOWER}; its mesh clearance 2.9 cm)")
    qb = torch.tensor([[0.0, 0.0, 0.0, math.pi / 2, 0.0, 0.0, 0.0]], dtype=D)
    vb, bb, _ = C.check_arm(qb, "left", torch.tensor([C.SIDE]), legs)
    check(not bool(vb.all()) and bool(bb["clearance"].all()), "an arm hanging straight down at shoulder roll 0 (a bag against the thigh) is refused")


# ── 6 ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
MIX_NOBANK = (0.5, 0.35, 0.15, 0.0)


def t6_bank():
    print("6. the hold bank (no BANK family)")
    t0 = time.time()
    B = C.build_hold_bank(1024, mix=MIX_NOBANK, seed=7, chunk=1024)
    dt = time.time() - t0
    q, fam, sym = B["q"], B["fam"], B["sym"]
    legs = C.leg_capsules()
    vL, _, dL = C.check_arm(q[:, 0], "left", fam[:, 0], legs)
    vR, _, dR = C.check_arm(q[:, 1], "right", fam[:, 1], legs)
    pg = C.pair_clearance(dL["pts"], dL["rad"], dR["pts"], dR["rad"])
    check(bool(vL.all() and vR.all() and (pg >= C.CLEAR_PAIR).all()), f"all 1024 entries re-checked valid (limits, adduction, region, clearance, "
          f">= {C.M_MIN} kg at r {C.R_RANGE[1]}, arm-arm gap >= {C.CLEAR_PAIR} m); built in {dt:.1f} s on the CPU")
    n0 = torch.tensor(C.NOMINAL_Q, dtype=D)
    check(torch.equal(q[0, 0], n0) and torch.equal(q[0, 1], C.mirror_q(n0[None])[0]) and bool(sym[0]), "entry 0 = the walk's default arms exactly")
    want_sym = round(1023 * C.P_SYM * MIX_NOBANK[C.FRONT])
    got_sym = int((sym[1:] & (fam[1:, 0] == C.FRONT)).sum())
    check(got_sym == want_sym and bool((fam[sym, 0] == fam[sym, 1]).all()), f"quota: {got_sym} symmetric FRONT entries (want {want_sym}); a symmetric "
          f"entry has one family; realised left-arm mix {[round(x, 3) for x in B['mix_left']]}")
    s = sym.clone()
    s[0] = False
    dev = (C.mirror_q(q[s, 1]) - q[s, 0]).abs().amax(-1)
    check(bool((dev <= C.SYM_JITTER + 1e-9).all()), f"symmetric entries: the right arm = the mirrored left within the jitter (max {float(dev.max()):.3f} rad)")
    fs = s & (fam[:, 0] == C.FRONT)
    sep = (B["grip"][fs, 0] - B["grip"][fs, 1]).norm(dim=-1)
    check(bool(((sep >= C.SYM_SEP[0]) & (sep <= C.SYM_SEP[1])).all()), f"symmetric FRONT = a two-hand object: grip points {float(sep.min()):.3f} .. "
          f"{float(sep.max()):.3f} m apart")
    B2 = C.build_hold_bank(1024, mix=MIX_NOBANK, seed=7, chunk=1024)
    check(torch.equal(B2["q"], q), "the same seed builds the same bank")
    ind = ~sym
    asym = int((fam[ind, 0] != fam[ind, 1]).sum())
    check(asym > 100, f"independent entries mix families across the arms ({asym} of {int(ind.sum())} have two families)")
    for f in (C.FRONT, C.SIDE):
        k = fam == f
        gp = B["grip"][k]
        print(f"      {C.FAMILIES[f]:7s} grip x {float(gp[:, 0].min()):+.2f}..{float(gp[:, 0].max()):+.2f}  |y| {float(gp[:, 1].abs().min()):.2f}.."
              f"{float(gp[:, 1].abs().max()):.2f}  z {float(gp[:, 2].min()):+.2f}..{float(gp[:, 2].max()):+.2f} m; load cap at r 0.15 p10 / p50 "
              f"{[round(float(x), 2) for x in torch.quantile(B['m_feas_hi'][k], torch.tensor([0.1, 0.5], dtype=D))]} kg")
    return B


# ── 7 ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def t7_bank_family():
    print("7. the BANK family (the balance bank's arm poses)")
    if not BANK.exists():
        check(True, f"(skipped: {BANK} absent)")
        return
    b = torch.load(BANK, map_location="cpu", weights_only=False)
    arms = C.bank_arm_poses(b["q"].double(), b["joint_names"])
    B = C.build_hold_bank(512, bank_arms=arms, seed=8, chunk=512)
    k = B["fam"] == C.BANK
    qa = B["q"][k[:, 0], 0]
    d = (qa[:, None, :] - arms[None, :, 0, :]).abs().amax(-1).amin(-1)
    st = B["stats"]["ind_bank"]
    check(bool(k.any()) and float(d.max()) < 1e-9, f"BANK entries ({int(k.sum())} arms) are balance-bank arm poses unchanged; the bank's "
          f"left arms accepted {st['kept']} of {st['drawn']} drawn independent rows (limits {st['limits']}, adduction {st['adduct']}, region "
          f"{st['region']}, clearance {st['clearance']})")
    check([round(x, 2) for x in B["mix_left"]] == [round(x, 2) for x in C.MIX], f"left-arm family mix {[round(x, 3) for x in B['mix_left']]} = MIX {C.MIX}")


# ── 8 ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def t8_hold(B):
    print("8. the hold inputs and the hold income")
    q, grip = B["q"], B["grip"]
    qm = torch.stack([C.mirror_q(q[:, 1]), C.mirror_q(q[:, 0])], 1)        # the mirror image: the right arm mirrored becomes the left
    gm = C.grip_points(qm)
    f, fm = C.hold_features(grip), C.hold_features(gm)
    err = max(float((a.flip(-1) - b).abs().max()) for a, b in zip(f, fm))
    check(err < 1e-9, f"the mirrored pose's three pairs = the pairs swapped (max {err:.1e}): the symmetry kind 'pair' is right for x, out, z")
    lo = min(float(x.min()) for x in f)
    hi = max(float(x.max()) for x in f)
    check(-2.5 < lo and hi < 2.5, f"the hold inputs over the bank lie in [{lo:.2f}, {hi:.2f}] (centre {C.FEAT_CENTRE}, scale {C.FEAT_SCALE})")
    check(float(C.hold_error(q, grip).max()) < 1e-12, "e = 0 at the hold pose")
    z = torch.zeros(1, 2, 7, dtype=D)
    zs = z.clone()
    zs[0, 0, 3] = 0.1
    e = C.hold_error(zs, C.grip_points(z))
    check(close(e[0, 0], 0.0346, 0.001) and float(e[0, 1]) == 0.0, f"an elbow sag of 0.1 rad at the horizontal forearm: e = {float(e[0, 0]) * 100:.2f} cm "
          f"(0.1 x 0.346 m lever), the other hand 0")
    k = C.hold_kernel(torch.tensor([0.0, 0.01, 0.03, 0.06], dtype=D))
    check(close(k[1], math.exp(-1 / 9)) and close(k[2], math.exp(-1)) and close(k[3], math.exp(-4)),
          f"exp(-(e / 0.03)^2): 0 {float(k[0]):.3f}, 1 cm {float(k[1]):.3f}, 3 cm {float(k[2]):.3f}, 6 cm {float(k[3]):.3f}")


# ── 9 ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def t9_load(B):
    print("9. the load")
    g = torch.Generator().manual_seed(9)
    n = 200000
    m = C.draw_load_mask(n, C.P_ONE, C.P_NONE, gen=g)
    none, one = (m.sum(1) == 0).double().mean(), (m.sum(1) == 1).double().mean()
    check(close(none, C.P_NONE, 0.004) and close(one, C.P_ONE, 0.004), f"off the edge: both empty {float(none):.3f} (p_none {C.P_NONE}), one empty "
          f"{float(one):.3f} (p_one {C.P_ONE})")
    me = C.draw_load_mask(n, C.P_ONE, C.P_NONE, edge=torch.ones(n, dtype=torch.bool), gen=g)
    check(int((me.sum(1) == 0).sum()) == 0 and close((me.sum(1) == 1).double().mean(), C.P_ONE, 0.004), "at the load group's edge: never both empty, "
          "one empty with p_one")
    nb = B["q"].shape[0]
    r = C.R_RANGE[0] + (C.R_RANGE[1] - C.R_RANGE[0]) * torch.rand(nb, 2, generator=g, dtype=D)
    cap = C.capacity(B["a"], B["b0"], B["b1"], r)
    f = torch.rand(nb, 2, generator=g, dtype=D)
    mm = f * cap
    b = B["b0"] + r[..., None] * B["b1"]
    tau = (B["a"] + b * mm[..., None]).abs() / C.effort_limits()
    check(bool((tau <= C.ETA + 1e-9).all()), f"m = f C: every arm joint stays within eta L (max |tau| / L {float(tau.max()):.3f}, eta {C.ETA})")
    t1 = (B["a"] + b * cap[..., None]).abs() / C.effort_limits()
    bind = cap < C.M_ABS - 1e-9
    check(bool(((t1.amax(-1) - C.ETA).abs() < 1e-9)[bind].all()) and bool((cap[~bind] == C.M_ABS).all()),
          f"at f = 1 the binding joint sits at exactly eta L ({int(bind.sum())} hands statics-bound, {int((~bind).sum())} at M_ABS {C.M_ABS} kg)")


# ── 10 ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def t10_adr():
    print("10. the ADR state with caps and the hold gate")
    AH = C.make_adr_state_hold(A.AdrState)
    table = {"stick": {"j": [0.9, 1.1, 0.5, 1.5]}, C.LOAD_GROUP: {p: list(C.LOAD_TABLE) for p in C.LOAD_PARAMS}}
    N = 256

    def make(on=True, tol=None):                     # tol None: the default HOLD_GATE tolerance (HOLD_TOL, 5 cm since 2026-12-23)
        hold = {"on": on} if tol is None else {"tol": tol, "on": on}
        return AH(("stick", C.LOAD_GROUP), table, N, "cpu", w_cap={"stick": 0.2101, C.LOAD_GROUP: 1.0}, hold=hold,
                  init={"stick": 0.2101, C.LOAD_GROUP: 0.0}, w_max=1.0, n_buffer=8, rule="quantile", q_pct=0.05, ref_n=64)

    def episodes(a, ids, k, side, q, err, steps=10):
        ids = torch.as_tensor(ids)
        a.begin_episodes(ids, torch.full((len(ids),), k), torch.full((len(ids),), side), torch.ones(len(ids), dtype=torch.bool))
        e = torch.zeros(N)
        e[ids] = err
        st = torch.zeros(N, dtype=torch.bool)
        st[ids[: len(ids) // 2]] = True
        for _ in range(steps):
            a.count_steps(st)
            a.count_hold(e)
        g = torch.Generator().manual_seed(int(ids[0]) + 17 * steps)
        qq = q + 0.01 * torch.randn(len(ids), generator=g)
        return a.end_episodes(ids, torch.ones(len(ids), dtype=torch.bool), qq, torch.full((len(ids),), float(steps)))

    a = make()
    check(a.w == {"stick": 0.2101, C.LOAD_GROUP: 0.0}, f"widths at init {a.w}")
    check(C.HOLD_TOL == 0.05 and a.hold_tol == C.HOLD_TOL and a.settings()["hold"]["tol"] == 0.05,
          f"the default hold gate is 5 cm (decision 2026-12-23): HOLD_TOL {C.HOLD_TOL}, the state's tol {a.hold_tol}")
    gi = a.groups.index(C.LOAD_GROUP)
    for _ in range(2):
        episodes(a, range(0, 128), -1, 0, 0.5, 0.0)                     # nominal episodes fill the quantile reference
    check(a.ref.ready, f"the quantile reference ring is full ({a.ref.count} of {a.ref_n})")
    ids = torch.arange(128, 136)
    a.begin_episodes(ids, torch.full((8,), gi), torch.zeros(8, dtype=torch.long), torch.ones(8, dtype=torch.bool))
    check(not bool(a.env_valid[ids].any()), "the load group's LOW edge (both fractions 0) is never scored")
    d = episodes(a, range(136, 144), gi, 1, 0.55, 0.01)
    check(len(d) == 1 and d[0][0] == C.LOAD_GROUP and close(d[0][4], 0.05), f"8 high-edge episodes that tracked AND held (e 1 cm) -> WIDEN {d}")
    d = episodes(a, range(144, 152), gi, 1, 0.55, 0.07)
    check(len(d) == 1 and close(d[0][4], 0.0) and a.hold_edge["failed_by_hold"] == 8, f"8 that tracked but SAGGED (e 7 cm) -> fail -> SHRINK {d}")
    b = make(on=False)
    for _ in range(2):
        episodes(b, range(0, 128), -1, 0, 0.5, 0.0)
    d = episodes(b, range(144, 152), gi, 1, 0.55, 0.07)
    check(len(d) == 1 and close(d[0][4], 0.05), f"the same with the gate OFF (carry1's rule) -> WIDEN {d}")
    out = {}
    for tol in (0.03, 0.05):                        # the rows carry2_gate3 / carry2_ctrl: a 4 cm hold
        t = make(tol=tol)
        for _ in range(2):
            episodes(t, range(0, 128), -1, 0, 0.5, 0.0)
        out[tol] = episodes(t, range(144, 152), gi, 1, 0.55, 0.04)
    check(close(out[0.03][0][4], 0.0) and close(out[0.05][0][4], 0.05), f"a 4 cm hold FAILS the 3 cm gate (carry2_gate3) and PASSES the 5 cm "
          f"gate (carry2_ctrl): {out}")
    for _ in range(25):
        episodes(a, range(160, 168), gi, 1, 0.55, 0.01)
    check(a.w[C.LOAD_GROUP] == 1.0, f"the load group widens to its cap 1.0 (w {a.w[C.LOAD_GROUP]})")
    d = episodes(a, range(170, 178), 0, 1, 0.55, 0.0)
    check(len(d) == 1 and d[0][4] == 0.2101 and a.w["stick"] == 0.2101, f"a passing stick buffer stays at the stick cap 0.2101 (the walk's adr_wmax) {d}")
    sd = a.state_dict()
    sd["w"]["stick"] = 0.2771
    c = make()
    msg = c.load_state_dict(sd)
    check(c.w["stick"] == 0.2101 and c.w[C.LOAD_GROUP] == 1.0 and "clamped" in msg, f"restore: stick 0.2771 -> 0.2101, load 1.0 ({msg[-90:]})")
    c2 = make()
    sd2 = {k: v for k, v in sd.items()}
    sd2["w"] = {"stick": 0.15}
    c2.load_state_dict(sd2)
    check(c2.w == {"stick": 0.15, C.LOAD_GROUP: 0.0}, f"a parent checkpoint without the load group: stick restored, load at init {c2.w}")
    ld = a.log_dict()
    check(ld[f"{C.LOAD_GROUP}_hi_held"] >= 0 and ld["hold_err_edge_mm"] > 0 and "w_cap" in a.settings(), f"log: held share "
          f"{ld[f'{C.LOAD_GROUP}_hi_held']:.3f}, edge error {ld['hold_err_edge_mm']:.1f} mm, nominal {ld['hold_err_nom_mm']:.1f} mm; settings carry w_cap / hold")


# ── 11 ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def t11_holdlog():
    print("11. HoldLog")
    h = C.HoldLog()
    e = torch.tensor([[0.005, 0.02], [0.04, 0.0]])
    fam = torch.tensor([[C.FRONT, C.SIDE], [C.FRONT, C.NOMINAL]])
    fr = torch.tensor([[0.9, 0.2], [0.5, 0.0]])
    h.add(e, fam, fr)
    s = h.summary()
    fr_ = s["family"]["front"]
    check(fr_[0] == 2 and close(fr_[1], 0.0225) and close(fr_[2], 0.5) and close(fr_[3], 0.5), f"front: n 2, mean 2.25 cm, <= 1 cm 0.5, <= 3 cm 0.5 {fr_}")
    check(s["fraction"]["empty"][0] == 1 and s["fraction"]["f<=1"][0] == 1 and s["fraction"]["f<0.67"][0] == 1, f"fraction bins {s['fraction']}")
    v = torch.zeros(2, 2, 3)
    v[0, 0, 2], v[0, 1, 0], v[1, 0, 1], v[1, 1, 2] = 0.10, 0.20, 0.30, 0.05
    h.add_still(v, fam, torch.tensor([True, False]))
    st = s = h.summary()["still"]
    check(st["front"][0] == 1 and close(st["front"][1], 0.10) and st["front"][2] == 1 and close(st["front"][3], 0.30)
          and st["side"][0] == 1 and close(st["side"][1], 0.20) and st["nominal"][2] == 1 and close(st["nominal"][3], 0.05) and st["bank"] == (0, 0.0, 0, 0.0),
          f"grip speed rms by family, walking / standing: {st}")
    h2 = C.HoldLog()
    h2.add_still(v, fam, torch.tensor([True, False]), valid=torch.tensor([True, False]))
    st2 = h2.summary()["still"]
    check(st2["front"][0] == 1 and close(st2["front"][1], 0.10) and st2["front"][2] == 0 and st2["nominal"][2] == 0,
          f"valid=False (an env reset this step) leaves that env out of the grip speed: {st2}")


# ── 14 ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def t14_still():
    print("14. the sway cost: the grip point's velocity in the torso frame")
    g = torch.Generator().manual_seed(14)
    n, h = 512, 1e-6
    q = torch.stack([rand_q(n, sd, g) for sd in C.SIDES], 1)                    # (n, 2, 7)
    qd = torch.randn(n, 2, 7, generator=g, dtype=D)
    v = C.grip_velocity(q, qd)
    fd = (C.grip_points(q + h * qd) - C.grip_points(q - h * qd)) / (2 * h)      # d/dt grip(q + t qd) at t = 0
    err = float((v - fd).abs().max())
    check(err < 1e-7, f"v = J(q) qd = the central difference of grip(q) along qd, both arms, {n} random poses (max {err:.1e} m/s)")
    qm = torch.stack([C.mirror_q(q[:, 1]), C.mirror_q(q[:, 0])], 1)
    qdm = torch.stack([C.mirror_q(qd[:, 1]), C.mirror_q(qd[:, 0])], 1)
    vm = C.grip_velocity(qm, qdm)
    refl = torch.tensor([1.0, -1.0, 1.0], dtype=D)
    err = float((vm - v.flip(1) * refl).abs().max())
    check(err < 1e-9, f"the mirror: the mirrored motion moves the grip points as the original reflected in y, hands swapped (max {err:.1e})")
    check(float(C.grip_velocity(q, torch.zeros_like(qd)).abs().max()) == 0.0, "qd = 0 -> v = 0 in every pose (no cost for holding still)")
    z, zd = torch.zeros(1, 2, 7, dtype=D), torch.zeros(1, 2, 7, dtype=D)
    zd[0, 0, 3] = 0.5
    v1 = C.grip_velocity(z, zd)
    lever = 0.121 + 0.085 + 0.02 + C.R_GRIP                                     # elbow pitch -> elbow roll -> wrist pitch -> wrist yaw -> palm
    vn = float(v1[0, 0].norm())
    check(abs(vn - 0.5 * lever) < 1e-3 and float(v1[0, 1].norm()) == 0.0 and abs(float(v1[0, 0, 2])) > 0.99 * vn,
          f"the worked number: an elbow at 0.5 rad/s with the forearm horizontal -> |v| = 0.5 x {lever:.3f} = {vn:.4f} m/s, vertical "
          f"({[round(float(x), 4) for x in v1[0, 0]]}; the 1.1 cm z offset of the elbow roll joint adds the small x part)")
    c = C.still_cost(v1)
    check(close(c, vn ** 2, 1e-12) and abs(float(C.W_STILL * c) - 0.30) < 2e-3,
          f"still_cost = sum_h |v_h|^2 = {float(c):.4f} m^2/s^2 -> {C.W_STILL:g} x {float(c):.4f} = {float(C.W_STILL * c):.3f} per second")
    # the decision's numbers: a vertical sway e(t) = d + a sin(w t) of the carry1 box (a 15 mm, the stride frequency 1.43 Hz) around a sag d.
    # The hold kernel is CONVEX beyond sigma / sqrt(2) = 2.1 cm, so there the sway RAISES its mean income (Jensen); the velocity cost is
    # the same wherever the hand sits.
    # the cost reads the WINDOW speed (g(q_t) - g(q_{t-4})) / (4 dt), not J qd (carry2_core.STILL_WINDOW: the Isaac wrist chatter is in qd)
    dt, K = 0.02, C.STILL_WINDOW
    q0 = torch.stack([rand_q(n, sd, g) for sd in C.SIDES], 1)
    qd0 = 0.5 * torch.randn(n, 2, 7, generator=g, dtype=D)
    vw = C.window_velocity(C.grip_points(q0 + K * dt * qd0), C.grip_points(q0), dt)
    vj = C.grip_velocity(q0 + 0.5 * K * dt * qd0, qd0)
    rel = float(((vw - vj).norm(dim=-1) / vj.norm(dim=-1).clamp(min=1e-3)).median())
    check(rel < 0.01, f"a constant-rate motion (qd ~ 0.5 rad/s): the {K}-step window speed = J qd at the window's middle (median relative "
                      f"gap {rel:.1e}, the chord vs the arc)")
    gain = math.sin(math.pi * 1.43 * K * dt) / (math.pi * 1.43 * K * dt)
    tt = torch.arange(2000, dtype=D) * dt
    gs = torch.zeros(2000, 1, 2, 3, dtype=D)
    gs[:, 0, 0, 2] = 0.015 * torch.sin(2 * math.pi * 1.43 * tt)
    vs = C.window_velocity(gs[K:], gs[:-K], dt)[:, 0, 0, 2]
    got = float(vs.abs().max() / (2 * math.pi * 1.43 * 0.015))
    check(abs(got - gain) < 2e-3 and abs(gain - 0.979) < 1e-3,
          f"a 15 mm sway at 1.43 Hz passes the window with the gain {got:.4f} (sin(pi f K dt) / (pi f K dt) = {gain:.4f})")
    ch = q0.unsqueeze(0).repeat(12, 1, 1, 1)
    ch[:, :, :, 4:] += 0.05 * torch.tensor([(-1.0) ** t for t in range(12)], dtype=D)[:, None, None, None]   # wrist group +-0.05 rad
    gch = C.grip_points(ch)
    vch = float(C.window_velocity(gch[K:], gch[:-K], dt).abs().max())
    vjc = float(C.grip_velocity(ch[1], (ch[1] - ch[0]) / dt).norm(dim=-1).max())
    check(vch == 0.0 and vjc > 0.5, f"a chatter that alternates every policy step (wrist group +-0.05 rad): window speed {vch:.1e} m/s, "
                                    f"one-step J qd up to {vjc:.2f} m/s")
    G = torch.randn(10, 3, 2, 3, generator=g, dtype=D)
    ring = C.GripRing(G[0])
    seen = []
    for t in range(1, 10):
        want = G[max(t - K, 0)].clone()
        if 6 < t and t - K < 6:                                                  # env 1 restarted its window at t = 6 (a reset)
            want[1] = G[6, 1]
        seen.append(torch.equal(ring.oldest(), want))                          # read before the push, as carry2_still / carry2_count do
        ring.push(G[t], torch.tensor([False, t == 6, False]))
    check(all(seen) and len(seen) == 9,
          f"GripRing: oldest() = the grip {K} steps back (the first {K} reads = the fill); an env reset at step 6 reads its new grip for the "
          f"next {K} steps (speed ~ 0, never a jump across the reset), the other envs untouched")
    amp, f, n = 0.015, 1.43, 4000
    ph = torch.sin(2 * math.pi * torch.arange(n, dtype=D) / n)
    rate = C.W_STILL * 0.5 * (2 * math.pi * f * amp * gain) ** 2                # per hand per second: w_v x mean |v|^2 (the window's gain)
    delta = {}
    for d in (0.0, 0.01, 0.03, 0.05):                                            # w_hold 2 x (1 / 2 hands) x (mean kernel with sway - without)
        delta[d] = float(2.0 * 0.5 * (C.hold_kernel(d + amp * ph).mean() - C.hold_kernel(torch.tensor(d, dtype=D))))
    check(delta[0.0] < 0 and delta[0.01] < 0 and delta[0.03] > 0 and delta[0.05] > 0 and all(rate - x > 0.04 for x in delta.values()),
          f"(the decision's numbers) a {amp * 1e3:.0f} mm sway at {f} Hz changes the hold income per hand by "
          f"{', '.join(f'{x:+.3f}/s at a {d * 100:g} cm sag' for d, x in delta.items())} (the kernel PAYS for swaying from 3 cm on); "
          f"carry2_still costs {rate:.3f}/s at any sag, so the net (cost minus that income) stays >= 0.04/s everywhere")


# ── 12 ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def synthetic_ckpt(H=32, seed=12):
    g = torch.Generator().manual_seed(seed)
    mk = lambda *s: torch.randn(*s, generator=g)  # noqa: E731

    def net(w_in, out):
        return {"mlp.0.weight": mk(H, w_in), "mlp.0.bias": mk(H), "mlp.2.weight": mk(H, H), "mlp.2.bias": mk(H), "mlp.4.weight": mk(H, H),
                "mlp.4.bias": mk(H), "mlp.6.weight": mk(out, H), "mlp.6.bias": mk(out)}
    actor, critic = net(450, 27), net(120, 1)
    params = [mk(27)] + list(actor.values()) + list(critic.values())          # rsl_rl order: std, actor layers, critic layers
    state = {i: {"step": torch.tensor(1000.0), "exp_avg": mk(*p.shape), "exp_avg_sq": mk(*p.shape).abs()} for i, p in enumerate(params)}
    return {"actor_state_dict": actor, "critic_state_dict": critic, "iter": 204944, "infos": {"adr": {"w": {"stick": 0.2101}}},
            "optimizer_state_dict": {"state": state, "param_groups": [{"lr": 1e-4, "params": list(range(len(params)))}]}}


def t12_surgery(real: bool):
    print("12. the surgery")
    ck = synthetic_ckpt()
    pad = S.pad_checkpoint(ck)
    res = S.check(ck, pad)
    a, c = res["actor_state_dict"], res["critic_state_dict"]
    check(a["width"] == [450, 480] and c["width"] == [120, 130] and a["gap_f64"] < 1e-10 and c["gap_f64"] < 1e-10 and a["gap_f32"] < 1e-4,
          f"synthetic parent (hidden 32): actor 450 -> 480, critic 120 -> 130 with random values in the new inputs; gaps f64 "
          f"{a['gap_f64']:.1e} / {c['gap_f64']:.1e} (the matmul's summation order only), f32 {a['gap_f32']:.1e}")
    bad = {k: v for k, v in pad.items()}
    bad["actor_state_dict"] = dict(pad["actor_state_dict"])
    W = bad["actor_state_dict"]["mlp.0.weight"].clone()
    W[0, 470] = 1e-3
    bad["actor_state_dict"]["mlp.0.weight"] = W
    try:
        S.check(ck, bad)
        caught = False
    except AssertionError:
        caught = True
    check(caught, "a non-zero new column is caught by the check")
    if real:
        p = AIL / "milestone_checkpoints/s10_t90_2026-12-19/model_204944.pt"
        ckr = torch.load(p, map_location="cpu", weights_only=False)
        rr = S.check(ckr, S.pad_checkpoint(ckr))
        check(rr["actor_state_dict"]["gap_f64"] < 1e-9, f"the REAL parent: {rr}")
    else:
        print("      (the real parent s10_t90 not loaded: run with --real)")


# ── 13 ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def t13_bookkeeping():
    print("13. bookkeeping")
    src = (MDP / "carry2.py").read_text()
    tree = ast.parse(src)
    kinds = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "setdefault" and node.args and isinstance(node.args[0], ast.Constant):
            try:
                kinds[node.args[0].value] = ast.literal_eval(node.args[1])
            except ValueError:
                pass
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "HOLD_TERMS" for t in node.targets):
            hold_terms = ast.literal_eval(node.value)
    check(set(hold_terms) == {"carry2_hold_x", "carry2_hold_out", "carry2_hold_z"} and all(kinds.get(t) == ("pair", None) for t in hold_terms),
          f"carry2.py registers {hold_terms} as (left, right) pairs: {kinds}")
    check(tuple(n for n, _ in S.NEW_ACTOR_TERMS) == tuple(hold_terms), "the surgery's actor columns are the hold terms in the gene's order")
    cfg = CFG.read_text()
    pos = {t: cfg.find(f"Cr.{t} = ") for t in ("carry_payload_mass", "carry_payload_offset", "carry2_hold_x", "carry2_hold_out", "carry2_hold_z")}
    order = sorted((p, t) for t, p in pos.items() if p >= 0)
    order = [t for _, t in order]
    check(tuple(order) == tuple(n for n, _ in S.NEW_CRITIC_TERMS), f"the gene appends the critic terms in the source order {order} = the surgery's NEW_CRITIC_TERMS")
    pos = [cfg.find(f"P.{t} = ") for t in hold_terms]
    check(all(p >= 0 for p in pos) and pos == sorted(pos), f"the gene appends the policy terms {list(hold_terms)} in this order (source positions {pos})")
    # Isaac Lab's _reset_idx runs curriculum.compute BEFORE the reset events: the curriculum term creates env.adr at the first reset, so
    # it must be the hold version (mdp/adr.py adr_gate -> get_adr -> AdrState(**settings) would fail on w_cap / hold)
    check("cfg.curriculum.adr.func = C2M.adr_gate_hold" in cfg and "def adr_gate_hold(" in src and "get_adr_hold(env, event_term_name)" in src,
          "the gene swaps curriculum.adr to carry2.adr_gate_hold, which creates AdrStateHold before mdp/adr.py adr_gate runs")
    import inspect as _insp
    sig = list(_insp.signature(A.AdrState.__init__).parameters)
    check("w_cap" not in sig and "hold" not in sig and "kw" not in sig and "kwargs" not in sig,
          f"(why) the plain AdrState takes no w_cap / hold keywords: {sig[-6:]}")
    # the levers: the env cfg's P0 (names from the core) = the lineage check's literal P0; every job's levers are known and in range
    import re as _re

    def _assign(path, name, env):
        for node in ast.parse(Path(path).read_text()).body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == name for t in node.targets):
                return eval(compile(ast.Expression(node.value), str(path), "eval"), env)   # noqa: S307 -- our own source
        raise KeyError(name)
    p0 = _assign(CFG, "P0", {"C2": C, "dict": dict})
    rng = _assign(CFG, "RANGE", {"C2": C, "dict": dict})
    qdir = AIL / "scripts/queue/carry2"
    p0_lin = _assign(qdir / "lineage_check_carry2.py", "P0", {"dict": dict})
    check(set(p0) == set(rng) and all(close(p0[k], p0_lin.get(k, float("nan"))) for k in p0) and set(p0_lin) == set(p0),
          f"carry2_env_cfg.P0 == lineage_check_carry2.P0 ({len(p0)} levers; hold_tol {p0['hold_tol']}, w_still {p0['w_still']})")
    jobs = sorted(qdir.glob("carry2_*.job"))
    rows = {}
    for j in jobs:
        txt = j.read_text()
        m = _re.search(r"CARRY2_OPTIONS='(.*?)'", txt)
        kv = {k: float(v) for k, v in _re.findall(r"(\w+)=(-?[0-9.]+)", m.group(1) if m else "")}
        rows[j.stem] = kv
        okj = set(kv) <= set(p0) and all(rng[k][0] <= v <= rng[k][1] for k, v in kv.items()) and "# HYPOTHESIS:" in txt \
            and "# TESTABLE LEVER (6b):" in txt and f"JOB_NAME={j.stem}\n" in txt
        check(okj, f"{j.name}: levers {kv or 'P0'} known and in range; HYPOTHESIS + TESTABLE LEVER lines; JOB_NAME")
    want = {"carry2_ctrl": {}, "carry2_ctrl_s2": {}, "carry2_hold0": {"w_hold": 0.0}, "carry2_nofeat": {"feat_on": 0.0},
            "carry2_nogate": {"gate_on": 0.0}, "carry2_gate3": {"hold_tol": 0.03}, "carry2_still0": {"w_still": 0.0}}
    check(rows == want, f"the wave's 7 rows and their single levers: {rows}")
    exported = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in n.targets))
    check("cfg.rewards.carry2_still = RewTerm(func=C2M.carry2_still, weight=-lv[\"w_still\"])" in cfg and "def carry2_still(" in src
          and "carry2_still" in exported, "the gene adds carry2_still as a COST (weight -w_still); carry2.py defines and exports it")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="also pad the real parent checkpoint in memory (reads 30 MB, writes nothing)")
    args = ap.parse_args()
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    t1_urdf()
    t2_fk()
    t3_mirror()
    t4_statics()
    t5_clearance()
    B = t6_bank()
    t7_bank_family()
    t8_hold(B)
    t9_load(B)
    t10_adr()
    t11_holdlog()
    t12_surgery(args.real)
    t13_bookkeeping()
    t14_still()
    print("\nALL PASS" if not FAILS else f"\n{len(FAILS)} FAIL:\n  " + "\n  ".join(FAILS))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
