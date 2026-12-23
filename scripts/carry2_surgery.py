"""carry2 (2026-12-23, run once: milestones/carry2_s10_t90_pad480_2026-12-23): the warm-start surgery for the carry2 walk -- the parent s10_t90's checkpoint with ZERO
first-layer columns appended for the new inputs, written as a transplant milestone the queue can resume (JOB_VALIDITY 8: a width change
needs a pre-made padded parent; train.py's _safe_resume loads strict). The method and the proof are scripts/gp_surgery.py's (gp1, 12-22).

    python -I scripts/carry2_surgery.py --check-only        # pad in memory, print the proof, write nothing
    python -I scripts/carry2_surgery.py                     # s10_t90 -> milestone_checkpoints/carry2_s10_t90_pad480_2026-12-23

THE LAYOUT (mdp/carry2.py, robots/h1_2/carry2_env_cfg.py): the parent's policy group = 5 history frames, term-major, velocity_commands LAST
(columns 435..449). carry2 keeps every parent term and appends three (left, right) pairs -- carry2_hold_x, carry2_hold_out, carry2_hold_z,
2 per frame x 5 frames each -- after them: 450 -> 480 (columns 450..459, 460..469, 470..479). The critic (no history) appends
carry_payload_mass (2), carry_payload_offset (2), carry2_hold_x / out / z (2 each): 120 -> 130 (columns 120..129).

THE SURGERY. actor mlp.0.weight (512, 450) -> (512, 480) with the 30 new columns 0; critic mlp.0.weight (512, 120) -> (512, 130) with 10
new columns 0; every other tensor, the iteration (204944), the ADR state (infos: the stick group; the new load group starts at its init)
and the optimizer's step counts untouched. Adam's moments of the two widened layers: exp_avg 0 in the new columns, exp_avg_sq = the row's
mean over the COMMAND columns (the hold inputs, like the command, are constant over long stretches of an episode: their first steps are
scaled like the command weights', not the 3x sign step of a zero second moment). No observation normaliser exists (agent.yaml
obs_normalization false): nothing else has the input width.

THE PROOF (printed, and written to surgery.json): for random inputs with RANDOM values in the new columns, max |a_parent(x) -
a_padded(x, new)| in float64 (0 up to rounding) and float32, the same for the critic's value; every other tensor bit-identical.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
AIL = os.path.abspath(os.path.join(HERE, "..", "..", "aspired-isaac-lab"))
PARENT_DIR = os.path.join(AIL, "milestone_checkpoints", "s10_t90_2026-12-19")
PARENT_MD5 = "8d7566453655bf57ed8c5f039d6bc9b7"          # model_204944.pt (read 2026-12-23)
OUT_DIR = os.path.join(AIL, "milestone_checkpoints", "carry2_s10_t90_pad480_2026-12-23")

FIRST = "mlp.0.weight"
LAYERS = ("mlp.0", "mlp.2", "mlp.4", "mlp.6")       # rsl_rl MLPModel: Linear, ELU, Linear, ELU, Linear, ELU, Linear (agent.yaml: elu)
ACTOR = dict(width=450, new=30, cmd_cols=list(range(435, 450)), opt_index=1)     # 5 frames x 90; velocity_commands = 435..449
CRITIC = dict(width=120, new=10, cmd_cols=[117, 118, 119], opt_index=9)          # no history; velocity_commands = 117..119
NEW_ACTOR_TERMS = (("carry2_hold_x", 2), ("carry2_hold_out", 2), ("carry2_hold_z", 2))          # x 5 frames each
NEW_CRITIC_TERMS = (("carry_payload_mass", 2), ("carry_payload_offset", 2), ("carry2_hold_x", 2), ("carry2_hold_out", 2), ("carry2_hold_z", 2))
assert ACTOR["new"] == 5 * sum(w for _, w in NEW_ACTOR_TERMS) and CRITIC["new"] == sum(w for _, w in NEW_CRITIC_TERMS)


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def mlp_forward(sd: dict, x: torch.Tensor) -> torch.Tensor:
    """the rsl_rl MLPModel's deterministic output from its state dict (no normaliser): ELU between the four Linear layers"""
    h = x
    for i, name in enumerate(LAYERS):
        h = F.linear(h, sd[f"{name}.weight"].to(x.dtype), sd[f"{name}.bias"].to(x.dtype))
        if i < len(LAYERS) - 1:
            h = F.elu(h)
    return h


def pad_layer(W: torch.Tensor, new: int) -> torch.Tensor:
    return torch.cat([W, torch.zeros(W.shape[0], new, dtype=W.dtype, device=W.device)], dim=1)


def pad_checkpoint(ckpt: dict, actor: dict = ACTOR, critic: dict = CRITIC) -> dict:
    """a copy of the rsl_rl checkpoint with the zero columns appended (module doc)"""
    out = {k: v for k, v in ckpt.items()}
    opt = copy.deepcopy(ckpt["optimizer_state_dict"])
    for key, spec in (("actor_state_dict", actor), ("critic_state_dict", critic)):
        sd = {k: v.clone() for k, v in ckpt[key].items()}
        W = sd[FIRST]
        assert tuple(W.shape[1:]) == (spec["width"],), f"[carry2 surgery] {key} {FIRST} {tuple(W.shape)} is not width {spec['width']}"
        assert not any("normalizer" in k for k in sd), f"[carry2 surgery] {key} carries an observation normaliser: widen it too"
        sd[FIRST] = pad_layer(W, spec["new"])
        out[key] = sd
        st = opt["state"].get(spec["opt_index"])
        assert st is not None and tuple(st["exp_avg"].shape) == tuple(W.shape), \
            f"[carry2 surgery] optimizer slot {spec['opt_index']} is not {key}'s {FIRST} {tuple(W.shape)}"
        st["exp_avg"] = pad_layer(st["exp_avg"], spec["new"])
        v = st["exp_avg_sq"]
        row = v[:, spec["cmd_cols"]].mean(dim=1, keepdim=True)
        st["exp_avg_sq"] = torch.cat([v, row.expand(-1, spec["new"]).clone()], dim=1)
    out["optimizer_state_dict"] = opt
    return out


@torch.no_grad()
def max_gap(sd_par: dict, sd_pad: dict, width: int, new: int, n: int = 512, seed: int = 0, dtype=torch.float64, scale: float = 1.0) -> float:
    """max |f_parent(x) - f_padded(x, z)| over n random x ~ N(0, scale^2) and RANDOM z in the new columns ~ N(0, 1)"""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, width, generator=g, dtype=torch.float64) * scale
    z = torch.randn(n, new, generator=g, dtype=torch.float64)
    a = mlp_forward(sd_par, x.to(dtype))
    b = mlp_forward(sd_pad, torch.cat([x, z], dim=1).to(dtype))
    return float((a - b).abs().max())


def check(parent: dict, padded: dict, actor: dict = ACTOR, critic: dict = CRITIC) -> dict:
    """every non-widened tensor bit-identical, the widened layers identical in their old columns and 0 in the new, the gaps"""
    res = {}
    for key, spec in (("actor_state_dict", actor), ("critic_state_dict", critic)):
        p, q = parent[key], padded[key]
        assert set(p) == set(q), f"[carry2 surgery] {key} keys differ"
        for k in p:
            if k == FIRST:
                assert torch.equal(q[k][:, :spec["width"]], p[k]) and bool((q[k][:, spec["width"]:] == 0).all()), f"[carry2 surgery] {key} {k}"
            else:
                assert torch.equal(p[k], q[k]), f"[carry2 surgery] {key} {k} changed"
        res[key] = {"width": [spec["width"], spec["width"] + spec["new"]],
                    "gap_f64": max_gap(p, q, spec["width"], spec["new"]),
                    "gap_f32": max_gap(p, q, spec["width"], spec["new"], dtype=torch.float32),
                    "gap_f64_wide_inputs": max_gap(p, q, spec["width"], spec["new"], scale=3.0)}
    assert padded["iter"] == parent["iter"], "[carry2 surgery] iteration changed"
    assert repr(padded.get("infos")) == repr(parent.get("infos")), "[carry2 surgery] infos (the ADR state) changed"
    po, qo = parent["optimizer_state_dict"], padded["optimizer_state_dict"]
    assert po["param_groups"] == qo["param_groups"], "[carry2 surgery] optimizer param groups changed"
    for i, s in po["state"].items():
        t = qo["state"][i]
        assert float(s["step"]) == float(t["step"]), f"[carry2 surgery] optimizer step {i}"
        if i not in (actor["opt_index"], critic["opt_index"]):
            assert torch.equal(s["exp_avg"], t["exp_avg"]) and torch.equal(s["exp_avg_sq"], t["exp_avg_sq"]), f"[carry2 surgery] slot {i} changed"
        else:
            spec = actor if i == actor["opt_index"] else critic
            w = spec["width"]
            assert torch.equal(t["exp_avg"][:, :w], s["exp_avg"]) and bool((t["exp_avg"][:, w:] == 0).all()), f"[carry2 surgery] slot {i} exp_avg"
            row = s["exp_avg_sq"][:, spec["cmd_cols"]].mean(dim=1, keepdim=True)
            assert torch.equal(t["exp_avg_sq"][:, :w], s["exp_avg_sq"]) and torch.equal(t["exp_avg_sq"][:, w:], row.expand(-1, spec["new"])), \
                f"[carry2 surgery] slot {i} exp_avg_sq"
    res["iter"] = int(padded["iter"])
    res["optimizer_steps"] = {"actor": float(qo["state"][actor["opt_index"]]["step"]), "critic": float(qo["state"][critic["opt_index"]]["step"])}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", default=PARENT_DIR, help="the parent milestone dir (one model_*.pt)")
    ap.add_argument("--out", default=OUT_DIR, help="the transplant milestone dir to write")
    ap.add_argument("--check-only", action="store_true", help="pad in memory and print the proof; write nothing")
    a = ap.parse_args()
    cks = sorted(f for f in os.listdir(a.parent) if f.startswith("model_") and f.endswith(".pt"))
    assert len(cks) == 1, f"[carry2 surgery] {a.parent}: expected one model_*.pt, got {cks}"
    src = os.path.join(a.parent, cks[0])
    got = md5(src)
    assert a.parent != PARENT_DIR or got == PARENT_MD5, f"[carry2 surgery] {src} md5 {got} != the parent's {PARENT_MD5}"
    parent = torch.load(src, map_location="cpu", weights_only=False)
    padded = pad_checkpoint(parent)
    res = check(parent, padded)
    res.update(parent_checkpoint=os.path.relpath(src, AIL), parent_md5=got)
    print(json.dumps(res, indent=1))
    if a.check_only:
        return
    assert not os.path.exists(a.out) or not os.listdir(a.out), f"[carry2 surgery] {a.out} exists and is not empty: not overwritten"
    os.makedirs(a.out, exist_ok=True)
    dst = os.path.join(a.out, cks[0])
    torch.save(padded, dst)
    res["padded_md5"] = md5(dst)
    reloaded = torch.load(dst, map_location="cpu", weights_only=False)
    res["reload_check"] = check(parent, reloaded)
    shutil.copy(os.path.join(a.parent, "overrides.json"), os.path.join(a.out, "parent_overrides.json"))
    with open(os.path.join(a.out, "surgery.json"), "w") as f:
        json.dump({"what": "carry2 transplant (scaffold 2026-12-23): the parent with zero first-layer columns for the hold inputs (scripts/carry2_surgery.py)",
                   "actor": ACTOR, "critic": CRITIC, "new_actor_terms": NEW_ACTOR_TERMS, "new_critic_terms": NEW_CRITIC_TERMS, **res}, f, indent=1)
    slug = os.path.basename(os.path.normpath(a.out))
    with open(os.path.join(a.out, "MILESTONE.md"), "w") as f:
        f.write(f"# Milestone: {slug}\n\n"
                f"TRANSPLANT (not a training result), written by unitree_rl_lab-ik scripts/carry2_surgery.py on 2026-12-23.\n"
                f"Parent: {os.path.basename(os.path.normpath(a.parent))}/{cks[0]} (md5 {res['parent_md5']}), iteration {res['iter']}.\n"
                f"Change: actor first layer 450 -> 480 inputs (carry2_hold_x / out / z, 2 per frame x 5 frames each), critic first layer\n"
                f"120 -> 130 inputs (carry_payload_mass, carry_payload_offset, carry2_hold_x / out / z), the new columns ZERO; Adam exp_avg 0\n"
                f"and exp_avg_sq = the row's mean over the command columns in the new columns; everything else bit-identical (surgery.json).\n"
                f"Proof: for 512 random parent inputs with RANDOM values in the new columns, max |a_parent - a_padded| = "
                f"{res['actor_state_dict']['gap_f64']:.3g} (float64) / {res['actor_state_dict']['gap_f32']:.3g} (float32); critic value gap "
                f"{res['critic_state_dict']['gap_f64']:.3g} / {res['critic_state_dict']['gap_f32']:.3g}.\n"
                f"Use: WARMSTART=milestones/{slug} with the carry2 gene (study_carry2) on TASK Unitree-H1_2-LM7U. Without the gene the widths\n"
                f"do not match.\nmd5 {res['padded_md5']}\n")
    print(f"[carry2 surgery] wrote {dst} (md5 {res['padded_md5']}) + surgery.json + MILESTONE.md + parent_overrides.json")


if __name__ == "__main__":
    main()
