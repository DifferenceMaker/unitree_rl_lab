"""Observation-history tests without the simulator (2026-12-07): robots/h1_2/s8_hist_env_cfg.py, utils/history_warmstart.py,
mdp/symmetry.py (history-aware mirror), and -- with --arp -- the MovementModule stacker (Aspired_Robot_Project policy_contract.py).
Isaac Lab's REAL CircularBuffer is loaded by path (utils/buffers/circular_buffer.py; the isaaclab package itself needs the app) and
driven the way ObservationManager drives it: compute_group (observation_manager.py:408-433) appends the processed frame when
update_history and returns buffer.reshape(num_envs, -1) per term, concatenated in term order; reset (:301-309) calls
CircularBuffer.reset(env_ids); ManagerBasedRLEnv.step resets BEFORE it computes the step's observation (:221 -> :238).
  1. layout + reset: the stacked vector is term-major, oldest frame first; right after a reset the buffer holds zeros, the reset env's
     next observation (the first append) holds H copies of its first frame; history_index() picks the newest frame / each slot's term.
  2. warm start on the REAL parent (s7_t27_a_2026-12-02 model_188948.pt): rsl_rl MLPModel actors at 90 and 450 inputs; the expanded
     actor's action = the parent's on the newest frame for random observations and random older frames (max |da| < 1e-5); rsl_rl's
     own PPO.load accepts the expanded checkpoint (actor, critic, Adam state) and an Adam step runs; Adam m = 0 / v = tile at the
     older columns; maybe_load_with_history end to end on a stub env + runner (and a no-op without history).
  3. an EMPIRICAL NORMALISER (the parent has none: obs_normalization false): a synthetic normalised parent, the same equality, every
     slot's mean / var / std = its own term component's, no zero std.
  4. the mirror map with history: each term block = the one-frame map repeated per frame, an involution, mirror(stack) = stack(mirror).
  5. (--arp) deploy parity: the MovementModule's TermHistory and its full build_obs (a 5-frame s8 deploy.yaml) against the
     CircularBuffer harness, frame by frame through resets: identical bits.
Usage: python -I scripts/test_obs_history.py [--ckpt <model.pt>] [--arp <Aspired_Robot_Project>] [--deploy-yaml <hist deploy.yaml>]
       -> "ALL PASS"
"""
import argparse
import copy
import importlib.util
import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "source/unitree_rl_lab/unitree_rl_lab"
ISAACLAB = Path.home() / "Projects/robot_projects/repos/IsaacLab/source/isaaclab/isaaclab"
PARENT = Path.home() / "Projects/robot_projects/repos/aspired-isaac-lab/milestone_checkpoints/s7_t27_a_2026-12-02"
S8_TERMS = ["base_ang_vel", "projected_gravity", "joint_pos_rel", "joint_vel_rel", "last_action", "velocity_commands"]
S8_FRAME = [3, 3, 27, 27, 27, 3]
FAILS = []


def check(c, msg):
    print(("  ok  " if c else "  FAIL ") + msg)
    if not c:
        FAILS.append(msg)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


class IsaacHistoryHarness:
    """ObservationManager's history lines around the REAL CircularBuffer, one buffer per term"""

    def __init__(self, CB, frame_dims, H, num_envs):
        self.bufs = [CB(max_len=H, batch_size=num_envs, device="cpu") for _ in frame_dims]
        self.n = num_envs

    def reset(self, env_ids):                                   # ObservationManager.reset -> CircularBuffer.reset(batch_ids)
        for b in self.bufs:
            b.reset(batch_ids=env_ids)

    def compute(self, frames, update_history=True):             # compute_group: append, then buffer.reshape(num_envs, -1), concat
        out = []
        for b, f in zip(self.bufs, frames):
            if update_history:
                b.append(f)
            out.append(b.buffer.reshape(self.n, -1))
        return torch.cat(out, dim=-1)


def section1(CB, HW):
    print("1. layout + reset (Isaac Lab's CircularBuffer)")
    H, N, T = 5, 4, 12
    g = torch.Generator().manual_seed(1)
    seq = [[torch.randn(N, d, generator=g) for d in S8_FRAME] for _ in range(T)]
    hz = IsaacHistoryHarness(CB, S8_FRAME, H, N)
    reset_at = {6: [1, 3]}
    since = [0] * N                                              # step index of each env's first frame after its last reset
    ok_layout = ok_first = True
    for t in range(T):
        if t in reset_at:
            ids = reset_at[t]
            hz.reset(ids)
            raw = hz.bufs[0]._buffer
            check(bool((raw[:, ids] == 0).all()) and bool((hz.bufs[0]._num_pushes[ids] == 0).all()),
                  f"t={t}: CircularBuffer.reset zeroes envs {ids} and their push count (circular_buffer.py:106-110)")
            for i in ids:
                since[i] = t
        x = hz.compute(seq[t])
        for e in range(N):                                       # expected: per term, frames max(since, t-H+1)..t, oldest first, padded
            exp = []                                             # at the front with the env's first frame after its reset
            for k in range(len(S8_FRAME)):
                fr = [seq[max(since[e], s)][k][e] for s in range(t - H + 1, t + 1)]
                exp.append(torch.cat(fr))
            ok_layout &= torch.equal(x[e], torch.cat(exp))
        for i in reset_at.get(t, []):
            blk = x[i, :3 * H].reshape(H, 3)
            ok_first &= torch.equal(blk, seq[t][0][i].expand(H, 3))
    check(ok_layout, f"{T} steps x {N} envs, a reset of envs 1, 3 at t = 6: [term_1 t-4..t][term_2 t-4..t].. oldest first, every "
                     f"element equal")
    check(x.shape[1] == 450, "width 90 x 5 = 450")
    check(ok_first, "the reset envs' first observation after the reset = 5 copies of their first frame (circular_buffer.py:136-139)")
    newest, src = HW.history_index(S8_FRAME, [H] * 6)
    cur = torch.cat(seq[T - 1], dim=-1)
    check(torch.equal(x[:, newest], cur), "history_index newest = the current frame, column for column")
    check(src.numel() == 450 and torch.equal(src[newest], torch.arange(90)), "history_index src: each slot -> its term component")


def make_actor(D, norm=False, hidden=(512, 256, 128)):
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    obs = TensorDict({"policy": torch.zeros(2, D)}, batch_size=[2])
    return MLPModel(obs, {"actor": ["policy"]}, "actor", 27, list(hidden), "elu", norm,
                    {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"})


def make_critic(D=120, hidden=(512, 256, 128)):
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    obs = TensorDict({"critic": torch.zeros(2, D)}, batch_size=[2])
    return MLPModel(obs, {"critic": ["critic"]}, "critic", 1, list(hidden), "elu", False, None)


def act(actor, x):
    from tensordict import TensorDict

    with torch.no_grad():
        return actor(TensorDict({"policy": x}, batch_size=[x.shape[0]]))


# training-scale spread of one frame, per column (the policy's processed inputs: gyro x 0.2, gravity, joint pos rel, joint vel x 0.05,
# last action, command): N(0, 1) x this. The older frames get the same law, drawn independently.
OBS_SCALE = torch.tensor([0.2] * 3 + [0.3] * 3 + [0.3] * 27 + [0.5] * 27 + [1.0] * 27 + [0.4] * 3)


def gap_public(par, exp, HW, n=512, seed=3, scale=None):
    """through rsl_rl's own MLPModel.forward (TensorDict, normaliser, the distribution's deterministic output), in float32"""
    newest, src = HW.history_index(S8_FRAME, [5] * 6)
    cs = OBS_SCALE if scale is None else torch.full((90,), float(scale))
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 90, generator=g) * cs
    xs = torch.randn(n, 450, generator=g) * cs[src]
    xs[:, newest] = x
    xs2 = torch.randn(n, 450, generator=g) * cs[src]             # other older frames, the same newest frame
    xs2[:, newest] = x
    a_par, a1, a2 = act(par, x), act(exp, xs), act(exp, xs2)
    return float((a_par - a1).abs().max()), float((a1 - a2).abs().max()), float(a_par.abs().max())


def section2(HW, ckpt_path):
    print(f"2. warm start on the parent checkpoint {ckpt_path}")
    from rsl_rl.algorithms import PPO

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    check(tuple(ck["actor_state_dict"]["mlp.0.weight"].shape) == (512, 90) and "obs_normalizer._mean" not in ck["actor_state_dict"],
          "the parent's actor reads 90 inputs, no empirical normaliser (agent.yaml obs_normalization: false)")
    par, ex, critic = make_actor(90), make_actor(450), make_critic(120)
    par.load_state_dict(ck["actor_state_dict"], strict=True)
    par.eval()
    pnames = [n for n, _ in ex.named_parameters()]
    E = HW.expand_checkpoint(ck, S8_FRAME, [5] * 6, opt_index=pnames.index("mlp.0.weight"))
    # rsl_rl's own PPO.load on a stub holding the expanded actor, the critic and an Adam over chain(actor, critic) as PPO builds it
    alg = SimpleNamespace(actor=ex, critic=critic, rnd=None,
                          optimizer=torch.optim.Adam(itertools.chain(ex.parameters(), critic.parameters()), lr=1e-3))
    it = PPO.load(alg, E, None, True)
    check(it is True, "rsl_rl PPO.load(expanded, strict=True): actor 450, critic 120 and the Adam state all load")
    ex.eval()
    g, g_older, amax = gap_public(par, ex, HW)
    check(g / max(1.0, amax) < 1e-6, f"float32, 512 random training-scale obs: max |parent(x) - expanded(stack, newest = x)| = {g:.2e} "
                                     f"at |a| up to {amax:.1f} (uncorrelated random inputs drive the parent far past its trained "
                                     f"|a|): {g / max(1.0, amax):.1e} of |a| (< 1e-6, float32 rounding)")
    check(g_older == 0.0, f"the older frames do not move the action at all (two random histories: max |da| = {g_older:.1e})")
    g64 = HW.max_action_gap(par, ex, S8_FRAME, [5] * 6, n=512, seed=4, col_scale=torch.full((90,), 2.0), dtype=torch.float64)
    g32w, _, aw = gap_public(par, ex, HW, scale=2.0)
    check(g64 < 1e-9, f"float64, 512 obs at N(0, 2) per column (|a| up to {aw:.0f}): max |da| = {g64:.1e} -- the expansion is exact; "
                      f"the float32 gap there is {g32w:.1e} = {g32w / aw:.1e} of |a|, the rounding of a 450- vs a 90-wide dot product")
    W, Wn = ck["actor_state_dict"]["mlp.0.weight"], E["actor_state_dict"]["mlp.0.weight"]
    newest, src = HW.history_index(S8_FRAME, [5] * 6)
    older = torch.ones(450, dtype=torch.bool)
    older[newest] = False
    check(torch.equal(Wn[:, newest], W) and bool((Wn[:, older] == 0).all()), "W': newest-frame columns = W bit for bit, 360 older = 0")
    st0, st1 = ck["optimizer_state_dict"]["state"][1], alg.optimizer.state_dict()["state"][1]
    check(torch.equal(st1["exp_avg"][:, newest], st0["exp_avg"]) and bool((st1["exp_avg"][:, older] == 0).all()),
          "Adam m of W': the parent's at the newest columns, 0 at the older ones")
    check(torch.equal(st1["exp_avg_sq"], st0["exp_avg_sq"][:, src]) and float(st1["step"]) == float(st0["step"]),
          f"Adam v of W' = the parent's tiled per term component; step count kept ({float(st0['step']):.0f})")
    same = all(torch.equal(alg.optimizer.state_dict()["state"][i]["exp_avg"], ck["optimizer_state_dict"]["state"][i]["exp_avg"])
               for i in ck["optimizer_state_dict"]["state"] if i != 1)
    check(same, "every other parameter's Adam state unchanged (16 of 17)")
    for p in itertools.chain(ex.parameters(), critic.parameters()):
        p.grad = torch.randn_like(p) * 1e-3
    alg.optimizer.step()
    check(all(torch.isfinite(p).all() for p in ex.parameters()), "an Adam step on the expanded state runs, parameters finite")

    # maybe_load_with_history end to end: a stub env (ObservationManager attributes) + a stub runner whose alg.load IS PPO.load
    def stub_env(H):
        cfgs = [SimpleNamespace(history_length=H, flatten_history_dim=True) for _ in S8_TERMS]
        om = SimpleNamespace(active_terms={"policy": S8_TERMS}, _group_obs_term_cfgs={"policy": cfgs},
                             group_obs_term_dim={"policy": [(d * max(1, H),) for d in S8_FRAME]})
        return SimpleNamespace(observation_manager=om)

    def stub_runner():
        a, c = make_actor(450), make_critic(120)
        al = SimpleNamespace(actor=a, critic=c, rnd=None,
                             optimizer=torch.optim.Adam(itertools.chain(a.parameters(), c.parameters()), lr=1e-3))
        al.load = lambda d, cfg, strict: PPO.load(al, d, cfg, strict)
        return SimpleNamespace(alg=al, device="cpu", current_learning_iteration=0)

    logs = []
    r = stub_runner()
    done = HW.maybe_load_with_history(stub_env(5), r, str(ckpt_path), log=lambda *a, **k: logs.append(a[0]))
    r.alg.actor.eval()
    g2, _, am2 = gap_public(par, r.alg.actor, HW)
    check(done and r.current_learning_iteration == ck["iter"] and g2 / max(1.0, am2) < 1e-6,
          f"maybe_load_with_history: loaded, iteration {r.current_learning_iteration}, float32 max |da| = {g2:.2e} at |a| {am2:.1f}")
    print("        " + (logs[0] if logs else "(no log line)"))
    r0 = stub_runner()
    w0 = r0.alg.actor.mlp[0].weight.clone()
    check(HW.maybe_load_with_history(stub_env(0), r0, str(ckpt_path)) is False and torch.equal(r0.alg.actor.mlp[0].weight, w0),
          "no history in the policy group: returns False and touches nothing (train.py then loads as before)")


def section3(HW):
    print("3. an empirical normaliser (synthetic parent)")
    torch.manual_seed(5)
    par, ex = make_actor(90, norm=True), make_actor(450, norm=True)
    nz = par.obs_normalizer
    nz._mean.copy_(torch.randn(1, 90) * 0.5)
    nz._var.copy_(torch.rand(1, 90) * 2.0 + 0.05)
    nz._std.copy_(nz._var.sqrt())
    nz.count.fill_(123456)
    ck = {"actor_state_dict": par.state_dict()}
    E = HW.expand_checkpoint(ck, S8_FRAME, [5] * 6, opt_index=None)
    ex.load_state_dict(E["actor_state_dict"], strict=True)
    par.eval()
    ex.eval()
    g, g_older, _ = gap_public(par, ex, HW)
    check(g < 1e-5, f"normalised parent vs expanded: max |da| = {g:.2e} (< 1e-5)")
    _newest, src = HW.history_index(S8_FRAME, [5] * 6)
    m, v, s = (E["actor_state_dict"][k] for k in HW.NORM_KEYS)
    check(torch.equal(m[0], nz._mean[0, src]) and torch.equal(v[0], nz._var[0, src]) and torch.equal(s[0], nz._std[0, src]),
          "every slot's mean / var / std = its own term component's (a tile of the parent's)")
    check(float(s.min()) > 0.0 and int(E["actor_state_dict"]["obs_normalizer.count"]) == 123456, f"no zero std (min {float(s.min()):.3f}); count kept")
    check(g_older == 0.0, "older frames still do not move the action through the normaliser")


def section4(sym, HW):
    print("4. the mirror map with history (mdp/symmetry.py)")
    # the H1-2 27-joint articulation order (breadth-first, = the parent's obs joint_ids [0, 1, 3, 4, 7, 8, 11, 12, ...])
    J = ["left_hip_yaw_joint", "right_hip_yaw_joint", "torso_joint", "left_hip_pitch_joint", "right_hip_pitch_joint",
         "left_shoulder_pitch_joint", "right_shoulder_pitch_joint", "left_hip_roll_joint", "right_hip_roll_joint",
         "left_shoulder_roll_joint", "right_shoulder_roll_joint", "left_knee_joint", "right_knee_joint", "left_shoulder_yaw_joint",
         "right_shoulder_yaw_joint", "left_ankle_pitch_joint", "right_ankle_pitch_joint", "left_elbow_pitch_joint",
         "right_elbow_pitch_joint", "left_ankle_roll_joint", "right_ankle_roll_joint", "left_elbow_roll_joint", "right_elbow_roll_joint",
         "left_wrist_pitch_joint", "right_wrist_pitch_joint", "left_wrist_yaw_joint", "right_wrist_yaw_joint"]
    obs_ids = [0, 1, 3, 4, 7, 8, 11, 12, 15, 16, 19, 20, 2, 5, 6, 9, 10, 13, 14, 17, 18, 21, 22, 23, 24, 25, 26]
    CRIT = ["base_lin_vel", "base_ang_vel", "projected_gravity", "joint_pos_rel", "joint_vel_rel", "joint_effort", "last_action",
            "velocity_commands"]
    CRIT_D = [3, 3, 3, 27, 27, 27, 27, 3]

    def env(H):
        asset = SimpleNamespace(joint_ids=obs_ids)
        pc = [SimpleNamespace(history_length=H, flatten_history_dim=True, params={"asset_cfg": asset} if n == "joint_pos_rel" else {})
              for n in S8_TERMS]
        cc = [SimpleNamespace(history_length=0, flatten_history_dim=True, params={}) for _ in CRIT]
        om = SimpleNamespace(active_terms={"policy": S8_TERMS, "critic": CRIT}, _group_obs_term_cfgs={"policy": pc, "critic": cc},
                             group_obs_term_dim={"policy": [(d * max(1, H),) for d in S8_FRAME], "critic": [(d,) for d in CRIT_D]})
        return SimpleNamespace(scene={"robot": SimpleNamespace(data=SimpleNamespace(joint_names=J))},
                               action_manager=SimpleNamespace(get_term=lambda n: SimpleNamespace(_joint_ids=list(range(27)))),
                               observation_manager=om, device="cpu")

    m1, m5 = sym._build(env(0)), sym._build(env(5))
    p1, s1 = m1["policy"]
    p5, s5 = m5["policy"]
    check(p1.numel() == 90 and p5.numel() == 450, "map widths 90 / 450")
    ok, o1, o5 = True, 0, 0
    for d in S8_FRAME:
        fp, fs = p1[o1:o1 + d] - o1, s1[o1:o1 + d]
        for f in range(5):
            ok &= torch.equal(p5[o5 + f * d:o5 + (f + 1) * d], fp + o5 + f * d) and torch.equal(s5[o5 + f * d:o5 + (f + 1) * d], fs)
        o1, o5 = o1 + d, o5 + 5 * d
    check(ok, "each term block = the one-frame (perm, sign) repeated for its 5 frames")
    check(torch.equal(p5[p5], torch.arange(450)) and torch.equal(s5 * s5[p5], torch.ones(450)), "an involution: mirror(mirror(x)) = x")
    frames = [torch.randn(3, 90) for _ in range(5)]              # 5 one-frame observations, oldest first
    stack = torch.zeros(3, 450)
    stack_m = torch.zeros(3, 450)
    o = 0
    for i, d in enumerate(S8_FRAME):
        a = sum(S8_FRAME[:i])
        for f in range(5):
            stack[:, o + f * d:o + (f + 1) * d] = frames[f][:, a:a + d]
            stack_m[:, o + f * d:o + (f + 1) * d] = (frames[f][:, p1] * s1)[:, a:a + d]
        o += 5 * d
    check(torch.equal(stack[:, p5] * s5, stack_m), "mirror(stack of 5 frames) = stack of the 5 mirrored frames")
    check(torch.equal(m1["critic"][0], m5["critic"][0]) and torch.equal(m1["action"][0], m5["action"][0]), "critic and action maps unchanged")


def section5(CB, arp, deploy_yaml):
    print(f"5. deploy parity: MovementModule stacker ({arp})")
    sys.path.insert(0, str(Path(arp) / "MovementModule" / "main"))
    import tempfile

    import yaml
    from balance_contract import DQ_SLICE, GYRO_SLICE, Q_SLICE, QUAT_SLICE
    from policy_contract import PolicyContract, TermHistory, _Loader

    # (a) the stacker class alone vs CircularBuffer: one env, H = 5, w = 27, resets at 0 / 9 / 10 / 23
    H, w, T = 5, 27, 40
    cb, th = CB(max_len=H, batch_size=1, device="cpu"), TermHistory(H, w)
    rng = np.random.default_rng(11)
    ok = True
    for t in range(T):
        if t in (0, 9, 10, 23):
            cb.reset(batch_ids=[0])
            th.reset()
        v = rng.normal(size=w).astype(np.float32)
        cb.append(torch.from_numpy(v)[None])
        ok &= np.array_equal(cb.buffer.reshape(1, -1)[0].numpy().view(np.uint32), th.push(v).view(np.uint32))
    check(ok, f"TermHistory == CircularBuffer bit for bit, {T} steps, resets at 0, 9, 10 (two in a row), 23")

    # (b) the full build_obs of a 5-frame s8 contract vs the history-free parent contract's frames stacked by the harness
    if deploy_yaml:
        D5 = yaml.load(open(deploy_yaml), Loader=_Loader)
    else:                                                        # the parent's deploy.yaml + what the exporter writes at H = 5
        D5 = yaml.load(open(PARENT / "params/deploy.yaml"), Loader=_Loader)
        for t in D5["observations"].values():
            t["history_length"] = 5
        D5["obs_history"] = {"history_length": 5, "layout": "term_major_oldest_first", "reset": "first_frame_fills",
                             "frame_dim": 90, "obs_dim": 450}
    D1 = copy.deepcopy(D5)
    for t in D1["observations"].values():
        t["history_length"] = 1
    D1.pop("obs_history", None)
    tmpd = tempfile.TemporaryDirectory(prefix="hist_contract_")   # removed at the end of the section
    tmp = Path(tmpd.name)
    for n, D in (("h5", D5), ("h1", D1)):
        (tmp / n).mkdir()
        yaml.safe_dump(D, open(tmp / n / "deploy.yaml", "w"), sort_keys=False)
    c5, c1 = PolicyContract(str(tmp / "h5")), PolicyContract(str(tmp / "h1"))
    check(c5.OBS_DIM == 450 and c1.OBS_DIM == 90 and c5.TERM_NAMES == S8_TERMS, f"contracts: {c5.describe()}")
    L = max(s.stop for s in (Q_SLICE, DQ_SLICE, QUAT_SLICE, GYRO_SLICE)) + 8
    hz = IsaacHistoryHarness(CB, S8_FRAME, 5, 1)
    hz.reset([0])
    resets, ok, ok_first = {0, 7, 8, 30}, True, True
    for t in range(60):
        imu = rng.normal(0, 1, L).astype(np.float32)
        q = rng.normal(0, 1, 4)
        imu[QUAT_SLICE] = (q / np.linalg.norm(q)).astype(np.float32)
        la = rng.normal(0, 1, 27).astype(np.float32)
        ex = {"cmd_vel": rng.normal(0, 0.3, 3).astype(np.float32)}
        if t in resets:                                          # the deploy-side episode reset (PolicyRunner.reset) = Isaac's env reset
            c5.reset_history()
            c1.reset_history()
            hz.reset([0])
        f1 = c1.build_obs(imu, la, ex)                           # the one frame, processed exactly as the deploy side processes it
        o5 = c5.build_obs(imu, la, ex)
        frames, a = [], 0
        for d in S8_FRAME:
            frames.append(torch.from_numpy(f1[a:a + d].copy())[None])
            a += d
        ref = hz.compute(frames)[0].numpy()
        ok &= np.array_equal(ref.view(np.uint32), o5.view(np.uint32))
        if t in resets:
            ok_first &= all(np.array_equal(o5[c5.OBS_BLOCK[n]].reshape(5, -1), np.repeat(f1[None, c1.OBS_OFF[n]], 5, 0)) for n in S8_TERMS)
    check(ok, "build_obs (450) == Isaac's history of the deploy-side frames, bit for bit, 60 steps with resets at 0, 7, 8, 30")
    check(ok_first, "after every reset: each term block = 5 copies of its first frame")
    bad = copy.deepcopy(D5)
    bad["obs_history"]["layout"] = "frame_major"
    (tmp / "bad").mkdir()
    yaml.safe_dump(bad, open(tmp / "bad" / "deploy.yaml", "w"), sort_keys=False)
    try:
        PolicyContract(str(tmp / "bad"))
        check(False, "a deploy.yaml declaring another layout is refused")
    except ValueError as e:
        check("layout" in str(e), f"a deploy.yaml declaring another layout is refused ({str(e)[:70]}...)")
    tmpd.cleanup()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(PARENT / "model_188948.pt"))
    ap.add_argument("--arp", default=None, help="an Aspired_Robot_Project checkout: run the deploy parity section")
    ap.add_argument("--deploy-yaml", default=None, help="a history deploy.yaml written by the exporter (default: the parent's + H 5)")
    a = ap.parse_args()
    CB = load(ISAACLAB / "utils/buffers/circular_buffer.py", "_il_circular_buffer").CircularBuffer
    HW = load(SRC / "utils/history_warmstart.py", "_history_warmstart")
    sym = load(SRC / "tasks/locomotion/mdp/symmetry.py", "_symmetry")
    section1(CB, HW)
    section2(HW, a.ckpt)
    section3(HW)
    section4(sym, HW)
    if a.arp:
        section5(CB, a.arp, a.deploy_yaml)
    else:
        print("5. deploy parity: SKIPPED (no --arp)")
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAIL")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
