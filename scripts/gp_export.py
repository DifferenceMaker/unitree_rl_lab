"""gp_export.py (line gp, 2026-12-23): deploy.yaml + ONNX of a goal-pose walk checkpoint OUTSIDE any milestone folder, and the proofs
of the exporter change. One headless Isaac process with a tiny env: no training, no runner.learn, no wandb.

  1. the env exactly as the queue builds it: QUEUE_JOB_JSON = --job (the task's cfg applies its edit_raw), --num_envs envs
  2. <out>/deploy.yaml by the CURRENT utils/export_deploy_cfg.py; --old: also <out>/old/deploy.yaml by the exporter at --old-ref (default a562fbc, the gp1 training code)
     in the same process, on the same env, compared byte for byte (a goal-pose policy: equal except the added commands.goal_pose
     block, no line removed or changed); --reference <deploy.yaml>: <out>/deploy.yaml compared byte for byte
     with it (a milestone's stored file). A difference = exit code 3
  3. --ckpt: the checkpoint loaded into an OnPolicyRunner (the task's own agent cfg, as train.py builds it), <out>/policy.onnx +
     policy.pt the way aspired-isaac-lab scripts/export_onnx.py writes them (input 'obs', output 'action', opset 17, no normalizer
     beyond the actor's own), the ONNX checked against the torch actor on random observations with onnxruntime (max |diff|)
  4. --capture N (with --ckpt): an N-step rollout driven by the checkpoint's deterministic actor, with forced time-outs; per step the
     policy observation, the command term's e_obs / slots / fine and the dones -> <out>/capture.pt, the Isaac half of
     scripts/gp_deploy/test_goal_obs_parity.py
  5. <out>/export.json: the md5 of every file written, the sources (job, checkpoint + md5, task, code commit + dirty flag)

Usage (conda env isaacsim; PYTHONPATH = this checkout's source/unitree_rl_lab, as smoke_jobs.sh sets it):
  python scripts/gp_export.py --job <job.json> --out <dir> [--ckpt model.pt] [--old] [--reference deploy.yaml] [--capture 60]
"""
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from isaaclab.app import AppLauncher

REPO = Path(__file__).resolve().parents[1]
EXPORTER_REL = "source/unitree_rl_lab/unitree_rl_lab/utils/export_deploy_cfg.py"

p = argparse.ArgumentParser()
p.add_argument("--task", default="Unitree-H1_2-LM7U")
p.add_argument("--job", required=True, help="the queue job json (edit_raw etc.): QUEUE_JOB_JSON of the env build")
p.add_argument("--out", required=True)
p.add_argument("--num_envs", type=int, default=4)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--ckpt", default=None)
p.add_argument("--old", action="store_true", help="also export with the exporter at --old-ref and compare byte for byte")
p.add_argument("--old-ref", default="a562fbc", help="git ref of the exporter to compare with (default: the last commit before the goal "
               "block, the gp1 training code)")
p.add_argument("--reference", default=None, help="a stored deploy.yaml the new export must equal byte for byte")
p.add_argument("--capture", type=int, default=0, help="steps of the actor rollout to capture (needs --ckpt)")
AppLauncher.add_app_launcher_args(p)
args, hydra_args = p.parse_known_args()
args.headless = True
if args.capture and not args.ckpt:
    p.error("--capture needs --ckpt (the rollout is driven by the checkpoint's actor)")
os.environ["QUEUE_JOB_JSON"] = str(Path(args.job).resolve())
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args).app


def _die_loudly(etype, value, tb):
    """an exception once Kit runs: print it and hard-exit 1 at once (export_onnx.py's rule: Kit's teardown can hang or segfault)"""
    import traceback
    traceback.print_exception(etype, value, tb)
    print(f"[gp_export] FAILED: {etype.__name__}: {value}", file=sys.stderr, flush=True)
    os._exit(1)


sys.excepthook = _die_loudly

import copy  # noqa: E402

import gymnasium as gym  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from importlib.metadata import version  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import unitree_rl_lab  # noqa: E402
import unitree_rl_lab.tasks  # noqa: E402,F401
from unitree_rl_lab.utils.export_deploy_cfg import export_deploy_cfg  # noqa: E402

RESULT = {"fails": []}


def md5(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*a) -> str:
    return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()


def export_with(fn, env, out_file: Path) -> Path:
    """deploy.yaml by `fn` (export_deploy_cfg writes <log_dir>/params/deploy.yaml) moved to out_file"""
    with tempfile.TemporaryDirectory() as d:
        fn(env, d)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(os.path.join(d, "params", "deploy.yaml"), out_file)
    return out_file


def head_exporter():
    """the COMMITTED exporter (git HEAD), loaded as its own module from a temporary copy"""
    src = subprocess.run(["git", "-C", str(REPO), "show", f"{args.old_ref}:{EXPORTER_REL}"], capture_output=True, text=True, check=True).stdout
    tmp = Path(tempfile.mkdtemp()) / "export_deploy_cfg_head.py"
    tmp.write_text(src)
    spec = importlib.util.spec_from_file_location("export_deploy_cfg_head", tmp)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.export_deploy_cfg


def same_bytes(a: Path, b: Path, what: str) -> bool:
    ok = a.read_bytes() == b.read_bytes()
    print(f"[gp_export] {'IDENTICAL' if ok else 'DIFFERENT'}: {what} ({a} md5 {md5(a)} vs {b} md5 {md5(b)})", flush=True)
    if not ok:
        RESULT["fails"].append(what)
    return ok


def load_deploy(path: Path) -> dict:
    """deploy.yaml the way the stack reads it (MovementModule/main/policy_contract.py _Loader): a SafeLoader that maps the
    python/object/apply tags (builtins.slice of the event params) to None and python/tuple to a list"""
    import yaml

    class _L(yaml.SafeLoader):
        pass
    _L.add_multi_constructor("tag:yaml.org,2002:python/object/apply:", lambda loader, suffix, node: None)
    _L.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: loader.construct_sequence(node))
    with open(path) as f:
        return yaml.load(f, Loader=_L)


def only_goal_block_added(new: Path, old: Path) -> bool:
    """a goal-pose policy: the current exporter's file = the committed exporter's file + the commands.goal_pose block, nothing else
    (no line removed or changed; the parsed files equal once the block is taken out)"""
    import difflib
    diff = [l for l in difflib.unified_diff(old.read_text().splitlines(), new.read_text().splitlines(), lineterm="", n=0)
            if l[:1] in "+-" and not l.startswith(("+++", "---"))]
    Dn, Do = load_deploy(new), load_deploy(old)
    block = Dn.get("commands", {}).pop("goal_pose", None)
    ok = block is not None and Dn == Do and all(l.startswith("+") for l in diff)
    print(f"[gp_export] {'ONLY THE GOAL BLOCK ADDED' if ok else 'DIFFERENT BEYOND THE GOAL BLOCK'}: the current exporter vs the committed "
          f"(HEAD) exporter, same env ({len(diff)} added lines, {sum(l.startswith('-') for l in diff)} removed; the rest parses equal: "
          f"{Dn == Do})", flush=True)
    if not ok:
        RESULT["fails"].append("the gp export differs from the committed exporter's beyond commands.goal_pose")
    return ok


@hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    print(f"[gp_export] unitree_rl_lab from {list(unitree_rl_lab.__path__)}; QUEUE_JOB_JSON={os.environ['QUEUE_JOB_JSON']}", flush=True)
    agent_cfg.seed = args.seed
    env_cfg.seed = args.seed
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = args.device if args.device is not None else env_cfg.sim.device
    env = gym.make(args.task, cfg=env_cfg, render_mode=None)
    base = env.unwrapped
    files = {}

    # 2. deploy.yaml: the current exporter, the committed one, the stored reference
    new = export_with(export_deploy_cfg, base, out / "deploy.yaml")
    files["deploy.yaml"] = md5(new)
    if args.old:
        old = export_with(head_exporter(), base, out / "old" / "deploy.yaml")
        RESULT["old_ref"] = git("rev-parse", "--short", args.old_ref)
        files["old/deploy.yaml"] = md5(old)
        if "goal_pose" in (load_deploy(new).get("commands") or {}):
            RESULT["new_is_head_plus_goal_block"] = only_goal_block_added(new, old)
        else:
            RESULT["new_equals_head_exporter"] = same_bytes(new, old, "the current exporter vs the committed (HEAD) exporter, same env")
    if args.reference:
        RESULT["new_equals_reference"] = same_bytes(new, Path(args.reference).resolve(), "the current exporter vs the stored reference")

    # 3. the checkpoint -> ONNX (+ the onnxruntime check)
    if args.ckpt:
        ck = Path(args.ckpt).resolve()
        venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        agent = handle_deprecated_rsl_rl_cfg(agent_cfg, version("rsl-rl-lib"))
        runner = OnPolicyRunner(venv, agent.to_dict(), log_dir=None, device=agent.device)
        runner.load(str(ck))
        actor = runner.alg.actor.eval()
        norm = getattr(actor, "obs_normalizer", nn.Identity())

        class _ActorWrapper(nn.Module):
            def __init__(self, normalizer, mlp):
                super().__init__()
                self.normalizer, self.mlp = normalizer, mlp

            def forward(self, obs):
                return self.mlp(self.normalizer(obs))

        wrapper = _ActorWrapper(copy.deepcopy(norm), copy.deepcopy(actor.mlp)).eval().cpu()
        obs_dim = next(m for m in wrapper.mlp.modules() if isinstance(m, nn.Linear)).in_features
        dummy = torch.zeros(1, obs_dim, dtype=torch.float32)
        torch.onnx.export(wrapper, dummy, str(out / "policy.onnx"), export_params=True, opset_version=17, do_constant_folding=True,
                          input_names=["obs"], output_names=["action"])
        torch.jit.trace(wrapper, dummy).save(str(out / "policy.pt"))
        files["policy.onnx"], files["policy.pt"] = md5(out / "policy.onnx"), md5(out / "policy.pt")
        D = load_deploy(new)
        dep_dim = int((D.get("obs_history") or {}).get("obs_dim") or 0)
        RESULT["onnx_obs_dim"], RESULT["deploy_obs_dim"] = obs_dim, dep_dim
        if dep_dim and dep_dim != obs_dim:
            RESULT["fails"].append(f"ONNX input {obs_dim} != deploy.yaml obs_dim {dep_dim}")
        try:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = so.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(out / "policy.onnx"), so, providers=["CPUExecutionProvider"])
            g = torch.Generator().manual_seed(7)
            x = torch.randn(256, obs_dim, generator=g)
            with torch.no_grad():
                a_t = wrapper(x).numpy()
            # the graph's batch is fixed at 1 (export_onnx.py's convention, no dynamic axes: the stack runs one row per tick)
            a_o = np.concatenate([sess.run(None, {"obs": x[i:i + 1].numpy()})[0] for i in range(x.shape[0])])
            RESULT["onnx_vs_torch_max_abs"] = float(np.abs(a_t - a_o).max())
            print(f"[gp_export] ONNX vs torch actor on 256 random observations: max |diff| {RESULT['onnx_vs_torch_max_abs']:.2e}", flush=True)
        except ImportError:
            RESULT["onnx_vs_torch_max_abs"] = None
            print("[gp_export] onnxruntime not installed: the ONNX check is skipped", flush=True)
        RESULT["ckpt"], RESULT["ckpt_md5"] = str(ck), md5(ck)

        # 4. the rollout capture (the Isaac half of the deploy-builder parity test)
        if args.capture:
            term = base.command_manager.get_term("base_velocity")
            names = list(base.observation_manager.active_terms["policy"])
            cfgs = base.observation_manager._group_obs_term_cfgs["policy"]
            dims = [int(torch.tensor(d).prod()) for d in base.observation_manager.group_obs_term_dim["policy"]]
            force = {10: [0, 1], 23: [2], 41: [0, 3]}                  # forced time-outs (env ids) at these steps
            obs = venv.get_observations()
            rec = {k: [] for k in ("obs", "e_obs", "slots", "fine", "phase", "dones")}
            done = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)
            for t in range(args.capture):
                rec["obs"].append(obs["policy"].detach().cpu().clone())
                rec["e_obs"].append(term.e_obs.detach().cpu().clone())
                rec["slots"].append(term.slots.detach().cpu().clone())
                rec["fine"].append(term.fine.detach().cpu().clone())
                rec["phase"].append(term.phase.detach().cpu().clone())
                rec["dones"].append(done.detach().cpu().clone())
                with torch.no_grad():
                    a = actor.mlp(norm(obs["policy"]))
                if t + 1 in force:
                    ids = [i for i in force[t + 1] if i < base.num_envs]
                    base.episode_length_buf[ids] = base.max_episode_length
                obs, _r, done, _x = venv.step(a)
                done = done.bool()
            cap = {k: torch.stack(v) for k, v in rec.items()}
            cap.update(names=names, dims=dims, hist=[max(1, int(c.history_length or 0)) for c in cfgs],
                       cfg={"k": [term.cfg.k_xy, term.cfg.k_xy, term.cfg.k_yaw], "lo": list(term.cfg.box_lo),
                            "hi": list(term.cfg.box_hi), "fine": list(term.cfg.fine), "fine_on": bool(term.cfg.fine_on)})
            torch.save(cap, out / "capture.pt")
            files["capture.pt"] = md5(out / "capture.pt")
            print(f"[gp_export] capture: {args.capture} steps x {base.num_envs} envs, terms {names} dims {dims}; resets at "
                  f"{[t for t in range(args.capture) if cap['dones'][t].any()]}", flush=True)

    # 5. the record
    RESULT.update(task=args.task, job=str(Path(args.job).resolve()), job_md5=md5(args.job), num_envs=args.num_envs, files=files,
                  code=git("rev-parse", "HEAD"), code_dirty=bool(git("status", "--porcelain", "--", EXPORTER_REL, "source")))
    (out / "export.json").write_text(json.dumps(RESULT, indent=1) + "\n")
    print(f"[gp_export] wrote {out}: {json.dumps(files)}", flush=True)
    print("[gp_export] ALL PASS" if not RESULT["fails"] else f"[gp_export] FAIL: {RESULT['fails']}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if not RESULT["fails"] else 3)


if __name__ == "__main__":
    main()
