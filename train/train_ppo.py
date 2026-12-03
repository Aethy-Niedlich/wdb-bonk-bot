import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse, base64, json, shutil, sys
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from wdb_turbo_env import ACTION_TABLE, OBS_SIZE, WdbTurboVecEnv


def export_policy_json(model: PPO, path: str, with_meta: bool = False) -> None:
    policy = model.policy
    layers = [m for m in list(policy.mlp_extractor.policy_net) + [policy.action_net] if isinstance(m, torch.nn.Linear)]
    layers_json = [{
        "in": int(l.weight.shape[1]),
        "out": int(l.weight.shape[0]),
        "w": base64.b64encode(np.ascontiguousarray(l.weight.detach().cpu().numpy(), dtype="<f4").tobytes()).decode("ascii"),
        "b": base64.b64encode(np.ascontiguousarray(l.bias.detach().cpu().numpy(), dtype="<f4").tobytes()).decode("ascii"),
    } for l in layers]
    out = {
        "format": "wdb-rl-policy/1", "obsSize": OBS_SIZE, "actionTable": ACTION_TABLE,
        "activation": "tanh", "layers": layers_json,
    }
    if with_meta:
        out["timesteps"] = int(model.num_timesteps)
        out["exportedAt"] = datetime.now(timezone.utc).isoformat()
    Path(path).write_text(json.dumps(out), encoding="utf-8")


def sync_kaggle_out(out_model: str) -> None:
    kw = Path("/kaggle/working")
    if not kw.exists():
        return
    dst = kw / "ready_models"
    dst.mkdir(parents=True, exist_ok=True)
    for src in [
        out_model, "models/wdb.policy.json", "models/train_state.json",
        "data/kickoff_tapes.json", "models/wdb_bc.zip",
        "sim/features.mjs", "train/wdb_turbo_env.py", "train/turbo_bridge.mjs",
        "train/pretrain_bc.py", "train/train_ppo.py",
    ]:
        p = Path(src)
        if p.exists():
            shutil.copy2(p, dst / p.name)


class TierTrackerCallback(BaseCallback):
    def __init__(self, outcomes: deque, pfsp_ema: dict[str, float]):
        super().__init__()
        self.outcomes = outcomes
        self.by_mode: dict[str, deque[float]] = {}
        self.pfsp_ema = pfsp_ema

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            w = info.get("win")
            if w is None:
                continue
            self.outcomes.append(float(w))
            mode = info.get("opp_mode", "?")
            self.by_mode.setdefault(mode, deque(maxlen=400)).append(float(w))
            tag = info.get("opp_tag")
            if mode == "selfplay" and tag:
                prev = self.pfsp_ema.get(tag, 0.5)
                self.pfsp_ema[tag] = 0.90 * prev + 0.10 * float(w)
        return True

    def win_rate(self) -> tuple[float, int]:
        if not self.outcomes:
            return 0.0, 0
        return float(sum(self.outcomes) / len(self.outcomes)), len(self.outcomes)


def compute_pfsp_weights(sp_pool: Path, pfsp_ema: dict[str, float]) -> dict[str, float]:
    wmap = {}
    for f in sorted(sp_pool.glob("*.json")):
        wr = pfsp_ema.get(f.name, 0.45)
        wmap[f.name] = round(float((1.05 - wr) ** 2), 4)
    return wmap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--steps", type=int, default=15_000_000)
    ap.add_argument("--chunk", type=int, default=245_760)
    ap.add_argument("--resume", type=str, default="models/wdb_bc.zip")
    ap.add_argument("--lr", type=float, default=1.8e-4)
    ap.add_argument("--out", type=str, default="models/wdb_ppo.zip")
    args = ap.parse_args()

    Path("models").mkdir(exist_ok=True)
    sp_pool = Path("models/selfplay_pool")
    sp_pool.mkdir(parents=True, exist_ok=True)
    state_path = Path("models/train_state.json")

    TIERS = {
        0: (0.85, 120,   450_000, 0.010),
        1: (0.75, 150,   750_000, 0.008),
        2: (0.65, 180, 1_400_000, 0.007),
        3: (0.58, 180, 2_200_000, 0.006),
        4: (1.01, 200, 999_999_999, 0.004),
    }

    tier = 0
    tier_steps_done = 0
    pool_idx = len(list(sp_pool.glob("sp_*.json")))
    pfsp_ema: dict[str, float] = {}
    if state_path.exists():
        try:
            st = json.loads(state_path.read_text(encoding="utf-8"))
            tier = int(st.get("tier", 0))
            pfsp_ema = dict(st.get("pfsp_ema", {}))
            pool_idx = max(pool_idx, int(st.get("pool_idx", pool_idx)))
        except Exception:
            pass

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Starting WdbTurboVecEnv ({args.workers}x{args.k}={args.workers*args.k} envs) on device={dev}")
    env = WdbTurboVecEnv(n_workers=args.workers, k_per_worker=args.k, tier=tier, selfplay_dir=str(sp_pool))
    env.reload_pool(compute_pfsp_weights(sp_pool, pfsp_ema))

    if args.resume and Path(args.resume).exists():
        print("Loading checkpoint:", args.resume)
        model = PPO.load(args.resume, env=env, device=dev)
        model.verbose = 1
        model.learning_rate = args.lr
        model.lr_schedule = lambda _: args.lr
    else:
        model = PPO(
            "MlpPolicy", env, learning_rate=args.lr, n_steps=256, batch_size=512,
            gamma=0.9988, gae_lambda=0.97, ent_coef=0.01, clip_range=0.15,
            policy_kwargs={"net_arch": [256, 256], "activation_fn": torch.nn.Tanh},
            verbose=1, device=dev,
        )

    remaining = args.steps
    last_snap_step = 0
    tier_outcomes = deque(maxlen=250)

    while remaining > 0:
        gate_wr, min_eps, max_tier_s, ent = TIERS[tier]
        step_n = min(args.chunk, remaining)
        env.set_tier(tier)
        model.ent_coef = ent
        cb = TierTrackerCallback(outcomes=tier_outcomes, pfsp_ema=pfsp_ema)

        print(f"\n=== Tier {tier} | +{step_n:,} steps (remaining={remaining:,}) | ent={ent} ===")
        model.learn(total_timesteps=step_n, reset_num_timesteps=False, callback=cb)

        remaining -= step_n
        tier_steps_done += step_n
        wr, n_ep = cb.win_rate()
        mode_str = ", ".join(f"{k}:{100*sum(v)/len(v):.0f}%({len(v)})" for k, v in sorted(cb.by_mode.items()))
        print(f"Tier {tier} report: rolling_wr={wr*100:.1f}% ({n_ep} eps) | {mode_str}")

        model.save(args.out)
        export_policy_json(model, "models/wdb.policy.json", with_meta=True)

        if tier < 4 and ((n_ep >= min_eps and wr >= gate_wr) or tier_steps_done >= max_tier_s):
            why = f"WR {wr*100:.1f}% >= {gate_wr*100:.0f}%" if (n_ep >= min_eps and wr >= gate_wr) else f"step cap {tier_steps_done}"
            print(f">>> PROMOTING Tier {tier} -> Tier {tier+1} ({why}) <<<")
            tier += 1
            tier_steps_done = 0
            tier_outcomes = deque(maxlen=250)
            if tier == 4:
                pool_idx += 1
                export_policy_json(model, str(sp_pool / f"sp_{pool_idx:03d}.json"))
                last_snap_step = model.num_timesteps
        elif tier == 4 and (model.num_timesteps - last_snap_step >= 300_000) and (wr >= 0.52 or model.num_timesteps - last_snap_step >= 450_000):
            pool_idx += 1
            export_policy_json(model, str(sp_pool / f"sp_{pool_idx:03d}.json"))
            last_snap_step = model.num_timesteps
            old_snaps = sorted(sp_pool.glob("sp_*.json"))
            for old in old_snaps[:-14]:
                old.unlink(missing_ok=True)
            print(f"Added PFSP snapshot sp_{pool_idx:03d}.json (pool={len(list(sp_pool.glob('*.json')))})")

        env.reload_pool(compute_pfsp_weights(sp_pool, pfsp_ema))
        state_path.write_text(json.dumps({"tier": tier, "pool_idx": pool_idx, "pfsp_ema": pfsp_ema, "timesteps": int(model.num_timesteps)}), encoding="utf-8")
        sync_kaggle_out(args.out)

    env.close()
    print(f"\nDONE! Saved final Run #3 model -> {args.out} & models/wdb.policy.json")


if __name__ == "__main__":
    main()
