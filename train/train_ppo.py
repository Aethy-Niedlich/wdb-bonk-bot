import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse, base64, json, shutil
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from wdb_env import ACTION_TABLE, OBS_SIZE, WdbGymEnv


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
    for src in [out_model, "models/wdb.policy.json", "models/train_state.json", "data/kickoff_tapes.json", "models/wdb_bc.zip"]:
        p = Path(src)
        if p.exists():
            shutil.copy2(p, dst / p.name)


class TierTrackerCallback(BaseCallback):
    def __init__(self, tier: int, window_n: int = 150, pfsp_ema: dict[str, float] | None = None):
        super().__init__()
        self.tier = tier
        self.outcomes = deque(maxlen=window_n)
        self.by_mode: dict[str, deque[float]] = {}
        self.pfsp_ema = pfsp_ema if pfsp_ema is not None else {}

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            w = info.get("win")
            if w is None:
                continue
            self.outcomes.append(float(w))
            mode = info.get("opp_mode", "?")
            dq = self.by_mode.setdefault(mode, deque(maxlen=200))
            dq.append(float(w))
            tag = info.get("opp_tag")
            if mode == "selfplay" and tag:
                prev = self.pfsp_ema.get(tag, 0.5)
                self.pfsp_ema[tag] = 0.90 * prev + 0.10 * float(w)
        return True

    def win_rate(self) -> tuple[float, int]:
        if not self.outcomes:
            return 0.0, 0
        return float(sum(self.outcomes) / len(self.outcomes)), len(self.outcomes)


def make_env(tier: int, selfplay_dir: str = "", pool_weights: str = ""):
    def _init():
        torch.set_num_threads(1)
        return Monitor(WdbGymEnv(tier=tier, selfplay_dir=selfplay_dir, pool_weights_file=pool_weights))
    return _init


def write_pfsp_weights(sp_pool: Path, weights_path: Path, pfsp_ema: dict[str, float]) -> None:
    wmap = {}
    for f in sorted(sp_pool.glob("*.json")):
        wr = pfsp_ema.get(f.name, 0.45)  # unseen snapshots get slightly higher priority
        wmap[f.name] = round(float((1.05 - wr) ** 2), 4)
    weights_path.write_text(json.dumps(wmap), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--steps", type=int, default=6_000_000)
    ap.add_argument("--chunk", type=int, default=80_000)
    ap.add_argument("--resume", type=str, default="models/wdb_bc.zip")
    ap.add_argument("--lr", type=float, default=1.8e-4)
    ap.add_argument("--start-tier", type=int, default=0)
    ap.add_argument("--out", type=str, default="models/wdb_ppo.zip")
    args = ap.parse_args()

    Path("models").mkdir(exist_ok=True)
    sp_pool = Path("models/selfplay_pool")
    sp_pool.mkdir(parents=True, exist_ok=True)
    weights_path = Path("models/pool_weights.json")
    state_path = Path("models/train_state.json")

    if Path("models/wdb.policy.json").exists() and not (sp_pool / "boss_v1.json").exists():
        shutil.copy2("models/wdb.policy.json", sp_pool / "boss_v1.json")
        print("Pinned legacy 3.19M champ -> models/selfplay_pool/boss_v1.json")

    # Promotion gates: (promote_wr, min_eps, max_tier_steps, ent_coef)
    TIERS = {
        0: (0.85, 100,   320_000, 0.010),
        1: (0.75, 120,   480_000, 0.008),
        2: (0.65, 150,   960_000, 0.007),
        3: (0.58, 150, 1_600_000, 0.006),
        4: (1.01, 200, 999_999_999, 0.004),
    }

    tier = args.start_tier
    tier_steps_done = 0
    pool_idx = len(list(sp_pool.glob("sp_*.json")))
    pfsp_ema: dict[str, float] = {}
    if state_path.exists():
        try:
            st = json.loads(state_path.read_text(encoding="utf-8"))
            tier = max(tier, int(st.get("tier", tier)))
            pfsp_ema = dict(st.get("pfsp_ema", {}))
            pool_idx = max(pool_idx, int(st.get("pool_idx", pool_idx)))
        except Exception:
            pass

    write_pfsp_weights(sp_pool, weights_path, pfsp_ema)
    vec_cls = SubprocVecEnv if args.envs > 1 else DummyVecEnv
    model = None
    remaining = args.steps
    last_snap_step = 0

    while remaining > 0:
        gate_wr, min_eps, max_tier_s, ent = TIERS[tier]
        step_n = min(args.chunk, remaining)
        env = vec_cls([make_env(tier, str(sp_pool), str(weights_path)) for _ in range(args.envs)])

        if model is None:
            if args.resume and Path(args.resume).exists():
                print("Loading checkpoint:", args.resume)
                model = PPO.load(args.resume, env=env, device="cpu")
                model.verbose = 1
                model.learning_rate = args.lr
                model.lr_schedule = lambda _: args.lr
            else:
                model = PPO(
                    "MlpPolicy", env, learning_rate=args.lr, n_steps=2048, batch_size=256,
                    gamma=0.9985, gae_lambda=0.97, ent_coef=ent, clip_range=0.15,
                    policy_kwargs={"net_arch": [256, 256], "activation_fn": torch.nn.Tanh},
                    verbose=1, device="cpu",
                )
        else:
            model.set_env(env)

        model.ent_coef = ent
        cb = TierTrackerCallback(tier=tier, window_n=max(min_eps, 150), pfsp_ema=pfsp_ema)
        print(f"\n=== Tier {tier} | {step_n} steps (remaining={remaining}) | ent={ent} ===")
        model.learn(total_timesteps=step_n, reset_num_timesteps=False, callback=cb)

        remaining -= step_n
        tier_steps_done += step_n
        wr, n_ep = cb.win_rate()
        mode_str = ", ".join(f"{k}:{100*sum(v)/len(v):.0f}%({len(v)})" for k, v in sorted(cb.by_mode.items()))
        print(f"Tier {tier} report: overall_wr={wr*100:.1f}% ({n_ep} eps) | {mode_str}")

        model.save(args.out)
        export_policy_json(model, "models/wdb.policy.json", with_meta=True)

        # Tier promotion check (never demotes!)
        if tier < 4 and ((n_ep >= min_eps and wr >= gate_wr) or tier_steps_done >= max_tier_s):
            why = f"WR {wr*100:.1f}% >= {gate_wr*100:.0f}%" if (n_ep >= min_eps and wr >= gate_wr) else f"step cap {tier_steps_done}"
            print(f">>> PROMOTING Tier {tier} -> Tier {tier+1} ({why}) <<<")
            tier += 1
            tier_steps_done = 0
            if tier == 4:
                pool_idx += 1
                export_policy_json(model, str(sp_pool / f"sp_{pool_idx:03d}.json"))
                last_snap_step = model.num_timesteps
        elif tier == 4 and (model.num_timesteps - last_snap_step >= 160_000) and (wr >= 0.52 or model.num_timesteps - last_snap_step >= 240_000):
            pool_idx += 1
            export_policy_json(model, str(sp_pool / f"sp_{pool_idx:03d}.json"))
            last_snap_step = model.num_timesteps
            old_snaps = sorted(sp_pool.glob("sp_*.json"))
            for old in old_snaps[:-12]:
                old.unlink(missing_ok=True)
            print(f"Added PFSP snapshot sp_{pool_idx:03d}.json (pool={len(list(sp_pool.glob('*.json')))})")

        write_pfsp_weights(sp_pool, weights_path, pfsp_ema)
        state_path.write_text(json.dumps({"tier": tier, "pool_idx": pool_idx, "pfsp_ema": pfsp_ema, "timesteps": int(model.num_timesteps)}), encoding="utf-8")
        sync_kaggle_out(args.out)
        env.close()

    print(f"\nDONE! Saved final PPO model -> {args.out} & models/wdb.policy.json")


if __name__ == "__main__":
    main()
