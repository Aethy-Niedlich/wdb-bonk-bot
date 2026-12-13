import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch, torch.nn as nn
from stable_baselines3 import PPO
from wdb_turbo_env import ACTION_TABLE, OBS_SIZE, WdbTurboVecEnv

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--warmup-steps", type=int, default=65536); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--k", type=int, default=16); ap.add_argument("--out", type=str, default="models/wdb_bc.zip")
    args = ap.parse_args()
    obs = np.fromfile("data/bc_obs.bin", dtype="<f4").reshape(-1, OBS_SIZE)
    act = np.fromfile("data/bc_act.bin", dtype="<i4").astype(np.int64)
    assert np.isfinite(obs).all(), "NaN/inf in bc_obs.bin!"
    n_act = len(ACTION_TABLE); counts = np.bincount(act, minlength=n_act).astype(np.float32)
    hg_count = int(sum(counts[i] for i, b in enumerate(ACTION_TABLE) if (b & 48) == 48))
    print(f"Loaded BC dataset: {len(act)} samples | obs={OBS_SIZE} | actions={n_act} | Heavy+Grapple={hg_count}")
    nz = counts > 0; weights = np.ones(n_act, dtype=np.float32)
    weights[nz] = np.clip((float(counts.max()) / counts[nz]) ** 0.35, 1.0, 4.5)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    env = WdbTurboVecEnv(n_workers=args.workers, k_per_worker=args.k, tier=3, selfplay_dir="models/selfplay_pool")
    env.reload_pool({})
    model = PPO("MlpPolicy", env, learning_rate=1.2e-4, n_steps=256, batch_size=256, n_epochs=6, gamma=0.9985, gae_lambda=0.97, ent_coef=0.0055, clip_range=0.15, policy_kwargs={"net_arch": [256, 256], "activation_fn": torch.nn.Tanh}, verbose=1, device=dev)
    policy = model.policy
    actor_params = list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters())
    opt = torch.optim.Adam(actor_params, lr=1e-3); loss_fn = nn.CrossEntropyLoss(weight=torch.from_numpy(weights).to(dev))
    rng = np.random.default_rng(42); block = 256
    blocks = [np.arange(i, min(i + block, len(act))) for i in range(0, len(act), block)]; rng.shuffle(blocks)
    cut = max(1, int(0.9 * len(blocks))); tr_idx = np.concatenate(blocks[:cut]); va_idx = np.concatenate(blocks[cut:]) if cut < len(blocks) else tr_idx[-1000:]
    policy.train()
    for ep in range(1, args.epochs + 1):
        rng.shuffle(tr_idx)
        for i in range(0, len(tr_idx), args.batch):
            b = tr_idx[i : i + args.batch]; xb, yb = torch.from_numpy(obs[b]).to(dev), torch.from_numpy(act[b]).to(dev)
            feat = policy.extract_features(xb, policy.pi_features_extractor)
            loss = loss_fn(policy.action_net(policy.mlp_extractor.forward_actor(feat)), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            xv, yv = torch.from_numpy(obs[va_idx]).to(dev), torch.from_numpy(act[va_idx]).to(dev)
            vfeat = policy.extract_features(xv, policy.pi_features_extractor)
            acc = (policy.action_net(policy.mlp_extractor.forward_actor(vfeat)).argmax(dim=-1) == yv).float().mean().item()
        if ep % 5 == 0 or ep == 1 or ep == args.epochs: print(f"BC epoch {ep:2d}/{args.epochs} | block-val acc = {acc*100:.1f}%")
    if args.warmup_steps > 0:
        print(f"=== Warming up critic on Tier 3 for {args.warmup_steps:,} steps (BC actor frozen!) ===")
        w_before = policy.action_net.weight.detach().clone()
        for p in actor_params: p.requires_grad = False
        prev_ent = model.ent_coef; model.ent_coef = 0.0; model.learn(total_timesteps=args.warmup_steps); model.ent_coef = prev_ent
        for p in actor_params: p.requires_grad = True
        assert torch.equal(w_before, policy.action_net.weight.detach()); env.pop_diagnostics()
    for p in policy.parameters(): assert torch.isfinite(p).all(), "NaN/inf in policy weights after warmup!"
    Path("models").mkdir(exist_ok=True); model.save(args.out); env.close(); print(f"Saved clean BC checkpoint -> {args.out}")

if __name__ == "__main__": main()
