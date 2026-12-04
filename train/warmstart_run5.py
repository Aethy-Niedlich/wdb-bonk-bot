import argparse, base64, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from stable_baselines3 import PPO
from wdb_turbo_env import OBS_SIZE, WdbTurboVecEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=str, default="models/selfplay_pool/boss_v2_run4.json")
    ap.add_argument("--warmup-steps", type=int, default=98304)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--out", type=str, default="models/wdb_r5_init.zip")
    args = ap.parse_args()

    src_json = json.loads(Path(args.src).read_text(encoding="utf-8"))
    src_in = int(src_json["obsSize"])
    assert src_in <= OBS_SIZE, f"Source obsSize {src_in} > {OBS_SIZE}"

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    env = WdbTurboVecEnv(n_workers=args.workers, k_per_worker=args.k, tier=3, selfplay_dir="models/selfplay_pool")
    env.reload_pool({})
    model = PPO(
        "MlpPolicy", env, learning_rate=args.lr, n_steps=256, batch_size=256, n_epochs=8,
        gamma=0.9985, gae_lambda=0.97, ent_coef=0.0055, clip_range=0.15,
        policy_kwargs={"net_arch": [256, 256], "activation_fn": torch.nn.Tanh},
        verbose=1, device=dev,
    )

    policy = model.policy
    actor_linears = [m for m in list(policy.mlp_extractor.policy_net) + [policy.action_net] if isinstance(m, torch.nn.Linear)]
    assert len(actor_linears) == len(src_json["layers"]), "Layer count mismatch!"

    np_layers = []
    with torch.no_grad():
        for li, lin in enumerate(actor_linears):
            sl = src_json["layers"][li]
            w_np = np.frombuffer(base64.b64decode(sl["w"]), dtype="<f4").reshape(int(sl["out"]), int(sl["in"])).copy()
            b_np = np.frombuffer(base64.b64decode(sl["b"]), dtype="<f4").copy()
            assert lin.weight.shape[0] == w_np.shape[0] and lin.weight.shape[1] >= w_np.shape[1]
            lin.weight.zero_()
            lin.weight[:, :w_np.shape[1]].copy_(torch.from_numpy(w_np).to(dev))
            lin.bias.copy_(torch.from_numpy(b_np).to(dev))
            np_layers.append((w_np, b_np))

        rng = np.random.default_rng(7)
        test_obs = rng.normal(0, 1, size=(16, OBS_SIZE)).astype(np.float32)
        h = test_obs[:, :src_in]
        for li, (w_np, b_np) in enumerate(np_layers):
            h = h @ w_np.T + b_np
            if li < len(np_layers) - 1:
                h = np.tanh(h)
        xt = torch.from_numpy(test_obs).to(dev)
        pt_logits = policy.action_net(policy.mlp_extractor.forward_actor(policy.extract_features(xt, policy.pi_features_extractor))).cpu().numpy()
        max_diff = float(np.max(np.abs(h - pt_logits)))
        print(f"Net2Wider transfer Run #4 ({src_in}d) -> Run #5 ({OBS_SIZE}d) | max_logit_diff = {max_diff:.2e}")
        assert max_diff < 1e-5, f"Transfer mismatch: {max_diff}"

    if args.warmup_steps > 0:
        print(f"=== Warming up critic for {args.warmup_steps:,} steps (Run #4 actor frozen!) ===")
        actor_params = list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters())
        w_before = policy.action_net.weight.detach().clone()
        for p in actor_params: p.requires_grad = False
        prev_ent = model.ent_coef
        model.ent_coef = 0.0
        model.learn(total_timesteps=args.warmup_steps)
        model.ent_coef = prev_ent
        for p in actor_params: p.requires_grad = True
        assert torch.equal(w_before, policy.action_net.weight.detach())
        print("Critic warmup complete — actor intact!")

    model.n_epochs = 6
    Path("models").mkdir(exist_ok=True)
    model.save(args.out)
    env.close()
    print(f"Saved warm-started checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
