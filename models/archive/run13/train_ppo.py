import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import argparse, base64, json, shutil, sys, time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch, torch.nn.functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from wdb_turbo_env import ACTION_TABLE, OBS_SIZE, WdbTurboVecEnv

def export_policy_json(model: PPO, path: str, with_meta: bool = False) -> None:
    policy = model.policy
    layers = [m for m in list(policy.mlp_extractor.policy_net) + [policy.action_net] if isinstance(m, torch.nn.Linear)]
    layers_json = [{"in": int(l.weight.shape[1]), "out": int(l.weight.shape[0]), "w": base64.b64encode(np.ascontiguousarray(l.weight.detach().cpu().numpy(), dtype="<f4").tobytes()).decode("ascii"), "b": base64.b64encode(np.ascontiguousarray(l.bias.detach().cpu().numpy(), dtype="<f4").tobytes()).decode("ascii")} for l in layers]
    out = {"format": "wdb-rl-policy/1", "obsSize": OBS_SIZE, "actionTable": ACTION_TABLE, "activation": "tanh", "obsInstrument": "obs-deadband-pm2px", "layers": layers_json}
    if with_meta: out["timesteps"] = int(model.num_timesteps); out["exportedAt"] = datetime.now(timezone.utc).isoformat()
    Path(path).write_text(json.dumps(out), encoding="utf-8")

def sync_kaggle_out(out_model: str) -> None:
    kw = Path("/kaggle/working")
    if not kw.exists(): return
    dst = kw / "ready_models"; dst.mkdir(parents=True, exist_ok=True)
    for src in [out_model, "models/wdb.policy.json", "models/train_state.json", "models/pool_manifest.json", "sim/features.mjs", "sim/features.d.mts", "sim/wdb_engine.mjs", "bot/run_bot.ts", "train/wdb_turbo_env.py", "train/turbo_bridge.mjs", "train/import_wdb_tool.mjs", "models/wdb_bc.zip", "train/pretrain_bc.py", "train/train_ppo.py", "models/selfplay_pool/boss_v1.json", "models/selfplay_pool/boss_v2_run4.json", "models/selfplay_pool/boss_v3_run5.json", "models/selfplay_pool/boss_v4_run8.json"]:
        p = Path(src)
        if p.exists(): shutil.copy2(p, dst / p.name)

class TierTrackerCallback(BaseCallback):
    def __init__(self, outcomes: deque, pfsp_ema: dict[str, float], tape_ema: dict[int, float]):
        super().__init__(); self.outcomes = outcomes; self.by_mode: dict[str, deque[float]] = {}; self.pfsp_ema = pfsp_ema; self.tape_ema = tape_ema
    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            w = info.get("win")
            if w is None: continue
            self.outcomes.append(float(w)); mode = info.get("opp_mode", "?")
            self.by_mode.setdefault(mode, deque(maxlen=400)).append(float(w)); tag = info.get("opp_tag")
            if mode == "selfplay" and tag: self.pfsp_ema[tag] = 0.90 * self.pfsp_ema.get(tag, 0.52) + 0.10 * float(w)
            ti = int(info.get("tape_idx", -1))
            if mode == "tape" and ti >= 0: self.tape_ema[ti] = 0.85 * self.tape_ema.get(ti, 0.45) + 0.15 * float(w)
        return True
    def win_rate(self) -> tuple[float, int]: return (float(sum(self.outcomes) / len(self.outcomes)), len(self.outcomes)) if self.outcomes else (0.0, 0)
    def mode_wr(self, mode: str) -> tuple[float, int]: q = self.by_mode.get(mode); return (float(sum(q) / len(q)), len(q)) if q else (0.0, 0)

def compute_pfsp_weights(sp_pool: Path, pfsp_ema: dict[str, float]) -> dict[str, float]:
    return {f.name: round(float((1.05 - pfsp_ema.get(f.name, 0.52)) ** 2), 4) for f in sorted(sp_pool.glob("*.json"))}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--steps", type=int, default=11_000_000); ap.add_argument("--chunk", type=int, default=245_760)
    ap.add_argument("--resume", type=str, default="models/wdb_bc.zip"); ap.add_argument("--lr", type=float, default=1.2e-4); ap.add_argument("--start-tier", type=int, default=3)
    t_file = Path("data/kickoff_tapes.json")
    n_sim_tapes = sum(1 for t in json.loads(t_file.read_text(encoding="utf-8")).get("tapes", []) if t.get("simVerified", True) is not False) if t_file.exists() else 79
    ap.add_argument("--n-tapes", type=int, default=n_sim_tapes); ap.add_argument("--out", type=str, default="models/wdb_ppo.zip")
    args = ap.parse_args()

    t_start = time.time()
    Path("models").mkdir(exist_ok=True); sp_pool = Path("models/selfplay_pool"); sp_pool.mkdir(parents=True, exist_ok=True)
    state_path = Path("models/train_state.json"); tier, tier_steps_done, pool_idx, anchor_idx = args.start_tier, 0, 0, 0
    pfsp_ema: dict[str, float] = {}; tape_ema: dict[int, float] = {}

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Starting Run #13 [obs-deadband] ({args.workers}x{args.k}={args.workers*args.k} envs, obs={OBS_SIZE}) on device={dev}")
    env = WdbTurboVecEnv(n_workers=args.workers, k_per_worker=args.k, tier=tier, selfplay_dir=str(sp_pool))
    env.reload_pool(compute_pfsp_weights(sp_pool, pfsp_ema))
    model = PPO.load(args.resume, env=env, device=dev); model.verbose = 1; model.learning_rate = args.lr; model.lr_schedule = lambda _: args.lr

    bc_obs_t = bc_probs_t = bc_opt = None
    if Path("data/bc_obs.bin").exists() and Path("models/wdb_bc.zip").exists():
        bc_np = np.fromfile("data/bc_obs.bin", dtype="<f4").reshape(-1, OBS_SIZE)
        bc_model = PPO.load("models/wdb_bc.zip", device=dev); bc_obs_t = torch.from_numpy(bc_np).to(dev)
        with torch.no_grad():
            bp = bc_model.policy; bf = bp.extract_features(bc_obs_t, bp.pi_features_extractor)
            bc_probs_t = torch.softmax(bp.action_net(bp.mlp_extractor.forward_actor(bf)), dim=-1).detach()
        del bc_model
        actor_params = list(model.policy.mlp_extractor.policy_net.parameters()) + list(model.policy.action_net.parameters())
        bc_opt = torch.optim.Adam(actor_params, lr=3e-5)

    remaining, last_snap_step, last_anchor_step = args.steps, 0, 0
    tier4_total_est = max(1, args.steps - 1_200_000); tier_outcomes = deque(maxlen=250)
    run_eps = 0; run_decomp: dict[str, float] = {}; run_caps: dict[str, int] = {}; run_poss: dict[str, int] = {}; run_buckets: dict[str, dict[str, int]] = {}; gate_failures = []
    last_wr = 0.0; last_hard = 0.0; last_tape = 0.0

    while remaining > 0:
        step_n = min(args.chunk, remaining); env.set_tier(tier)
        if tier < 4: model.n_epochs = 6; model.target_kl = None; ent = 0.0055
        else: model.n_epochs = 4; model.target_kl = 0.02; frac = min(1.0, tier_steps_done / tier4_total_est); ent = round(0.0050 - 0.0030 * frac, 5)
        model.ent_coef = ent
        cb = TierTrackerCallback(outcomes=tier_outcomes, pfsp_ema=pfsp_ema, tape_ema=tape_ema)
        print(f"\n=== [obs-deadband] Tier {tier} | +{step_n:,} steps (rem={remaining:,}) | ent={ent} ===")
        model.learn(total_timesteps=step_n, reset_num_timesteps=False, callback=cb)

        diag = env.pop_diagnostics(); run_eps += diag["eps"]
        for dk, dv in diag["decomp"].items(): run_decomp[dk] = run_decomp.get(dk, 0.0) + dv
        for ck, cv in diag.get("capBinds", {}).items(): run_caps[ck] = run_caps.get(ck, 0) + cv
        for pk, pv in diag.get("possStats", {}).items(): run_poss[pk] = run_poss.get(pk, 0) + pv
        for bn, bd in diag["buckets"].items():
            cur = run_buckets.setdefault(bn, {"n": 0, "w": 0, "gs": 0, "gc": 0, "otd": 0})
            for fk in cur: cur[fk] += bd[fk]

        if tier == 3 and bc_obs_t is not None and bc_opt is not None:
            model.policy.train()
            for _ in range(10):
                ib = torch.randint(0, len(bc_obs_t), (512,), device=dev); xb = bc_obs_t[ib]
                feat = model.policy.extract_features(xb, model.policy.pi_features_extractor)
                cur_logp = F.log_softmax(model.policy.action_net(model.policy.mlp_extractor.forward_actor(feat)), dim=-1)
                kl = F.kl_div(cur_logp, bc_probs_t[ib], reduction="batchmean")
                bc_opt.zero_grad(); kl.backward(); bc_opt.step()

        remaining -= step_n; tier_steps_done += step_n; wr, n_ep = cb.win_rate()
        hard_wr, hard_n = cb.mode_wr("hard"); tape_wr, tape_n = cb.mode_wr("tape")
        last_wr, last_hard, last_tape = wr, hard_wr, tape_wr
        mode_str = ", ".join(f"{k}:{100*sum(v)/len(v):.0f}%({len(v)})" for k, v in sorted(cb.by_mode.items()))
        print(f"[obs-deadband] Tier {tier} report: rolling_wr={wr*100:.1f}% ({n_ep} eps) | {mode_str}")
        model.save(args.out); export_policy_json(model, "models/wdb.policy.json", with_meta=True)

        gate_ok = (n_ep >= 200 and wr >= 0.58 and hard_n >= 40 and hard_wr >= 0.52 and tape_n >= 30 and tape_wr >= 0.52)
        if tier < 4 and (gate_ok or tier_steps_done >= 2_200_000):
            if gate_ok: print(f">>> PROMOTING Tier {tier} -> Tier {tier+1} (WR={wr*100:.1f}%, hard={hard_wr*100:.0f}%, tape={tape_wr*100:.0f}%) <<<")
            else: msg = f"!! STEP-CAP PROMOTION (GATE FAILED): WR={wr*100:.1f}% hard={hard_wr*100:.0f}%({hard_n}) tape={tape_wr*100:.0f}%({tape_n}) !!"; print(msg); gate_failures.append(msg)
            tier += 1; tier_steps_done = 0; tier_outcomes = deque(maxlen=250); pool_idx += 1; fn = f"sp_{pool_idx:03d}.json"
            export_policy_json(model, str(sp_pool / fn)); pfsp_ema[fn] = 0.52; last_snap_step = model.num_timesteps; last_anchor_step = model.num_timesteps
        elif tier == 4 and (model.num_timesteps - last_snap_step >= 300_000) and (wr >= 0.50 or model.num_timesteps - last_snap_step >= 450_000):
            pool_idx += 1; fn = f"sp_{pool_idx:03d}.json"; export_policy_json(model, str(sp_pool / fn)); pfsp_ema[fn] = 0.52; last_snap_step = model.num_timesteps
            if anchor_idx < 4 and (model.num_timesteps - last_anchor_step >= 1_800_000):
                anchor_idx += 1; afn = f"anchor_{anchor_idx:02d}.json"; shutil.copy2(sp_pool / fn, sp_pool / afn); pfsp_ema[afn] = 0.52; last_anchor_step = model.num_timesteps
            for old in sorted(sp_pool.glob("sp_*.json"))[:-10]: old.unlink(missing_ok=True)
            print(f"Added PFSP snapshot {fn} (pool={len(list(sp_pool.glob('*.json')))})")

        env.reload_pool(compute_pfsp_weights(sp_pool, pfsp_ema))
        t_weights = [round(float((1.05 - tape_ema.get(i, 0.45)) ** 2), 4) for i in range(args.n_tapes)]
        env.reload_tapes(t_weights)
        state_path.write_text(json.dumps({"tier": tier, "pool_idx": pool_idx, "anchor_idx": anchor_idx, "pfsp_ema": pfsp_ema, "tape_ema": {str(k): round(v, 4) for k, v in tape_ema.items()}, "timesteps": int(model.num_timesteps)}), encoding="utf-8")
        sync_kaggle_out(args.out)

    env.close()
    dt_s = time.time() - t_start
    print(f"\nDONE! Saved Run #13 [obs-deadband] -> {args.out} ({dt_s/60:.1f} min, $0)")
    print(f"=== REWARD DECOMPOSITION PER EPISODE [obs-deadband] (eps={run_eps}) ===")
    if run_eps > 0:
        for k, tot in sorted(run_decomp.items(), key=lambda kv: -abs(kv[1])):
            print(f"  {k:13s}: {tot / run_eps:+.4f} / ep  (sum={tot:+.1f})")
    p_tot = max(1, run_poss.get("poss", 0))
    print(f"\n=== POSSESSION, CAP BINDS, FLIPS & DEATH RATES [obs-deadband] ===")
    print(f"  Poss={run_poss.get('poss',0)} | grabs/poss={run_poss.get('grabs',0)/p_tot:.3f} | throws/poss={run_poss.get('throws',0)/p_tot:.3f} | threats/ep={run_poss.get('threats',0)/max(1,run_eps):.2f}")
    print(f"  touchDeaths/ep={run_poss.get('touchDeaths',0)/max(1,run_eps):.3f} | koDeaths/ep={run_poss.get('koDeaths',0)/max(1,run_eps):.3f} | obs28Flips/ep={run_poss.get('obs28Flips',0)/max(1,run_eps):.2f}")
    print(f"  conc/ep={run_poss.get('goalsConc',0)/max(1,run_eps):.3f} | goals/ep={run_poss.get('goalsScored',0)/max(1,run_eps):.3f} | OTD/ep={run_poss.get('otd',0)/max(1,run_eps):.3f} | draws={run_poss.get('draws',0)} | def_geom_caps={run_caps.get('def_geom',0)}/{run_eps}")
    print(f"  End gate snapshot: WR={last_wr*100:.1f}% hard={last_hard*100:.0f}% tape={last_tape*100:.0f}%")
    print(f"\n=== CURRICULUM BUCKET HISTOGRAM (SIDE-SYMMETRIC!) [obs-deadband] ===")
    for bn, bd in sorted(run_buckets.items()):
        n = max(1, bd["n"])
        print(f"  {bn:12s}: n={bd['n']:6d} ({100*bd['n']/max(1,run_eps):5.1f}%) | WR={100*bd['w']/n:5.1f}% | goals_scored={bd['gs']} | opp_touch_deaths={bd['otd']} | goals_conceded={bd['gc']}")
    if gate_failures:
        for gf in gate_failures: print(" ", gf)

if __name__ == "__main__": main()
