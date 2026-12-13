from __future__ import annotations
import json, struct, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

LEFT, RIGHT, UP, DOWN, HEAVY, GRAPPLE = 1, 2, 4, 8, 16, 32
ACTION_TABLE = ([h | v | m for h in (0, LEFT, RIGHT) for v in (0, UP, DOWN) for m in (0, HEAVY, GRAPPLE)] + [h | v | HEAVY | GRAPPLE for h in (0, LEFT, RIGHT) for v in (0, UP, DOWN)])
OBS_SIZE = 44; REC_BYTES = OBS_SIZE * 4 + 16
STEP_DTYPE = np.dtype([("obs", "<f4", (OBS_SIZE,)), ("rew", "<f4"), ("done", "u1"), ("win", "i1"), ("mode", "u1"), ("opp_idx", "<i2"), ("tape_idx", "<i2"), ("cause", "u1"), ("ep_ticks", "<u2"), ("bucket", "u1"), ("side", "u1")])
assert STEP_DTYPE.itemsize == 192
MODE_NAMES = {0: "idle", 1: "easy", 2: "medium", 3: "hard", 4: "tape", 5: "selfplay", 6: "tapeboss", 7: "aggro"}

def _read_exact(stream, n: int) -> bytes:
    buf = bytearray(n); mv = memoryview(buf); got = 0
    while got < n:
        chunk = stream.read(n - got)
        if not chunk: raise RuntimeError("turbo_bridge closed")
        mv[got : got + len(chunk)] = chunk; got += len(chunk)
    return bytes(buf)

class WdbTurboVecEnv(VecEnv):
    def __init__(self, n_workers: int = 4, k_per_worker: int = 16, tier: int = 3, selfplay_dir: str = "models/selfplay_pool"):
        self.n_workers = n_workers; self.k_per_worker = k_per_worker; self.tier = tier; self.selfplay_dir = selfplay_dir; self.pool_names: list[str] = []
        super().__init__(n_workers * k_per_worker, spaces.Box(-5.0, 5.0, shape=(OBS_SIZE,), dtype=np.float32), spaces.Discrete(len(ACTION_TABLE)))
        bridge = Path(__file__).resolve().parent / "turbo_bridge.mjs"
        self.procs = [subprocess.Popen(["node", str(bridge), str(k_per_worker)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) for _ in range(n_workers)]
        self.pool = ThreadPoolExecutor(max_workers=n_workers); self._actions = None

    def set_tier(self, tier: int) -> None:
        self.tier = int(tier); msg = bytes([2, self.tier])
        for p in self.procs: p.stdin.write(msg); p.stdin.flush()

    def reload_pool(self, weights_map: dict[str, float]) -> None:
        d = Path(self.selfplay_dir); self.pool_names = sorted(f.name for f in d.glob("*.json")) if d.exists() else []
        payload = json.dumps({"dir": str(d), "weights": weights_map}).encode("utf-8"); msg = struct.pack("<BI", 3, len(payload)) + payload
        for p in self.procs: p.stdin.write(msg); p.stdin.flush()

    def reload_tapes(self, tape_weights: list[float]) -> None:
        payload = json.dumps(tape_weights).encode("utf-8"); msg = struct.pack("<BI", 6, len(payload)) + payload
        for p in self.procs: p.stdin.write(msg); p.stdin.flush()

    def pop_diagnostics(self) -> dict:
        def _do(idx):
            p = self.procs[idx]; p.stdin.write(b"\x07"); p.stdin.flush()
            return json.loads(_read_exact(p.stdout, struct.unpack("<I", _read_exact(p.stdout, 4))[0]).decode("utf-8"))
        parts = list(self.pool.map(_do, range(self.n_workers)))
        tot_eps = sum(x["eps"] for x in parts); decomp, buckets, caps, pstats = {}, {}, {}, {}
        for x in parts:
            for k, v in x["decomp"].items(): decomp[k] = decomp.get(k, 0.0) + float(v)
            for k, v in x.get("capBinds", {}).items(): caps[k] = caps.get(k, 0) + int(v)
            for k, v in x.get("possStats", {}).items(): pstats[k] = pstats.get(k, 0) + int(v)
            for bn, bd in x["buckets"].items():
                cur = buckets.setdefault(bn, {"n": 0, "w": 0, "gs": 0, "gc": 0, "otd": 0})
                for fk in cur: cur[fk] += int(bd.get(fk, 0))
        return {"eps": tot_eps, "decomp": decomp, "buckets": buckets, "capBinds": caps, "possStats": pstats}

    def reset(self):
        def _do(idx):
            p = self.procs[idx]; p.stdin.write(struct.pack("<BBI", 1, self.tier, 1000 + idx * 10007)); p.stdin.flush()
            return np.frombuffer(_read_exact(p.stdout, self.k_per_worker * REC_BYTES), dtype=STEP_DTYPE)["obs"].copy()
        return np.concatenate(list(self.pool.map(_do, range(self.n_workers))), axis=0)

    def step_async(self, actions: np.ndarray) -> None: self._actions = np.asarray(actions, dtype=np.uint8).reshape(self.n_workers, self.k_per_worker)

    def step_wait(self):
        def _do(idx):
            p = self.procs[idx]; p.stdin.write(b"\x04" + self._actions[idx].tobytes()); p.stdin.flush()
            return np.frombuffer(_read_exact(p.stdout, self.k_per_worker * REC_BYTES), dtype=STEP_DTYPE).copy()
        all_rec = np.concatenate(list(self.pool.map(_do, range(self.n_workers))), axis=0)
        obs, rews, dones = all_rec["obs"].copy(), all_rec["rew"].copy(), all_rec["done"].astype(bool)
        wins, modes, opp_idxs, tape_idxs, causes, ep_ticks, sides = all_rec["win"], all_rec["mode"], all_rec["opp_idx"], all_rec["tape_idx"], all_rec["cause"], all_rec["ep_ticks"], all_rec["side"]
        infos = [{} for _ in range(self.num_envs)]
        for i in np.flatnonzero(dones):
            w_raw, oi, ti = int(wins[i]), int(opp_idxs[i]), int(tape_idxs[i])
            infos[i] = {"win": 1.0 if w_raw == 1 else (0.0 if w_raw == 0 else None), "opp_mode": MODE_NAMES.get(int(modes[i]), "?"), "opp_tag": self.pool_names[oi] if (0 <= oi < len(self.pool_names)) else "", "tape_idx": ti, "cause": int(causes[i]), "ep_ticks": int(ep_ticks[i]), "side": "R" if int(sides[i]) == 1 else "B"}
        return obs, rews, dones, infos

    def close(self):
        for p in getattr(self, "procs", []):
            if p.poll() is None:
                try: p.stdin.write(b"\x05"); p.stdin.flush()
                except Exception: p.kill()
        if getattr(self, "pool", None): self.pool.shutdown(wait=False)
    def get_attr(self, attr_name, indices=None): return [None] * len(self._get_indices(indices))
    def set_attr(self, attr_name, value, indices=None): pass
    def env_method(self, method_name, *method_args, indices=None, **method_kwargs): return [None] * len(self._get_indices(indices))
    def env_is_wrapped(self, wrapper_class, indices=None): return [False] * len(self._get_indices(indices))
