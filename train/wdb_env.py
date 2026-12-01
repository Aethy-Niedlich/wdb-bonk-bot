from __future__ import annotations
import base64, json, math, os, random, subprocess
from pathlib import Path
import numpy as np
import gymnasium as gym
from gymnasium import spaces

TEAM_RED, TEAM_BLUE = 2, 3
LEFT, RIGHT, UP, DOWN, HEAVY, GRAPPLE = 1, 2, 4, 8, 16, 32
ACTION_TABLE = (
    [h | v | m for h in (0, LEFT, RIGHT) for v in (0, UP, DOWN) for m in (0, HEAVY, GRAPPLE)]
    + [h | v | HEAVY | GRAPPLE for h in (0, LEFT, RIGHT) for v in (0, UP, DOWN)]
)
OBS_SIZE = 30
HALF_W, WIDTH = 365.0, 730.0
BALL_MAX_V = 600.0
BALL_R = 12.5
PLAYER_R = 12.0
FLOOR_Y = 475.0
CEIL_Y = 5.0
NET_Y0 = 324.5
NET_LEFT_X = 22.5
NET_RIGHT_X = 707.5

GROUND_VMAX = 120.0
ACCEL_DV = 4.80
GRAV_FREE = 8.04
GRAV_UP = 3.24
BALL_GRAV = 120.0

JUMP_MODES = (
    ("up10",   -120.0, 0, 10,   0.0, UP),
    ("low_g",  -135.0, 2,  2, 620.0, UP | GRAPPLE),
    ("high_g", -145.0, 2, 24, 620.0, UP | GRAPPLE),
    ("super2", -280.0, 2,  2, 640.0, UP | HEAVY | GRAPPLE),
)

_TAPE_FILE = Path(__file__).resolve().parent.parent / "data" / "kickoff_tapes.json"
ALL_TAPES = json.loads(_TAPE_FILE.read_text(encoding="utf-8"))["tapes"] if _TAPE_FILE.exists() else []
SIM_TAPES = [t for t in ALL_TAPES if t.get("simVerified", True)]

_CLIP_GRID: dict[tuple[int, int], list[tuple[int, int, float, float, float, float, float, float, float, float]]] = {}
_KO_OPENERS: list[tuple[int, int]] = []
for _ti, _t in enumerate(ALL_TAPES):
    _traj = _t.get("traj") or []
    for _row in _traj:
        _fi, _px, _py, _pvx, _pvy, _bx, _by, _bvx, _bvy = _row
        if _fi < len(_t["canon"]) - 14:
            _key = (int(_bx // 60), int(_by // 60))
            _CLIP_GRID.setdefault(_key, []).append((_ti, int(_fi), _px, _py, _pvx, _pvy, _bx, _by, _bvx, _bvy))
    if _t.get("simVerified", True) and _traj:
        _b0 = _traj[0]
        if abs(_b0[5] - HALF_W) < 20.0 and abs(_b0[1] - 265.0) < 25.0:
            _cross = next((int(_r[0]) for _r in _traj if _r[0] <= 220 and _r[5] > 435.0 and _r[7] >= 200.0), None)
            if _cross is not None:
                _KO_OPENERS.append((_ti, min(len(_t["canon"]), max(60, _cross + 4))))

# Soft-promotion curriculum opponent mixes (Google AI Mode + handoff)
TIER_MIXES = {
    0: [("idle", 1.00)],
    1: [("easy", 0.80), ("idle", 0.20)],
    2: [("medium", 0.75), ("easy", 0.20), ("idle", 0.05)],
    3: [("hard", 0.45), ("tape", 0.25), ("medium", 0.20), ("easy", 0.10)],
    4: [("selfplay", 0.70), ("hard", 0.15), ("tape", 0.10), ("medium", 0.05)],
}


def mirror_bits(bits: int) -> int:
    rest = bits & ~(LEFT | RIGHT)
    if bits & LEFT:
        rest |= RIGHT
    if bits & RIGHT:
        rest |= LEFT
    return rest


def build_obs_py(state: dict, self_id: int, opp_id: int, mirror: bool) -> np.ndarray:
    b = state["ball"]
    d = state["discs"].get(str(self_id)) or {}
    o = state["discs"].get(str(opp_id)) or {}
    cx = (lambda x: WIDTH - x) if mirror else (lambda x: x)
    cvx = (lambda xv: -xv) if mirror else (lambda xv: xv)

    sx, sy = cx(d.get("x", 265.0)), d.get("y", 450.5)
    sxv, syv = cvx(d.get("xv", 0.0)), d.get("yv", 0.0)
    bx, by = cx(b["x"]), b["y"]
    bxv, byv = cvx(b["xv"]), b["yv"]
    ox = cx(o["x"]) if o.get("alive") else HALF_W
    oy = o["y"] if o.get("alive") else 250.0
    oxv = cvx(o.get("xv", 0.0)) if o.get("alive") else 0.0
    oyv = o.get("yv", 0.0) if o.get("alive") else 0.0

    vals = [
        (sx - HALF_W) / HALF_W, (sy - 250.0) / 250.0, sxv / 400.0, syv / 400.0,
        d.get("grappleMs", 5000.0) / 5000.0, d.get("stamina", 1000.0) / 1000.0,
        1.0 if d.get("onFloor", True) else 0.0, 1.0 if d.get("heavy") else 0.0, 1.0 if d.get("holdingBall") else 0.0,
        (bx - HALF_W) / HALF_W, (by - 250.0) / 250.0, bxv / BALL_MAX_V, byv / BALL_MAX_V,
        (bx - sx) / HALF_W, (by - sy) / 250.0, (bxv - sxv) / BALL_MAX_V, (byv - syv) / BALL_MAX_V,
        math.hypot(bx - sx, by - sy) / 400.0,
        (ox - HALF_W) / HALF_W, (oy - 250.0) / 250.0, oxv / 400.0, oyv / 400.0,
        1.0 if o.get("holdingBall") else 0.0, 1.0 if o.get("alive") else 0.0,
        (695.0 - bx) / WIDTH, (408.0 - by) / 500.0, (bx - 35.0) / WIDTH, (408.0 - by) / 500.0,
        1.0 if bx < HALF_W else 0.0, min(max(float(state.get("ftu", 0)), 0.0), 90.0) / 90.0,
    ]
    return np.clip(np.array(vals, dtype=np.float32), -5.0, 5.0)


class NumpyOppPolicy:
    def __init__(self, json_path: str):
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        self.action_table = list(data.get("actionTable") or ACTION_TABLE)
        self.layers = []
        for l in data["layers"]:
            w = np.frombuffer(base64.b64decode(l["w"]), dtype="<f4").reshape(l["out"], l["in"]).copy()
            b = np.frombuffer(base64.b64decode(l["b"]), dtype="<f4").copy()
            self.layers.append((w, b))

    def act(self, obs: np.ndarray) -> int:
        x = obs.astype(np.float32)
        for i, (w, b) in enumerate(self.layers):
            y = w @ x + b
            x = np.tanh(y) if i < len(self.layers) - 1 else y
        logits = x - np.max(x)
        probs = np.exp(logits)
        probs /= np.sum(probs)
        return int(np.random.choice(len(probs), p=probs))

    def act_bits(self, obs: np.ndarray) -> int:
        idx = self.act(obs)
        return self.action_table[idx] if idx < len(self.action_table) else 0


def _expected_ball_at(traj: list, frame_i: int) -> tuple[float, float] | None:
    if not traj:
        return None
    for idx, row in enumerate(traj):
        if row[0] >= frame_i:
            if idx == 0 or row[0] == frame_i:
                return row[5], row[6]
            prev = traj[idx - 1]
            span = max(1, row[0] - prev[0])
            a = (frame_i - prev[0]) / span
            return prev[5] + a * (row[5] - prev[5]), prev[6] + a * (row[6] - prev[6])
    return traj[-1][5], traj[-1][6]


def _in_net(x: float, y: float, whose: str) -> bool:
    if y < NET_Y0 - BALL_R * 0.5 or y > FLOOR_Y:
        return False
    if whose == "ours":
        return x <= NET_LEFT_X + BALL_R
    return x >= NET_RIGHT_X - BALL_R


def _sim_flight(bx: float, by: float, bvx: float, bvy: float, horizon_s: float = 1.6, dt: float = 1.0 / 30.0) -> list[tuple[float, float, float, float, float]]:
    path = [(0.0, bx, by, bvx, bvy)]
    x, y, vx, vy = bx, by, bvx, bvy
    n = max(1, int(round(horizon_s / dt)))
    for i in range(1, n + 1):
        t = i * dt
        vy += BALL_GRAV * dt
        x += vx * dt
        y += vy * dt
        if y > FLOOR_Y - BALL_R:
            y = FLOOR_Y - BALL_R
            if vy > 0: vy = 0.0
        elif y < CEIL_Y + BALL_R:
            y = CEIL_Y + BALL_R
            if vy < 0: vy = 0.0
        if y < NET_Y0:
            if x < NET_LEFT_X + BALL_R:
                x = NET_LEFT_X + BALL_R
                if vx < 0: vx = 0.0
            elif x > NET_RIGHT_X - BALL_R:
                x = NET_RIGHT_X - BALL_R
                if vx > 0: vx = 0.0
        path.append((t, x, y, vx, vy))
        if _in_net(x, y, "ours") or _in_net(x, y, "theirs"):
            break
    return path


def _brake_dir(vx: float) -> int:
    if vx > 4.0:
        return LEFT
    if vx < -4.0:
        return RIGHT
    return 0


class RuleBoss:
    """Verified-physics RuleBoss (zero-bounce, 120 ball grav, 500-cliff guard, kickoff openers + 102 Playbook)."""

    def __init__(self, enable_playbook: bool = True, rush_kickoff: bool = True, reaction_stride: int = 1):
        self.enable_playbook = enable_playbook
        self.rush_kickoff = rush_kickoff
        self.reaction_stride = max(1, reaction_stride)
        self.last_bits = 0
        self.hold_ticks = 0
        self.grab_start_dist = 0.0
        self.no_regrab_until = -1
        self.own_throw_until = -1
        self.jump: dict | None = None
        self.jump_t = 0
        self.last_jump_end = -99
        self.clip_idx: int | None = None
        self.clip_frame = 0
        self.ko_stop: int | None = None
        self.clip_cd = 0

    def reset(self) -> None:
        self.last_bits = 0
        self.hold_ticks = 0
        self.grab_start_dist = 0.0
        self.no_regrab_until = -1
        self.own_throw_until = -1
        self.jump = None
        self.jump_t = 0
        self.last_jump_end = -99
        self.clip_idx = None
        self.clip_frame = 0
        self.ko_stop = None
        self.clip_cd = 0

    def _ball_nearest(self, ox: float, oy: float, bx: float, by: float) -> bool:
        dist = math.hypot(bx - ox, by - oy)
        ball_d = dist - BALL_R
        if ball_d > 112.0 or dist < 32.0:
            return False
        other_d = min(
            max(0.0, FLOOR_Y - oy),
            max(0.0, 365.0 - ox),
            max(0.0, ox),
            max(0.0, oy - CEIL_Y),
        )
        return ball_d <= other_d - 4.0

    def _safe_perpendicular_grab(self, ox: float, oy: float, ovx: float, ovy: float, flight: list, t0_idx: int, still: bool) -> bool:
        _, bx0, by0, bvx0, bvy0 = flight[min(t0_idx, len(flight) - 1)]
        dist0 = math.hypot(bx0 - ox, by0 - oy)
        if still:
            return dist0 >= 32.0
        rad_v = ((bx0 - ox) * (bvx0 - ovx) + (by0 - oy) * (bvy0 - ovy)) / max(1.0, dist0)
        if rad_v < -180.0 and dist0 < 76.0:
            return False
        if dist0 < 40.0 and rad_v < -65.0:
            return False

        in_air = oy < 462.5 - 8.0
        mx, my, vx, vy = ox, oy, ovx, ovy
        dt = 1.0 / 30.0
        end = min(len(flight), t0_idx + 10)
        for i in range(t0_idx + 1, end):
            _, bx, by, _, _ = flight[i]
            if in_air:
                vy += GRAV_FREE
                my = min(463.0, my + vy * dt)
                if my >= 462.5:
                    vy = 0.0
                    in_air = False
            mx = max(12.0, min(353.0, mx + vx * dt))
            gap = math.hypot(bx - mx, by - my) - (PLAYER_R + BALL_R)
            if gap < 5.5:
                return False
        return True

    def _sim_motion(self, ox: float, oy: float, ovx: float, ovy: float, flight: list, h: int, hold_ticks: int, jump_spec: tuple | None = None) -> tuple[float, float, float]:
        on_floor = oy >= 462.5 - 8.0
        vx, vy, mx, my = ovx, ovy, ox, oy
        if jump_spec is not None and on_floor:
            vy = jump_spec[1]
            on_floor = False
        dt = 1.0 / 30.0
        touch = PLAYER_R + BALL_R
        min_c = math.hypot(flight[0][1] - mx, flight[0][2] - my) - touch
        limit = min(len(flight), 26)
        hut = jump_spec[3] if jump_spec else 0
        for i in range(1, limit):
            _, bx, by, _, _ = flight[i]
            if i <= hold_ticks and h != 0:
                vx += h * ACCEL_DV
            elif h == 0:
                if vx > 0: vx = max(0.0, vx - ACCEL_DV)
                elif vx < 0: vx = min(0.0, vx + ACCEL_DV)
            if on_floor:
                vx = max(-GROUND_VMAX, min(GROUND_VMAX, vx))
            mx = max(12.0, min(353.0, mx + vx * dt))
            if not on_floor:
                vy += GRAV_UP if (jump_spec and i <= hut) else GRAV_FREE
                my = my + vy * dt
                if my >= 462.5:
                    my, vy, on_floor = 463.0, 0.0, True
                elif my < 17.0:
                    my, vy = 17.0, 0.0
            c = math.hypot(bx - mx, by - my) - touch
            if c < min_c:
                min_c = c
        return min_c, mx, my

    def _plan_intercept_jump(self, ox: float, oy: float, ovx: float, flight: list, stamina: float, deadline: float, still: bool) -> dict | None:
        kill_m = 4.0 if still else 8.5
        touch = PLAYER_R + BALL_R
        dt = 1.0 / 30.0
        best = None
        for idx_j, (jname, vy0, bt, hut, min_st, jbits) in enumerate(JUMP_MODES):
            if stamina < min_st:
                continue
            for dir_h in (0, -1, 1):
                mx, my, vx, vy = ox, oy, ovx, vy0
                min_c = 1e9
                found = None
                limit = min(len(flight), 42)
                for i in range(1, limit):
                    t, bx, by, _, _ = flight[i]
                    if t > deadline:
                        break
                    if i > bt and dir_h != 0:
                        vx += dir_h * ACCEL_DV
                    mx = max(12.0, min(353.0, mx + vx * dt))
                    vy += GRAV_UP if i <= hut else GRAV_FREE
                    my += vy * dt
                    if my >= 462.5:
                        break
                    if my < 17.0:
                        my, vy = 17.0, 0.0
                    if jname == "super2" and by > 380.0 and i > 6:
                        continue
                    dist = math.hypot(bx - mx, by - my)
                    c = dist - touch
                    if c < kill_m:
                        break
                    if c < min_c:
                        min_c = c
                    if i >= bt + 3:
                        ball_d = dist - BALL_R
                        other_d = min(max(0.0, FLOOR_Y - my), max(0.0, 365.0 - mx), max(0.0, mx), max(0.0, my - CEIL_Y))
                        if ball_d <= 110.0 and dist >= (32.0 if still else 42.0) and ball_d <= other_d - 4.0:
                            if self._safe_perpendicular_grab(mx, my, vx, vy, flight, i, still):
                                above_bonus = -0.10 if my < by - 35.0 else 0.0
                                found = (t, above_bonus)
                                break
                if found is None:
                    continue
                t_catch, above_bonus = found
                cost = t_catch + idx_j * 0.03 + (0.01 if dir_h != 0 else 0.0) + above_bonus
                if best is None or cost < best["cost"]:
                    best = {
                        "type": jname, "vy0": vy0, "boost_ticks": bt, "hold_up_ticks": hut,
                        "init_bits": jbits, "dir_h": dir_h, "t": t_catch, "cost": cost,
                    }
        return best

    def _air_steer(self, ox: float, oy: float, ovx: float, ovy: float, flight: list, still: bool, hold_up: bool = False) -> int:
        kill_m = 4.0 if still else 8.5
        touch = PLAYER_R + BALL_R
        dt = 1.0 / 30.0
        limit = min(len(flight), 16)
        best_h, best_sc = 0, -1e9
        for h in (0, -1, 1):
            x, y, vx, vy = ox, oy, ovx, ovy
            min_c = 1e9
            sc = None
            for i in range(1, limit):
                t, bx, by, _, _ = flight[i]
                if h != 0:
                    vx += h * ACCEL_DV
                vy += GRAV_UP if hold_up else GRAV_FREE
                x = max(12.0, min(353.0, x + vx * dt))
                y = min(463.0, y + vy * dt)
                d = math.hypot(bx - x, by - y)
                min_c = min(min_c, d - touch)
                if min_c < kill_m:
                    break
                ball_d = d - BALL_R
                other_d = min(max(0.0, FLOOR_Y - y), max(0.0, 365.0 - x), max(0.0, x), max(0.0, y - CEIL_Y))
                if sc is None and ball_d <= 110.0 and d >= 42.0 and ball_d <= other_d - 4.0:
                    if self._safe_perpendicular_grab(x, y, vx, vy, flight, i, still):
                        sc = 500.0 - 100.0 * t
            if min_c < kill_m:
                continue
            if sc is None:
                _, bx_e, by_e, _, _ = flight[limit - 1]
                target_y = max(40.0, by_e - 60.0)
                sc = -math.hypot(bx_e - x, target_y - y) * 0.5 + min(min_c, 40.0) * 0.4
            if sc > best_sc:
                best_sc = sc
                best_h = h
        return best_h

    def _release_value(self, bx: float, by: float, bvx: float, bvy: float, me_x: float, me_y: float, me_vx: float, me_vy: float, ex: float, ey: float) -> float:
        touch = PLAYER_R + BALL_R
        v = -100.0
        crossed = False
        dt = 1.0 / 30.0
        mx, my, mvx, mvy = me_x, me_y, me_vx, me_vy
        in_air = my < 462.5 - 8.0
        for t, qx, qy, qvx, qvy in _sim_flight(bx, by, bvx, bvy, 1.5, dt):
            if t > 0:
                if mvx > 0: mvx = max(0.0, mvx - ACCEL_DV)
                elif mvx < 0: mvx = min(0.0, mvx + ACCEL_DV)
                mx = max(12.0, min(353.0, mx + mvx * dt))
                if in_air:
                    mvy += GRAV_FREE
                    my = min(463.0, my + mvy * dt)
                    if my >= 462.5: in_air, mvy = False, 0.0
            if _in_net(qx, qy, "ours"):
                return -1000.0
            if t < 0.9 and math.hypot(qx - mx, qy - my) - touch < 10.0:
                return -1000.0
            if _in_net(qx, qy, "theirs"):
                return max(v, 1000.0 - t * 100.0)
            if qx > 385.0:
                if not crossed:
                    crossed = True
                    v = max(v, 100.0)
                if qx > 460.0 and math.hypot(qvx, qvy) > 150.0:
                    v = max(v, 320.0)
                sp = math.hypot(qvx, qvy)
                d_e = math.hypot(qx - ex, qy - ey)
                if d_e < 65.0:
                    v = max(v, 320.0 + 500.0 * (1.0 - d_e / 65.0) * (1.0 - min(1.0, t / 0.7)) * min(1.0, sp / 250.0))
            elif crossed:
                return v - 200.0
        return v

    def _plan_release(self, ox: float, oy: float, ovx: float, ovy: float, bx: float, by: float, bvx: float, bvy: float, ex: float, ey: float) -> tuple[float, float]:
        rx, ry = bx - ox, by - oy
        r = math.hypot(rx, ry) or 1.0
        w = (rx * (bvy - ovy) - ry * (bvx - ovx)) / (r * r)
        th0 = math.atan2(ry, rx)
        now_v = self._release_value(bx, by, bvx, bvy, ox, oy, ovx, ovy, ex, ey)
        best_v = now_v
        for t in (0.06, 0.12, 0.20, 0.30, 0.42, 0.55):
            th = th0 + w * t
            mx = max(12.0, min(353.0, ox + ovx * t))
            my = min(463.0, oy + ovy * t + 120.0 * t * t)
            fbx = mx + r * math.cos(th)
            fby = my + r * math.sin(th)
            fbvx = ovx - math.sin(th) * w * r
            fbvy = ovy + math.cos(th) * w * r
            v = self._release_value(fbx, fby, fbvx, fbvy, mx, my, ovx, ovy, ex, ey) - 140.0 * t
            if v > best_v:
                best_v = v
        return now_v, best_v

    def _safety_layer(self, ox: float, oy: float, ovx: float, ovy: float, flight: list, bits: int, stamina: float, still: bool, step_num: int) -> int:
        on_floor = oy >= 462.5 - 8.0
        h = (1 if (bits & RIGHT) else 0) - (1 if (bits & LEFT) else 0)
        kill_m = 4.0 if still else 10.0
        planned, _, _ = self._sim_motion(ox, oy, ovx, ovy, flight, h, hold_ticks=10)
        if planned >= kill_m and not (ox < 57.0 and h < 0):
            return bits

        _, bx0, _, _, _ = flight[0]
        away = -1 if bx0 > ox else 1
        cands = []
        seen = set()
        for hh in (0, away, -away):
            if hh in seen:
                continue
            seen.add(hh)
            c, _, _ = self._sim_motion(ox, oy, ovx, ovy, flight, hh, hold_ticks=26)
            if hh < 0 and ox < 60.0 and bx0 > ox:
                c -= 22.0
            cands.append((c, hh))
        best_c, best_h = max(cands, key=lambda x: x[0])

        if on_floor and best_c < kill_m + 10.0 and step_num - self.last_jump_end > 8:
            best_j = None
            for spec in JUMP_MODES[:2]:
                jname, vy0, bt, hut, min_st, jbits = spec
                if stamina < min_st:
                    continue
                for hh in (0, away, -away):
                    jc, _, _ = self._sim_motion(ox, oy, ovx, ovy, flight, hh, hold_ticks=18, jump_spec=spec)
                    if jc > best_c + 3.0 and (best_j is None or jc > best_j[0]):
                        best_j = (jc, spec, hh)
            if best_j is not None:
                jc, (jname, vy0, bt, hut, min_st, jbits), hh = best_j
                self.jump = {"type": jname, "vy0": vy0, "boost_ticks": bt, "hold_up_ticks": hut, "init_bits": jbits, "dir_h": hh, "grab": True}
                self.jump_t = 1
                return jbits

        if best_c > planned or (ox < 57.0 and h < 0):
            if best_h == 0:
                return _brake_dir(ovx)
            return LEFT if best_h < 0 else RIGHT
        return bits

    def act(self, state: dict, opp_id: int, self_id: int, step_num: int) -> int:
        o = state["discs"].get(str(opp_id))
        if not o or not o.get("alive", True):
            self.reset()
            return 0
        if self.reaction_stride > 1 and (step_num % self.reaction_stride != 0) and not o.get("holdingBall"):
            return self.last_bits
        bits_out = self._act_core(state, o, self_id, step_num)
        self.last_bits = bits_out
        return bits_out

    def _act_core(self, state: dict, o: dict, self_id: int, step_num: int) -> int:
        e = state["discs"].get(str(self_id)) or {}
        b = state["ball"]
        is_red = o.get("team") == TEAM_RED
        cx = (lambda x: WIDTH - x) if is_red else (lambda x: x)
        cvx = (lambda v: -v) if is_red else (lambda v: v)

        ox, oy = cx(o["x"]), o["y"]
        ovx, ovy = cvx(o["xv"]), o["yv"]
        bx, by = cx(b["x"]), b["y"]
        bvx, bvy = cvx(b["xv"]), b["yv"]
        ex = cx(e.get("x", 465.0)) if e.get("alive") else 520.0
        ey = e.get("y", 463.0) if e.get("alive") else 463.0
        stamina = o.get("stamina", 1000.0)
        on_floor = oy >= 462.5 - 8.0
        holding = o.get("holdingBall", False)
        dist = math.hypot(bx - ox, by - oy)

        # 1. THROW mode
        if holding:
            if self.hold_ticks == 0:
                self.grab_start_dist = dist
            self.hold_ticks += 1
            self.jump = None
            if dist > 154.0 or (self.hold_ticks > 6 and dist > self.grab_start_dist + 35.0):
                self.hold_ticks = 0
                return 0

            def _do_release(move_bits: int = 0) -> int:
                self.hold_ticks = 0
                self.no_regrab_until = step_num + 12
                self.own_throw_until = step_num + 45
                return mirror_bits(move_bits) if is_red else move_bits

            rad_v = ((bx - ox) * (bvx - ovx) + (by - oy) * (bvy - ovy)) / max(1.0, dist)
            ball_spd = math.hypot(bvx, bvy)
            if (dist < 38.0 and rad_v < -25.0) or dist < 30.0:
                esc = (RIGHT if bx < ox else LEFT) | (UP if (by > oy and oy < 452.0) else 0)
                return _do_release(esc)

            now_v, best_v = self._plan_release(ox, oy, ovx, ovy, bx, by, bvx, bvy, ex, ey)
            if self.hold_ticks >= 3 and (now_v >= 650.0 or (now_v >= 280.0 and bvx >= 250.0 and now_v >= best_v - 30.0)):
                return _do_release(0)
            if self.hold_ticks >= 16 and now_v >= 160.0 and bvx >= 210.0:
                return _do_release(0)
            if self.hold_ticks >= 28 and now_v >= 90.0 and bvx >= 150.0:
                return _do_release(0)
            if self.hold_ticks >= 24 and ball_spd < 70.0 and dist >= 44.0 and rad_v > -15.0 and now_v > -900.0:
                return _do_release(0)
            if (stamina <= 560.0 or self.hold_ticks > 55) and now_v > -900.0:
                return _do_release(0)
            if stamina <= 525.0 or self.hold_ticks > 80:
                esc = (RIGHT if bx < ox else LEFT) | (UP if (by > oy and oy < 452.0) else 0)
                return _do_release(esc)

            if ox < 80.0:
                bits = RIGHT | GRAPPLE
                if oy < 452.0:
                    bits |= UP
            else:
                dx, dy = bx - ox, by - oy
                cross = dx * bvy - dy * bvx
                if ball_spd < 45.0 or abs(cross) < 1e-2:
                    px, py = (-dy, dx) if bx >= ox else (dy, -dx)
                    if by > 410.0:
                        px, py = 1.0, -1.0
                else:
                    px, py = (-dy, dx) if cross >= 0 else (dy, -dx)
                bits = GRAPPLE
                if not (px < 0 and ox < 85.0):
                    bits |= LEFT if px < 0 else RIGHT
                if py < 0 and oy < 452.0:
                    bits |= UP
                elif py > 0 and by < oy - 20.0 and oy < 395.0:
                    bits |= DOWN
            return mirror_bits(bits) if is_red else bits

        self.hold_ticks = 0
        flight = _sim_flight(bx, by, bvx, bvy, 1.6, 1.0 / 30.0)
        still = (step_num < 90 and math.hypot(bvx, bvy) < 40.0)
        own_throw_flying = (step_num < self.no_regrab_until) or (step_num < self.own_throw_until and bvx > 55.0)
        ball_nearest = self._ball_nearest(ox, oy, bx, by)
        min_d_req = 32.0 if (still or math.hypot(bvx, bvy) <= 120.0) else 42.0

        # 0. Kickoff opener clip (no c_safe f=12 false-abort!)
        if self.rush_kickoff and step_num == 0 and self.clip_idx is None and _KO_OPENERS:
            self.clip_idx, self.ko_stop = random.choice(_KO_OPENERS)
            self.clip_frame = 0

        if self.clip_cd > 0:
            self.clip_cd -= 1

        # 1b. Active Playbook / Kickoff replay
        if self.clip_idx is not None:
            tape = ALL_TAPES[self.clip_idx]
            exp = _expected_ball_at(tape.get("traj"), self.clip_frame)
            stop_lim = self.ko_stop if self.ko_stop is not None else len(tape["canon"])
            if self.clip_frame >= stop_lim or (exp is not None and math.hypot(bx - exp[0], by - exp[1]) > 50.0):
                self.clip_idx = None
                self.ko_stop = None
                self.clip_cd = 15
            else:
                cb = tape["canon"][self.clip_frame]
                self.clip_frame += 1
                if (self.ko_stop is None) and not (cb & GRAPPLE):
                    h_c = (1 if (cb & RIGHT) else 0) - (1 if (cb & LEFT) else 0)
                    c_safe, _, _ = self._sim_motion(ox, oy, ovx, ovy, flight, h_c, hold_ticks=4)
                    if c_safe < 4.0:
                        self.clip_idx = None
                        self.clip_cd = 20
                if self.clip_idx is not None:
                    return mirror_bits(cb) if is_red else cb

        if self.enable_playbook and self.clip_cd == 0 and _CLIP_GRID and step_num >= 50 and step_num % 2 == 0 and stamina >= 680.0 and dist <= 200.0 and not own_throw_flying:
            bucket = _CLIP_GRID.get((int(bx // 60), int(by // 60)))
            if bucket:
                best_hit = None
                best_sc = 1e9
                for ti, fi, cpx, cpy, cpvx, cpvy, cbx, cby, cbvx, cbvy in bucket:
                    dp = math.hypot(ox - cpx, oy - cpy)
                    db = math.hypot(bx - cbx, by - cby)
                    if dp < 20.0 and db < 20.0 and abs(ovx - cpvx) < 70.0 and abs(bvx - cbvx) < 75.0 and abs(bvy - cbvy) < 75.0:
                        if dp + db < best_sc:
                            best_sc = dp + db
                            best_hit = (ti, fi)
                if best_hit is not None:
                    self.clip_idx, self.clip_frame = best_hit
                    self.ko_stop = None
                    cb = ALL_TAPES[self.clip_idx]["canon"][self.clip_frame]
                    self.clip_frame += 1
                    return mirror_bits(cb) if is_red else cb

        # 2. Fallback kickoff contest
        if self.rush_kickoff and not _KO_OPENERS and step_num < 38 and still and self.jump is None and not own_throw_flying:
            if step_num < 18:
                return mirror_bits(RIGHT) if is_red else RIGHT
            if on_floor and step_num == 18 and stamina >= 620.0:
                jname, vy0, bt, hut, _, jbits = JUMP_MODES[2]
                self.jump = {"type": jname, "vy0": vy0, "boost_ticks": bt, "hold_up_ticks": hut, "init_bits": jbits, "dir_h": 1, "grab": True}
                self.jump_t = 1
                return mirror_bits(jbits | RIGHT) if is_red else (jbits | RIGHT)

        # 3. Mid-JUMP
        if self.jump is not None:
            j = self.jump
            self.jump_t += 1
            bt = j["boost_ticks"]
            hut = j["hold_up_ticks"]
            bits = 0
            hold_up = (self.jump_t <= hut)
            if self.jump_t <= bt:
                bits = j["init_bits"]
                if j["dir_h"] != 0 and j["type"] in ("super2", "high_g"):
                    bits |= RIGHT if j["dir_h"] > 0 else LEFT
            else:
                if hold_up:
                    bits |= UP
                if not on_floor:
                    if j.get("grab", True) and not own_throw_flying and self.jump_t > bt + 2 and ball_nearest and dist >= min_d_req and stamina >= 540.0:
                        if self._safe_perpendicular_grab(ox, oy, ovx, ovy, flight, 0, still):
                            self.jump = None
                            self.last_jump_end = step_num
                            return mirror_bits(GRAPPLE) if is_red else GRAPPLE
                    h_air = self._air_steer(ox, oy, ovx, ovy, flight, still, hold_up)
                    if h_air < 0: bits |= LEFT
                    elif h_air > 0: bits |= RIGHT
            if (on_floor and self.jump_t > bt + 4) or self.jump_t > 60:
                self.jump = None
                self.last_jump_end = step_num
            return mirror_bits(bits) if is_red else bits

        # 4. Airborne catch
        if not on_floor and (bx <= 385.0 or step_num < 75) and ball_nearest and dist >= min_d_req and not own_throw_flying and stamina >= 540.0:
            if self._safe_perpendicular_grab(ox, oy, ovx, ovy, flight, 0, still):
                return mirror_bits(GRAPPLE) if is_red else GRAPPLE

        # 5. Defense / Goalie intercept planning
        hit_goal_pt = next(((t, qx, qy) for t, qx, qy, _, _ in flight if _in_net(qx, qy, "ours")), None)
        ours = (bx <= 380.0) or (step_num < 50)
        on_their_rope = (not ours) and (math.hypot(ex - bx, ey - by) < 140.0) and dist > 160.0

        if on_floor and not own_throw_flying and not on_their_rope and (ours or hit_goal_pt is not None or (bx <= 380.0 and bvx < -40.0)) and step_num - self.last_jump_end > 8:
            deadline = (hit_goal_pt[0] - 0.03) if hit_goal_pt is not None else 1.4
            plan = self._plan_intercept_jump(ox, oy, ovx, flight, stamina, deadline, still)
            if plan is not None:
                self.jump = {**plan, "grab": True}
                self.jump_t = 1
                return mirror_bits(plan["init_bits"]) if is_red else plan["init_bits"]

        if hit_goal_pt is not None:
            cross_pt = next(((t, qx, qy) for t, qx, qy, _, _ in flight if 90.0 <= qx <= 260.0), hit_goal_pt)
            spot_x = max(75.0, min(280.0, cross_pt[1]))
            if on_floor and cross_pt[2] > 370.0 and cross_pt[0] <= 0.48 and abs(ox - spot_x) < 70.0 and step_num - self.last_jump_end > 8:
                spec = JUMP_MODES[1] if stamina >= 620.0 else JUMP_MODES[0]
                jc, _, _ = self._sim_motion(ox, oy, ovx, ovy, flight, 0, 12, jump_spec=spec)
                if jc >= 8.0:
                    jname, vy0, bt, hut, _, jbits = spec
                    self.jump = {"type": jname, "vy0": vy0, "boost_ticks": bt, "hold_up_ticks": hut, "init_bits": jbits, "dir_h": 0, "grab": True}
                    self.jump_t = 1
                    return mirror_bits(jbits) if is_red else jbits
        elif ours and step_num >= self.own_throw_until:
            spot_x = max(75.0, min(315.0, bx - 55.0))
        else:
            spot_x = 190.0

        if on_floor:
            dx_spot = spot_x - ox
            want_v = max(-GROUND_VMAX, min(GROUND_VMAX, dx_spot * 2.2))
            if abs(dx_spot) < 8.0 and abs(ovx) < 8.0: bits = 0
            elif want_v > ovx + 6.0: bits = RIGHT
            elif want_v < ovx - 6.0: bits = LEFT
            else: bits = 0
        else:
            h_air = self._air_steer(ox, oy, ovx, ovy, flight, still, False)
            bits = LEFT if h_air < 0 else (RIGHT if h_air > 0 else 0)

        bits = self._safety_layer(ox, oy, ovx, ovy, flight, bits, stamina, still, step_num)
        return mirror_bits(bits) if is_red else bits


class WdbGymEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, tier: int = 3, max_steps: int = 1200, selfplay_dir: str = "", pool_weights_file: str = "", force_opp_mode: str = ""):
        super().__init__()
        self.tier = tier
        self.max_steps = max_steps
        self.selfplay_dir = selfplay_dir
        self.pool_weights_file = pool_weights_file
        self.force_opp_mode = force_opp_mode
        self.pool_cache: dict[str, tuple[float, NumpyOppPolicy]] = {}
        self.weights_cache: tuple[float, dict[str, float]] = (0.0, {})
        self.opp_net: NumpyOppPolicy | None = None
        self.opp_tag: str = ""

        self.easy_boss = RuleBoss(enable_playbook=False, rush_kickoff=False, reaction_stride=3)
        self.med_boss = RuleBoss(enable_playbook=False, rush_kickoff=False, reaction_stride=1)
        self.hard_boss = RuleBoss(enable_playbook=True, rush_kickoff=True, reaction_stride=1)
        self.active_boss = self.hard_boss
        self.opp_mode = "hard"
        self.opp_tape = None
        self.opp_tape_broken = False

        self.action_space = spaces.Discrete(len(ACTION_TABLE))
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(OBS_SIZE,), dtype=np.float32)

        bridge_path = Path(__file__).resolve().parent / "bridge.mjs"
        self.proc = subprocess.Popen(
            ["node", str(bridge_path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )
        self.state = None
        self.steps = 0
        self.self_id = 1
        self.opp_id = 0
        self.self_team = TEAM_BLUE
        self.opp_team = TEAM_RED
        self.mirror = False
        self.prev_action = 0

    def set_tier(self, tier: int) -> None:
        self.tier = int(tier)

    def _pick_pfsp_opp(self) -> tuple[NumpyOppPolicy | None, str]:
        if not self.selfplay_dir or not os.path.isdir(self.selfplay_dir):
            return None, ""
        files = sorted(Path(self.selfplay_dir).glob("*.json"))
        if not files:
            return None, ""
        weights_map: dict[str, float] = {}
        if self.pool_weights_file and os.path.exists(self.pool_weights_file):
            try:
                mt = os.path.getmtime(self.pool_weights_file)
                if mt > self.weights_cache[0]:
                    self.weights_cache = (mt, json.loads(Path(self.pool_weights_file).read_text(encoding="utf-8")))
                weights_map = self.weights_cache[1]
            except Exception:
                pass
        w_list = [max(0.05, float(weights_map.get(f.name, 1.0))) for f in files]
        chosen = random.choices(files, weights=w_list, k=1)[0]
        p = str(chosen)
        mt = os.path.getmtime(p)
        cached = self.pool_cache.get(p)
        if not cached or mt > cached[0]:
            self.pool_cache[p] = (mt, NumpyOppPolicy(p))
        return self.pool_cache[p][1], chosen.name

    def _rpc(self, payload: dict) -> dict:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Node physics bridge closed")
        res = json.loads(line)
        if not res.get("ok"):
            raise RuntimeError(res.get("error", "bridge error"))
        return res

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            random.seed(int(seed) ^ os.getpid())
        self.steps = 0
        self.prev_action = 0
        self.mirror = bool(random.getrandbits(1))
        self.self_team = TEAM_RED if self.mirror else TEAM_BLUE
        self.opp_team = TEAM_BLUE if self.mirror else TEAM_RED
        self.self_id = 0 if self.self_team == TEAM_RED else 1
        self.opp_id = 1 - self.self_id

        self.easy_boss.reset()
        self.med_boss.reset()
        self.hard_boss.reset()
        self.opp_tape = None
        self.opp_tape_broken = False
        self.opp_tag = ""

        if self.force_opp_mode:
            mode = self.force_opp_mode
        else:
            mix = TIER_MIXES.get(self.tier, TIER_MIXES[4])
            modes, probs = zip(*mix)
            mode = random.choices(modes, weights=probs, k=1)[0]

        if mode == "selfplay":
            sp, tag = self._pick_pfsp_opp()
            if sp is not None:
                self.opp_net = sp
                self.opp_tag = tag
            else:
                mode = "hard"

        if mode == "tape" and not SIM_TAPES:
            mode = "hard"
        if mode == "tape":
            self.opp_tape = random.choice(SIM_TAPES)
            self.active_boss = self.hard_boss
        elif mode == "easy":
            self.active_boss = self.easy_boss
        elif mode == "medium":
            self.active_boss = self.med_boss
        else:
            self.active_boss = self.hard_boss

        self.opp_mode = mode
        res = self._rpc({
            "cmd": "reset",
            "players": [{"id": 0, "team": TEAM_RED}, {"id": 1, "team": TEAM_BLUE}],
            "seed": seed or random.randint(1, 999999),
            "selfId": self.self_id,
            "oppId": self.opp_id,
            "mirror": self.mirror,
        })
        self.state = res["state"]
        return np.array(res["obs"], dtype=np.float32), {}

    def step(self, action: int):
        self.steps += 1
        prev_state = self.state
        raw_bits = ACTION_TABLE[int(action)]
        bot_bits = mirror_bits(raw_bits) if self.mirror else raw_bits

        if self.opp_mode == "idle":
            opp_bits = 0
        elif self.opp_mode == "selfplay" and self.opp_net is not None:
            opp_obs = build_obs_py(self.state, self.opp_id, self.self_id, not self.mirror)
            opp_raw = self.opp_net.act_bits(opp_obs)
            opp_bits = mirror_bits(opp_raw) if (not self.mirror) else opp_raw
        elif self.opp_mode == "tape" and not self.opp_tape_broken and self.opp_tape is not None and (self.steps - 1) < len(self.opp_tape["canon"]):
            tape_raw = self.opp_tape["canon"][self.steps - 1]
            opp_bits = mirror_bits(tape_raw) if (self.opp_team == TEAM_RED) else tape_raw
        else:
            opp_bits = self.active_boss.act(self.state, self.opp_id, self.self_id, self.steps - 1)

        res = self._rpc({
            "cmd": "step",
            "actions": {str(self.self_id): bot_bits, str(self.opp_id): opp_bits},
            "frames": 1,
        })
        self.state = res["state"]
        winner = res["winner"]

        if self.opp_mode == "tape" and not self.opp_tape_broken and self.opp_tape is not None:
            exp = _expected_ball_at(self.opp_tape.get("traj"), self.steps - 1)
            if exp is not None:
                bn = self.state["ball"]
                bx_c = (WIDTH - bn["x"]) if (self.opp_team == TEAM_RED) else bn["x"]
                if math.hypot(bx_c - exp[0], bn["y"] - exp[1]) > 55.0:
                    self.opp_tape_broken = True

        reward = self._compute_reward(prev_state, self.state, int(action), winner)
        terminated = winner is not None
        truncated = self.steps >= self.max_steps
        info = {}
        if terminated or truncated:
            info["win"] = 1.0 if winner == self.self_team else (0.0 if winner == self.opp_team else None)
            info["opp_mode"] = self.opp_mode
            info["opp_tag"] = self.opp_tag
        return np.array(res["obs"], dtype=np.float32), reward, terminated, truncated, info

    def _compute_reward(self, prev: dict, curr: dict, action: int, winner: int | None) -> float:
        r = 0.0
        me_prev = prev["discs"].get(str(self.self_id)) or {}
        me_curr = curr["discs"].get(str(self.self_id)) or {}
        b_curr = curr["ball"]
        canon_vx = -b_curr["xv"] if self.mirror else b_curr["xv"]
        canon_bx = (WIDTH - b_curr["x"]) if self.mirror else b_curr["x"]
        canon_sx = (WIDTH - me_curr.get("x", 265.0)) if self.mirror else me_curr.get("x", 265.0)
        raw_bits = ACTION_TABLE[action]

        if not me_curr.get("alive") and me_prev.get("alive"):
            r -= 2.5
        if winner == self.self_team:
            r += 5.0
        elif winner == self.opp_team and me_curr.get("alive"):
            r -= 2.0

        if me_curr.get("alive"):
            dist = math.hypot(b_curr["x"] - me_curr["x"], b_curr["y"] - me_curr["y"])
            ball_speed = math.hypot(b_curr["xv"], b_curr["yv"])

            if dist < 38.0 and not me_curr.get("holdingBall"):
                r -= 0.025

            if me_curr.get("holdingBall"):
                if not me_prev.get("holdingBall"):
                    r += 0.12 if canon_vx >= -100.0 else 0.04
                r += 0.03 * max(0.0, canon_vx / BALL_MAX_V)
                if canon_bx < HALF_W and canon_vx > 50.0:
                    r += 0.01
            elif me_prev.get("holdingBall") and canon_vx > 180.0:
                r += 0.40 * min(1.5, canon_vx / BALL_MAX_V)
            else:
                if canon_bx <= HALF_W + 30.0:
                    d_prev = math.hypot(
                        prev["ball"]["x"] - me_prev.get("x", me_curr["x"]),
                        prev["ball"]["y"] - me_prev.get("y", me_curr["y"]),
                    )
                    if dist > 70.0 and ball_speed < 480.0:
                        r += 0.004 * max(-3.0, min(3.0, d_prev - dist))
                    if dist > 95.0:
                        r -= 0.008
                else:
                    if canon_bx > HALF_W + 60.0 and canon_vx < 90.0:
                        if 115.0 <= canon_sx <= 260.0:
                            r += 0.002
                        elif canon_sx > 315.0:
                            r -= 0.003
                    if canon_sx < 90.0 and canon_vx >= 0.0:
                        r -= 0.004

                if (raw_bits & HEAVY) and dist > 95.0:
                    r -= 0.005

        if canon_bx > HALF_W:
            r += 0.008 * max(0.0, canon_vx / BALL_MAX_V)

        self.prev_action = action
        return float(r)

    def close(self):
        if getattr(self, "proc", None) and self.proc.poll() is None:
            try:
                self._rpc({"cmd": "close"})
            except Exception:
                self.proc.kill()
        super().close()
