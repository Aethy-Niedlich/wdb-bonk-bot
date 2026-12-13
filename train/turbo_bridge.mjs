import fs from 'node:fs';
import path from 'node:path';
import { WdbEngine, findBallIdx } from '../sim/wdb_engine.mjs';
import {
  ACTION_TABLE, OBS_SIZE, buildObs, mirrorBits,
  TEAM_RED, TEAM_BLUE, LEFT, RIGHT, UP, DOWN, HEAVY, GRAPPLE,
} from '../sim/features.mjs';

const K = Number(process.argv[2] || 16);
const REC_BYTES = OBS_SIZE * 4 + 16; // 192 bytes // 188 bytes
const MAX_STEPS = 1200;

const WIDTH = 730, HALF_W = 365, BALL_MAX_V = 600, BALL_R = 12.5;
const FLOOR_Y = 475.0, CEIL_Y = 5.0, NET_Y0 = 324.5, NET_LEFT_X = 22.5, NET_RIGHT_X = 707.5;
const GROUND_VMAX = 120.0, ACCEL_DV = 4.80, GRAV_FREE = 8.04, GRAV_UP = 3.24, BALL_GRAV = 120.0;

const JUMP_MODES = [
  ['up10',   -120.0, 0, 10,   0.0, UP],
  ['low_g',  -135.0, 2,  2, 620.0, UP | GRAPPLE],
  ['high_g', -145.0, 2, 24, 620.0, UP | GRAPPLE],
  ['super2', -280.0, 2,  2, 640.0, UP | HEAVY | GRAPPLE],
];

const tapeFile = path.resolve('data/kickoff_tapes.json');
const ALL_TAPES = fs.existsSync(tapeFile) ? (JSON.parse(fs.readFileSync(tapeFile, 'utf8')).tapes || []) : [];
const SIM_TAPES = ALL_TAPES.filter((t) => t.simVerified !== false);
const CLIP_GRID = new Map();
const KO_OPENERS = [];

for (let ti = 0; ti < ALL_TAPES.length; ti++) {
  const t = ALL_TAPES[ti];
  const traj = t.traj || [];
  for (const r of traj) {
    if (r[0] < t.canon.length - 14) {
      const key = `${Math.floor(r[5] / 60)},${Math.floor(r[6] / 60)}`;
      let arr = CLIP_GRID.get(key);
      if (!arr) { arr = []; CLIP_GRID.set(key, arr); }
      arr.push([ti, r[0] | 0, r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]]);
    }
  }
  if (t.simVerified !== false && traj.length) {
    const b0 = traj[0];
    if (Math.abs(b0[5] - HALF_W) < 20 && Math.abs(b0[1] - 265) < 25) {
      const cross = traj.find((r) => r[0] <= 220 && r[5] > 435 && r[7] >= 200);
      if (cross) KO_OPENERS.push([ti, Math.min(t.canon.length, Math.max(60, (cross[0] | 0) + 4))]);
    }
  }
}

class JsOppPolicy {
  constructor(jsonPath) {
    const d = JSON.parse(fs.readFileSync(jsonPath, 'utf8'));
    this.actionTable = d.actionTable || ACTION_TABLE;
    this.inSize = d.obsSize || d.layers[0].in;
    this.layers = d.layers.map((l) => {
      const wb = Buffer.from(l.w, 'base64'), bb = Buffer.from(l.b, 'base64');
      const w = new Float32Array(l.in * l.out), b = new Float32Array(l.out);
      for (let i = 0; i < w.length; i++) w[i] = wb.readFloatLE(i * 4);
      for (let i = 0; i < b.length; i++) b[i] = bb.readFloatLE(i * 4);
      return { inSize: l.in, outSize: l.out, w, b };
    });
  }
  actBits(obsFull, temp = 0.65) {
    let x = this.inSize < obsFull.length ? obsFull.subarray(0, this.inSize) : obsFull;
    for (let li = 0; li < this.layers.length; li++) {
      const { inSize, outSize, w, b } = this.layers[li];
      const y = new Float32Array(outSize);
      const isLast = li === this.layers.length - 1;
      for (let o = 0; o < outSize; o++) {
        let sum = b[o];
        const row = o * inSize;
        for (let i = 0; i < inSize; i++) sum += w[row + i] * x[i];
        y[o] = isLast ? sum : Math.tanh(sum);
      }
      x = y;
    }
    let maxV = -1e9;
    for (let i = 0; i < x.length; i++) if (x[i] > maxV) maxV = x[i];
    let sumExp = 0;
    const probs = new Float64Array(x.length);
    for (let i = 0; i < x.length; i++) { probs[i] = Math.exp((x[i] - maxV) / temp); sumExp += probs[i]; }
    let r = Math.random() * sumExp;
    for (let i = 0; i < probs.length; i++) { r -= probs[i]; if (r <= 0) return this.actionTable[i] ?? 0; }
    return this.actionTable[0] ?? 0;
  }
}

function inNet(x, y, whose) {
  if (y < NET_Y0 - BALL_R * 0.5 || y > FLOOR_Y) return false;
  return whose === 'ours' ? (x <= NET_LEFT_X + BALL_R) : (x >= NET_RIGHT_X - BALL_R);
}
function simFlight(bx, by, bvx, bvy, horizonS = 1.6) {
  const path = [[0, bx, by, bvx, bvy]];
  let x = bx, y = by, vx = bvx, vy = bvy;
  const dt = 1 / 30, n = Math.max(1, Math.round(horizonS / dt));
  for (let i = 1; i <= n; i++) {
    vy += BALL_GRAV * dt; x += vx * dt; y += vy * dt;
    if (y > FLOOR_Y - BALL_R) { y = FLOOR_Y - BALL_R; if (vy > 0) vy = 0; }
    else if (y < CEIL_Y + BALL_R) { y = CEIL_Y + BALL_R; if (vy < 0) vy = 0; }
    if (y < NET_Y0) {
      if (x < NET_LEFT_X + BALL_R) { x = NET_LEFT_X + BALL_R; if (vx < 0) vx = 0; }
      else if (x > NET_RIGHT_X - BALL_R) { x = NET_RIGHT_X - BALL_R; if (vx > 0) vx = 0; }
    }
    path.push([i * dt, x, y, vx, vy]);
    if (inNet(x, y, 'ours') || inNet(x, y, 'theirs')) break;
  }
  return path;
}
function expectedBallAt(traj, fi) {
  if (!traj || !traj.length) return null;
  for (let idx = 0; idx < traj.length; idx++) {
    const row = traj[idx];
    if (row[0] >= fi) {
      if (idx === 0 || row[0] === fi) return [row[5], row[6]];
      const prev = traj[idx - 1];
      const a = (fi - prev[0]) / Math.max(1, row[0] - prev[0]);
      return [prev[5] + a * (row[5] - prev[5]), prev[6] + a * (row[6] - prev[6])];
    }
  }
  const last = traj[traj.length - 1];
  return [last[5], last[6]];
}
const brakeDir = (vx) => (vx > 4 ? LEFT : vx < -4 ? RIGHT : 0);

class JsRuleBoss {
  constructor(enablePlaybook, rushKickoff, stride, aggro = false, randomDelay = false) {
    this.enablePlaybook = enablePlaybook; this.rushKickoff = rushKickoff; this.stride = Math.max(1, stride);
    this.aggro = aggro; this.randomDelay = randomDelay; this.reset();
  }
  reset() {
    this.lastBits = 0; this.holdTicks = 0; this.grabStartDist = 0;
    this.noRegrabUntil = -1; this.ownThrowUntil = -1; this.jump = null; this.jumpT = 0;
    this.lastJumpEnd = -99; this.clipIdx = null; this.clipFrame = 0; this.koStop = null; this.clipCd = 0;
    this.rushDelay = (this.randomDelay && Math.random() < 0.35) ? (5 + Math.floor(Math.random() * 20)) : 0;
  }
  ballNearest(ox, oy, bx, by) {
    const dist = Math.hypot(bx - ox, by - oy), bd = dist - BALL_R;
    if (bd > 112 || dist < 32) return false;
    const od = Math.min(Math.max(0, FLOOR_Y - oy), Math.max(0, 365 - ox), Math.max(0, ox), Math.max(0, oy - CEIL_Y));
    return bd <= od - 4;
  }
  safePerpGrab(ox, oy, ovx, ovy, flight, t0, still) {
    const f0 = flight[Math.min(t0, flight.length - 1)];
    const dist0 = Math.hypot(f0[1] - ox, f0[2] - oy);
    if (still) return dist0 >= 32;
    const radV = ((f0[1] - ox) * (f0[3] - ovx) + (f0[2] - oy) * (f0[4] - ovy)) / Math.max(1, dist0);
    if (radV < -180 && dist0 < 76) return false;
    if (dist0 < 40 && radV < -65) return false;
    let inAir = oy < 454.5, mx = ox, my = oy, vx = ovx, vy = ovy;
    const dt = 1 / 30, end = Math.min(flight.length, t0 + 10);
    for (let i = t0 + 1; i < end; i++) {
      if (inAir) { vy += GRAV_FREE; my = Math.min(463, my + vy * dt); if (my >= 462.5) { vy = 0; inAir = false; } }
      mx = Math.max(12, Math.min(353, mx + vx * dt));
      if (Math.hypot(flight[i][1] - mx, flight[i][2] - my) - 24.5 < 5.5) return false;
    }
    return true;
  }
  simMotion(ox, oy, ovx, ovy, flight, h, holdTicks, jspec = null) {
    let onFloor = oy >= 454.5, vx = ovx, vy = ovy, mx = ox, my = oy;
    if (jspec && onFloor) { vy = jspec[1]; onFloor = false; }
    const dt = 1 / 30, limit = Math.min(flight.length, 26), hut = jspec ? jspec[3] : 0;
    let minC = Math.hypot(flight[0][1] - mx, flight[0][2] - my) - 24.5;
    for (let i = 1; i < limit; i++) {
      if (i <= holdTicks && h !== 0) vx += h * ACCEL_DV;
      else if (h === 0) vx = vx > 0 ? Math.max(0, vx - ACCEL_DV) : Math.min(0, vx + ACCEL_DV);
      if (onFloor) vx = Math.max(-GROUND_VMAX, Math.min(GROUND_VMAX, vx));
      mx = Math.max(12, Math.min(353, mx + vx * dt));
      if (!onFloor) {
        vy += (jspec && i <= hut) ? GRAV_UP : GRAV_FREE;
        my += vy * dt;
        if (my >= 462.5) { my = 463; vy = 0; onFloor = true; }
        else if (my < 17) { my = 17; vy = 0; }
      }
      const c = Math.hypot(flight[i][1] - mx, flight[i][2] - my) - 24.5;
      if (c < minC) minC = c;
    }
    return minC;
  }
  planInterceptJump(ox, oy, ovx, flight, stamina, deadline, still) {
    const killM = still ? 4 : 8.5, dt = 1 / 30;
    let best = null;
    for (let ij = 0; ij < JUMP_MODES.length; ij++) {
      const [jname, vy0, bt, hut, minSt, jbits] = JUMP_MODES[ij];
      if (stamina < minSt) continue;
      for (const dh of [0, -1, 1]) {
        let mx = ox, my = oy, vx = ovx, vy = vy0, found = null;
        const limit = Math.min(flight.length, 42);
        for (let i = 1; i < limit; i++) {
          const [t, bx, by] = flight[i];
          if (t > deadline) break;
          if (i > bt && dh !== 0) vx += dh * ACCEL_DV;
          mx = Math.max(12, Math.min(353, mx + vx * dt));
          vy += i <= hut ? GRAV_UP : GRAV_FREE;
          my += vy * dt;
          if (my >= 462.5) break;
          if (my < 17) { my = 17; vy = 0; }
          if (jname === 'super2' && by > 380 && i > 6) continue;
          const dist = Math.hypot(bx - mx, by - my);
          if (dist - 24.5 < killM) break;
          if (i >= bt + 3) {
            const bd = dist - BALL_R;
            const od = Math.min(Math.max(0, FLOOR_Y - my), Math.max(0, 365 - mx), Math.max(0, mx), Math.max(0, my - CEIL_Y));
            if (bd <= 110 && dist >= (still ? 32 : 42) && bd <= od - 4 && this.safePerpGrab(mx, my, vx, vy, flight, i, still)) {
              found = [t, my < by - 35 ? -0.1 : 0];
              break;
            }
          }
        }
        if (!found) continue;
        const cost = found[0] + ij * 0.03 + (dh !== 0 ? 0.01 : 0) + found[1];
        if (!best || cost < best.cost) best = { type: jname, vy0, bt, hut, jbits, dh, t: found[0], cost };
      }
    }
    return best;
  }
  airSteer(ox, oy, ovx, ovy, flight, still, holdUp) {
    const killM = still ? 4 : 8.5, dt = 1 / 30, limit = Math.min(flight.length, 16);
    let bestH = 0, bestSc = -1e9;
    for (const h of [0, -1, 1]) {
      let x = ox, y = oy, vx = ovx, vy = ovy, minC = 1e9, sc = null;
      for (let i = 1; i < limit; i++) {
        const [t, bx, by] = flight[i];
        if (h !== 0) vx += h * ACCEL_DV;
        vy += holdUp ? GRAV_UP : GRAV_FREE;
        x = Math.max(12, Math.min(353, x + vx * dt));
        y = Math.min(463, y + vy * dt);
        const d = Math.hypot(bx - x, by - y);
        minC = Math.min(minC, d - 24.5);
        if (minC < killM) break;
        const bd = d - BALL_R, od = Math.min(Math.max(0, FLOOR_Y - y), Math.max(0, 365 - x), Math.max(0, x), Math.max(0, y - CEIL_Y));
        if (sc === null && bd <= 110 && d >= 42 && bd <= od - 4 && this.safePerpGrab(x, y, vx, vy, flight, i, still)) sc = 500 - 100 * t;
      }
      if (minC < killM) continue;
      if (sc === null) {
        const [, bxE, byE] = flight[limit - 1];
        sc = -Math.hypot(bxE - x, Math.max(40, byE - 60) - y) * 0.5 + Math.min(minC, 40) * 0.4;
      }
      if (sc > bestSc) { bestSc = sc; bestH = h; }
    }
    return bestH;
  }
  releaseValue(bx, by, bvx, bvy, meX, meY, meVx, meVy, ex, ey) {
    let v = -100, crossed = false, mx = meX, my = meY, mvx = meVx, mvy = meVy, inAir = my < 454.5;
    const dt = 1 / 30;
    for (const [t, qx, qy, qvx, qvy] of simFlight(bx, by, bvx, bvy, 1.5)) {
      if (t > 0) {
        mvx = mvx > 0 ? Math.max(0, mvx - ACCEL_DV) : Math.min(0, mvx + ACCEL_DV);
        mx = Math.max(12, Math.min(353, mx + mvx * dt));
        if (inAir) { mvy += GRAV_FREE; my = Math.min(463, my + mvy * dt); if (my >= 462.5) { inAir = false; mvy = 0; } }
      }
      if (inNet(qx, qy, 'ours')) return -1000;
      if (t < 0.9 && Math.hypot(qx - mx, qy - my) - 24.5 < 10) return -1000;
      if (inNet(qx, qy, 'theirs')) return Math.max(v, 1000 - t * 100);
      if (qx > 385) {
        if (!crossed) { crossed = true; v = Math.max(v, 100); }
        const sp = Math.hypot(qvx, qvy);
        if (qx > 460 && sp > 150) v = Math.max(v, 320);
        const dE = Math.hypot(qx - ex, qy - ey);
        if (dE < 65) v = Math.max(v, 320 + 500 * (1 - dE / 65) * (1 - Math.min(1, t / 0.7)) * Math.min(1, sp / 250));
      } else if (crossed) return v - 200;
    }
    return v;
  }
  planRelease(ox, oy, ovx, ovy, bx, by, bvx, bvy, ex, ey) {
    const rx = bx - ox, ry = by - oy, r = Math.hypot(rx, ry) || 1;
    const w = (rx * (bvy - ovy) - ry * (bvx - ovx)) / (r * r), th0 = Math.atan2(ry, rx);
    const nowV = this.releaseValue(bx, by, bvx, bvy, ox, oy, ovx, ovy, ex, ey);
    let bestV = nowV;
    for (const t of [0.06, 0.12, 0.20, 0.30, 0.42, 0.55]) {
      const th = th0 + w * t, mx = Math.max(12, Math.min(353, ox + ovx * t)), my = Math.min(463, oy + ovy * t + 120 * t * t);
      const v = this.releaseValue(mx + r * Math.cos(th), my + r * Math.sin(th), ovx - Math.sin(th) * w * r, ovy + Math.cos(th) * w * r, mx, my, ovx, ovy, ex, ey) - 140 * t;
      if (v > bestV) bestV = v;
    }
    return [nowV, bestV];
  }
  safetyLayer(ox, oy, ovx, ovy, flight, bits, stamina, still, stepNum) {
    const onFloor = oy >= 454.5, h = (bits & RIGHT ? 1 : 0) - (bits & LEFT ? 1 : 0), killM = still ? 4 : 10;
    const planned = this.simMotion(ox, oy, ovx, ovy, flight, h, 10);
    if (planned >= killM && !(ox < 57 && h < 0)) return bits;
    const bx0 = flight[0][1], away = bx0 > ox ? -1 : 1;
    let bestC = -1e9, bestH = 0;
    for (const hh of new Set([0, away, -away])) {
      let c = this.simMotion(ox, oy, ovx, ovy, flight, hh, 26);
      if (hh < 0 && ox < 60 && bx0 > ox) c -= 22;
      if (c > bestC) { bestC = c; bestH = hh; }
    }
    if (onFloor && bestC < killM + 10 && stepNum - this.lastJumpEnd > 8) {
      let bestJ = null;
      for (const spec of [JUMP_MODES[0], JUMP_MODES[1]]) {
        if (stamina < spec[4]) continue;
        for (const hh of new Set([0, away, -away])) {
          const jc = this.simMotion(ox, oy, ovx, ovy, flight, hh, 18, spec);
          if (jc > bestC + 3 && (!bestJ || jc > bestJ[0])) bestJ = [jc, spec, hh];
        }
      }
      if (bestJ) {
        const [, spec, hh] = bestJ;
        this.jump = { type: spec[0], vy0: spec[1], bt: spec[2], hut: spec[3], jbits: spec[5], dh: hh, grab: true };
        this.jumpT = 1;
        return spec[5];
      }
    }
    if (bestC > planned || (ox < 57 && h < 0)) return bestH === 0 ? brakeDir(ovx) : (bestH < 0 ? LEFT : RIGHT);
    return bits;
  }
  act(state, oppId, selfId, stepNum) {
    if (state.ftu >= 0) return 0;
    const o = state.discs[String(oppId)];
    if (!o || !o.alive) { this.reset(); return 0; }
    if (this.stride > 1 && (stepNum % this.stride !== 0) && !o.holdingBall) return this.lastBits;
    const out = this._actCore(state, o, selfId, stepNum);
    this.lastBits = out;
    return out;
  }
  _actCore(state, o, selfId, stepNum) {
    const e = state.discs[String(selfId)] || {}, b = state.ball, isRed = o.team === TEAM_RED;
    const cx = (x) => (isRed ? WIDTH - x : x), cvx = (v) => (isRed ? -v : v);
    const ox = cx(o.x), oy = o.y, ovx = cvx(o.xv), ovy = o.yv;
    const bx = cx(b.x), by = b.y, bvx = cvx(b.xv), bvy = b.yv;
    const ex = e.alive ? cx(e.x) : 520, ey = e.alive ? e.y : 463;
    const stamina = o.stamina ?? 1000, onFloor = oy >= 454.5, holding = !!o.holdingBall;
    const dist = Math.hypot(bx - ox, by - oy);

    if (holding) {
      if (this.holdTicks === 0) this.grabStartDist = dist;
      this.holdTicks++; this.jump = null;
      if (dist > 154 || (this.holdTicks > 6 && dist > this.grabStartDist + 35)) { this.holdTicks = 0; return 0; }
      const doRel = (mb = 0) => {
        this.holdTicks = 0; this.noRegrabUntil = stepNum + 12; this.ownThrowUntil = stepNum + 45;
        return isRed ? mirrorBits(mb) : mb;
      };
      const radV = ((bx - ox) * (bvx - ovx) + (by - oy) * (bvy - ovy)) / Math.max(1, dist);
      const bspd = Math.hypot(bvx, bvy);
      if ((dist < 38 && radV < -25) || dist < 30) return doRel((bx < ox ? RIGHT : LEFT) | (by > oy && oy < 452 ? UP : 0));
      const [nowV, bestV] = this.planRelease(ox, oy, ovx, ovy, bx, by, bvx, bvy, ex, ey);
      if (this.aggro && this.holdTicks >= 2 && (nowV >= 450 || (nowV >= 190 && bvx >= 180 && nowV >= bestV - 40))) return doRel(0);
      if (this.holdTicks >= 3 && (nowV >= 650 || (nowV >= 280 && bvx >= 250 && nowV >= bestV - 30))) return doRel(0);
      if (this.holdTicks >= 16 && nowV >= 160 && bvx >= 210) return doRel(0);
      if (this.holdTicks >= 28 && nowV >= 90 && bvx >= 150) return doRel(0);
      if (this.holdTicks >= 24 && bspd < 70 && dist >= 44 && radV > -15 && nowV > -900) return doRel(0);
      if ((stamina <= 560 || this.holdTicks > 55) && nowV > -900) return doRel(0);
      if (stamina <= 525 || this.holdTicks > 80) return doRel((bx < ox ? RIGHT : LEFT) | (by > oy && oy < 452 ? UP : 0));
      let bits = GRAPPLE;
      if (ox < 80) { bits |= RIGHT; if (oy < 452) bits |= UP; }
      else {
        const dx = bx - ox, dy = by - oy, cross = dx * bvy - dy * bvx;
        let px, py;
        if (bspd < 45 || Math.abs(cross) < 1e-2) {
          [px, py] = bx >= ox ? [-dy, dx] : [dy, -dx];
          if (by > 410) { px = 1; py = -1; }
        } else {
          [px, py] = cross >= 0 ? [-dy, dx] : [dy, -dx];
        }
        if (!(px < 0 && ox < 85)) bits |= px < 0 ? LEFT : RIGHT;
        if (py < 0 && oy < 452) bits |= UP;
        else if (py > 0 && by < oy - 20 && oy < 395) bits |= DOWN;
      }
      return isRed ? mirrorBits(bits) : bits;
    }

    this.holdTicks = 0;
    const flight = simFlight(bx, by, bvx, bvy, 1.6);
    const still = stepNum < 90 && Math.hypot(bvx, bvy) < 40;
    const ownThrow = stepNum < this.noRegrabUntil || (stepNum < this.ownThrowUntil && bvx > 55);
    const bn = this.ballNearest(ox, oy, bx, by);
    const minD = (still || Math.hypot(bvx, bvy) <= 120) ? 32 : 42;

    if (this.rushKickoff && stepNum === this.rushDelay && this.clipIdx === null && KO_OPENERS.length) {
      const pick = KO_OPENERS[Math.floor(Math.random() * KO_OPENERS.length)];
      this.clipIdx = pick[0]; this.koStop = pick[1]; this.clipFrame = 0;
    }
    if (this.clipCd > 0) this.clipCd--;

    if (this.clipIdx !== null) {
      const tape = ALL_TAPES[this.clipIdx], exp = expectedBallAt(tape.traj, this.clipFrame);
      const stopLim = this.koStop !== null ? this.koStop : tape.canon.length;
      if (this.clipFrame >= stopLim || (exp && Math.hypot(bx - exp[0], by - exp[1]) > 50)) {
        this.clipIdx = null; this.koStop = null; this.clipCd = 15;
      } else {
        const cb = tape.canon[this.clipFrame++];
        if (this.koStop === null && !(cb & GRAPPLE)) {
          const hc = (cb & RIGHT ? 1 : 0) - (cb & LEFT ? 1 : 0);
          if (this.simMotion(ox, oy, ovx, ovy, flight, hc, 4) < 4) { this.clipIdx = null; this.clipCd = 20; }
        }
        if (this.clipIdx !== null) return isRed ? mirrorBits(cb) : cb;
      }
    }

    if (this.enablePlaybook && this.clipCd === 0 && CLIP_GRID.size && stepNum >= 50 && stepNum % 2 === 0 && stamina >= 680 && dist <= 200 && !ownThrow) {
      const bucket = CLIP_GRID.get(`${Math.floor(bx / 60)},${Math.floor(by / 60)}`);
      if (bucket) {
        let bestHit = null, bestSc = 1e9;
        for (const row of bucket) {
          const dp = Math.hypot(ox - row[2], oy - row[3]), db = Math.hypot(bx - row[6], by - row[7]);
          if (dp < 20 && db < 20 && Math.abs(ovx - row[4]) < 70 && Math.abs(bvx - row[8]) < 75 && Math.abs(bvy - row[9]) < 75 && dp + db < bestSc) {
            bestSc = dp + db; bestHit = [row[0], row[1]];
          }
        }
        if (bestHit) {
          this.clipIdx = bestHit[0]; this.clipFrame = bestHit[1]; this.koStop = null;
          const cb = ALL_TAPES[this.clipIdx].canon[this.clipFrame++];
          return isRed ? mirrorBits(cb) : cb;
        }
      }
    }

    if (this.rushKickoff && !KO_OPENERS.length && stepNum < 38 && still && !this.jump && !ownThrow) {
      if (stepNum < 18) return isRed ? mirrorBits(RIGHT) : RIGHT;
      if (onFloor && stepNum === 18 && stamina >= 620) {
        const jm = JUMP_MODES[2];
        this.jump = { type: jm[0], vy0: jm[1], bt: jm[2], hut: jm[3], jbits: jm[5], dh: 1, grab: true };
        this.jumpT = 1;
        return isRed ? mirrorBits(jm[5] | RIGHT) : (jm[5] | RIGHT);
      }
    }

    if (this.jump) {
      const j = this.jump; this.jumpT++;
      let bits = 0; const holdUp = this.jumpT <= j.hut;
      if (this.jumpT <= j.bt) {
        bits = j.jbits;
        if (j.dh !== 0 && (j.type === 'super2' || j.type === 'high_g')) bits |= j.dh > 0 ? RIGHT : LEFT;
      } else {
        if (holdUp) bits |= UP;
        if (!onFloor) {
          if (j.grab && !ownThrow && this.jumpT > j.bt + 2 && bn && dist >= minD && stamina >= 540 && this.safePerpGrab(ox, oy, ovx, ovy, flight, 0, still)) {
            this.jump = null; this.lastJumpEnd = stepNum; return isRed ? mirrorBits(GRAPPLE) : GRAPPLE;
          }
          const ha = this.airSteer(ox, oy, ovx, ovy, flight, still, holdUp);
          if (ha < 0) bits |= LEFT; else if (ha > 0) bits |= RIGHT;
        }
      }
      if ((onFloor && this.jumpT > j.bt + 4) || this.jumpT > 60) { this.jump = null; this.lastJumpEnd = stepNum; }
      return isRed ? mirrorBits(bits) : bits;
    }

    if (!onFloor && (bx <= 385 || stepNum < 75) && bn && dist >= minD && !ownThrow && stamina >= 540 && this.safePerpGrab(ox, oy, ovx, ovy, flight, 0, still)) {
      return isRed ? mirrorBits(GRAPPLE) : GRAPPLE;
    }

    const hitGoalPt = flight.find((q) => inNet(q[1], q[2], 'ours'));
    const ours = bx <= (this.aggro ? 405 : 380) || stepNum < 50;
    const onTheirRope = !ours && Math.hypot(ex - bx, ey - by) < 140 && dist > 160;
    if (onFloor && !ownThrow && !onTheirRope && (ours || hitGoalPt || (bx <= 380 && bvx < -40)) && stepNum - this.lastJumpEnd > 8) {
      const plan = this.planInterceptJump(ox, oy, ovx, flight, stamina, hitGoalPt ? hitGoalPt[0] - 0.03 : 1.4, still);
      if (plan) { this.jump = { ...plan, grab: true }; this.jumpT = 1; return isRed ? mirrorBits(plan.jbits) : plan.jbits; }
    }

    let spotX = 190;
    if (hitGoalPt) {
      const cp = flight.find((q) => q[1] >= 90 && q[1] <= 260) || hitGoalPt;
      spotX = Math.max(75, Math.min(280, cp[1]));
      if (onFloor && cp[2] > 370 && cp[0] <= 0.48 && Math.abs(ox - spotX) < 70 && stepNum - this.lastJumpEnd > 8) {
        const spec = stamina >= 620 ? JUMP_MODES[1] : JUMP_MODES[0];
        if (this.simMotion(ox, oy, ovx, ovy, flight, 0, 12, spec) >= 8) {
          this.jump = { type: spec[0], vy0: spec[1], bt: spec[2], hut: spec[3], jbits: spec[5], dh: 0, grab: true };
          this.jumpT = 1;
          return isRed ? mirrorBits(spec[5]) : spec[5];
        }
      }
    } else if (ours && stepNum >= this.ownThrowUntil) {
      spotX = Math.max(75, Math.min(this.aggro ? 340 : 315, bx - (this.aggro ? 42 : 55)));
    }

    let bits = 0;
    if (onFloor) {
      const dx = spotX - ox, wantV = Math.max(-GROUND_VMAX, Math.min(GROUND_VMAX, dx * 2.2));
      if (Math.abs(dx) < 8 && Math.abs(ovx) < 8) bits = 0;
      else if (wantV > ovx + 6) bits = RIGHT;
      else if (wantV < ovx - 6) bits = LEFT;
    } else {
      const ha = this.airSteer(ox, oy, ovx, ovy, flight, still, false);
      if (ha < 0) bits = LEFT; else if (ha > 0) bits = RIGHT;
    }
    bits = this.safetyLayer(ox, oy, ovx, ovy, flight, bits, stamina, still, stepNum);
    return isRed ? mirrorBits(bits) : bits;
  }
}


function mirrorRawState(snap, ballIdx) {
  const m = structuredClone(snap), bb = ballIdx >= 0 ? m.physics?.bodies?.[ballIdx] : null;
  const W_M = WIDTH / 12;
  if (bb) { bb.p[0] = W_M - bb.p[0]; bb.lv[0] = -bb.lv[0]; bb.av = -(bb.av || 0); }
  const d0 = m.discs?.[0], d1 = m.discs?.[1];
  const flipD = (d, tm) => d ? ({ ...d, x: W_M - d.x, xv: -d.xv, sx: W_M - (d.sx ?? d.x), sxv: -(d.sxv ?? d.xv), team: tm, swing: null }) : d;
  if (m.discs) { m.discs[0] = flipD(d1, TEAM_RED); m.discs[1] = flipD(d0, TEAM_BLUE); }
  return m;
}

function actPolicy(pol, obsFull, temp = 0.65) {
  if (temp > 0) return pol.actBits(obsFull, temp);
  let x = pol.inSize < obsFull.length ? obsFull.subarray(0, pol.inSize) : obsFull;
  for (let li = 0; li < pol.layers.length; li++) {
    const { inSize, outSize, w, b } = pol.layers[li], y = new Float32Array(outSize), isLast = li === pol.layers.length - 1;
    for (let o = 0; o < outSize; o++) {
      let s = b[o]; const row = o * inSize;
      for (let i = 0; i < inSize; i++) s += w[row + i] * x[i];
      y[o] = isLast ? s : Math.tanh(s);
    }
    x = y;
  }
  let bi = 0, bv = -1e9;
  for (let i = 0; i < x.length; i++) if (x[i] > bv) { bv = x[i]; bi = i; }
  return pol.actionTable[bi] ?? 0;
}

class JsTapeBoss {
  constructor() { this.fallback = new JsRuleBoss(true, false, 1, false, false); this.reset(); }
  reset() { this.fallback.reset(); this.clipIdx = null; this.clipFrame = 0; this.koStop = null; this.clipCd = 0; }
  act(state, oppId, selfId, stepNum) {
    if (state.ftu >= 0) return 0;
    const o = state.discs[String(oppId)];
    if (!o || !o.alive) { this.reset(); return 0; }
    const isRed = o.team === TEAM_RED, cx = (x) => (isRed ? WIDTH - x : x), cvx = (v) => (isRed ? -v : v);
    const ox = cx(o.x), oy = o.y, ovx = cvx(o.xv);
    const bx = cx(state.ball.x), by = state.ball.y, bvx = cvx(state.ball.xv), bvy = state.ball.yv;
    const dist = Math.hypot(bx - ox, by - oy), stamina = o.stamina ?? 1000;
    if (stepNum === 0 && this.clipIdx === null && KO_OPENERS.length && Math.random() < 0.75) {
      const pick = KO_OPENERS[Math.floor(Math.random() * KO_OPENERS.length)];
      this.clipIdx = pick[0]; this.koStop = pick[1]; this.clipFrame = 0;
    }
    if (this.clipCd > 0) this.clipCd--;
    if (this.clipIdx !== null) {
      const tape = ALL_TAPES[this.clipIdx], exp = expectedBallAt(tape.traj, this.clipFrame);
      const stopLim = this.koStop !== null ? this.koStop : tape.canon.length;
      if (this.clipFrame >= stopLim || (exp && Math.hypot(bx - exp[0], by - exp[1]) > 50)) {
        this.clipIdx = null; this.koStop = null; this.clipCd = 4;
      } else {
        const cb = tape.canon[this.clipFrame++];
        if (this.koStop === null && !(cb & GRAPPLE)) {
          const fl = simFlight(bx, by, bvx, bvy, 1.2), hc = (cb & RIGHT ? 1 : 0) - (cb & LEFT ? 1 : 0);
          if (this.fallback.simMotion(ox, oy, ovx, o.yv, fl, hc, 4) < 4) { this.clipIdx = null; this.clipCd = 6; }
        }
        if (this.clipIdx !== null) return isRed ? mirrorBits(cb) : cb;
      }
    }
    if (this.clipCd === 0 && CLIP_GRID.size && stamina >= 600 && dist <= 250 && !o.holdingBall) {
      const gx = Math.floor(bx / 60), gy = Math.floor(by / 60);
      let bestHit = null, bestSc = 1e9;
      for (let dxG = -1; dxG <= 1; dxG++) for (let dyG = -1; dyG <= 1; dyG++) {
        const bucket = CLIP_GRID.get(`${gx + dxG},${gy + dyG}`);
        if (!bucket) continue;
        for (const row of bucket) {
          const dp = Math.hypot(ox - row[2], oy - row[3]), db = Math.hypot(bx - row[6], by - row[7]);
          if (dp < 36 && db < 36 && Math.abs(ovx - row[4]) < 95 && Math.abs(bvx - row[8]) < 105 && Math.abs(bvy - row[9]) < 105) {
            const scG = dp + db + 0.15 * Math.hypot(bvx - row[8], bvy - row[9]);
            if (scG < bestSc) { bestSc = scG; bestHit = [row[0], row[1]]; }
          }
        }
      }
      if (bestHit) {
        this.clipIdx = bestHit[0]; this.clipFrame = bestHit[1]; this.koStop = null;
        const cb = ALL_TAPES[this.clipIdx].canon[this.clipFrame++];
        return isRed ? mirrorBits(cb) : cb;
      }
    }
    return this.fallback.act(state, oppId, selfId, stepNum);
  }
}

const BACKPLAY_STATES = [], NEUTRAL_STATES = [], DEFENSE_STATES = [];
{
  const PPM = 12, genEng = new WdbEngine(), chkEng = new WdbEngine();
  const rb0 = new JsRuleBoss(true, true, 1, true, false), rb1 = new JsRuleBoss(true, true, 1, false, false);
  const b3 = path.resolve('models/selfplay_pool/boss_v3_run5.json'), b2 = path.resolve('models/selfplay_pool/boss_v2_run4.json'), b1 = path.resolve('models/selfplay_pool/boss_v1.json');
  const pA = fs.existsSync(b3) ? new JsOppPolicy(b3) : (fs.existsSync(b2) ? new JsOppPolicy(b2) : null);
  const pB = fs.existsSync(b2) ? new JsOppPolicy(b2) : (fs.existsSync(b1) ? new JsOppPolicy(b1) : null);
  for (let gi = 0; gi < 65 && (BACKPLAY_STATES.length < 160 || NEUTRAL_STATES.length < 150); gi++) {
    genEng.reset([{ id: 0, team: TEAM_RED }, { id: 1, team: TEAM_BLUE }], 7000 + gi, { skipCountdown: true });
    rb0.reset(); rb1.reset();
    let cA = { zb: 0 }, cB = { zb: 0 };
    const tape = (gi % 3 === 0 && SIM_TAPES.length) ? SIM_TAPES[gi % SIM_TAPES.length] : null;
    for (let t = 0; t < 240; t++) {
      const st = genEng.getState();
      const b1a = tape && t < tape.canon.length ? tape.canon[t] : (pA ? pA.actBits(buildObs(st, 1, 0, false, 0, cA), 0.35) : rb1.act(st, 1, 0, t));
      const b0a = (gi % 2 === 0 && pB) ? mirrorBits(pB.actBits(buildObs(st, 0, 1, true, 0, cB), 0.35)) : rb0.act(st, 0, 1, t);
      const res = genEng.step({ '0': b0a, '1': b1a }, 1); if (res.winner !== null) break;
      const d0 = res.state.discs['0'], d1 = res.state.discs['1'], bb = res.state.ball;
      if (!d0?.alive || !d1?.alive) continue;
      const bspd = Math.hypot(bb.xv, bb.yv);
      if (BACKPLAY_STATES.length < 160 && t >= 35 && (t % 14 === 0) && bspd >= 80) BACKPLAY_STATES.push(structuredClone(genEng.state));
      if (NEUTRAL_STATES.length < 150 && t >= 20 && (t % 12 === 0) && !d0.holdingBall && !d1.holdingBall && bspd < 130 && bb.x > 130 && bb.x < 600 && Math.hypot(bb.x - d0.x, bb.y - d0.y) > 75 && Math.hypot(bb.x - d1.x, bb.y - d1.y) > 75) NEUTRAL_STATES.push(structuredClone(genEng.state));
    }
  }
  for (let ni = 0; ni < 200 && NEUTRAL_STATES.length < 150; ni++) {
    genEng.reset([{ id: 0, team: TEAM_RED }, { id: 1, team: TEAM_BLUE }], 7500 + ni, { skipCountdown: true });
    const raw = structuredClone(genEng.state), bi = genEng.ballIdx, bb = raw.physics?.bodies?.[bi];
    if (!bb || !raw.discs[1] || !raw.discs[0]) continue;
    const bx = 220 + ((ni * 73) % 290), by = (ni % 2 === 0) ? 462.5 : (260 + (ni * 37) % 180);
    bb.p[0] = bx / PPM; bb.p[1] = by / PPM; bb.lv[0] = ((ni % 5) - 2) * 20 / PPM; bb.lv[1] = 0;
    raw.discs[1].x = Math.min(340, Math.max(85, bx - 95 - (ni % 80))) / PPM; raw.discs[1].y = 463 / PPM; raw.discs[1].xv = 0; raw.discs[1].yv = 0; raw.discs[1].swing = null; raw.discs[1].a1a = 1000;
    raw.discs[0].x = Math.max(390, Math.min(645, bx + 95 + (ni % 80))) / PPM; raw.discs[0].y = 463 / PPM; raw.discs[0].xv = 0; raw.discs[0].yv = 0; raw.discs[0].swing = null; raw.discs[0].a1a = 1000;
    chkEng.reset([{ id: 0, team: TEAM_RED }, { id: 1, team: TEAM_BLUE }], 1, { initialState: structuredClone(raw) });
    const rc = chkEng.step({ '0': 0, '1': 0 }, 1);
    if (rc.winner === null && rc.state.discs['1']?.alive && rc.state.discs['0']?.alive) NEUTRAL_STATES.push(raw);
  }
  for (let ti = 0; ti < SIM_TAPES.length && DEFENSE_STATES.length < 90; ti++) {
    const tape = SIM_TAPES[ti]; genEng.reset([{ id: 0, team: TEAM_RED }, { id: 1, team: TEAM_BLUE }], 8100 + ti, { skipCountdown: true });
    let cap = 0;
    for (let t = 0; t < tape.canon.length && cap < 2; t++) {
      const res = genEng.step({ '0': mirrorBits(tape.canon[t]), '1': 0 }, 1); if (res.winner !== null) break;
      const b = res.state.ball, d0 = res.state.discs['0'];
      if (t >= 20 && d0?.alive && !d0.holdingBall && b.xv < -115 && b.x > 165 && b.x < 440 && (b.x - 22.5) / Math.max(1, -b.xv) >= 0.38) {
        const snap = structuredClone(genEng.state), defX = Math.max(70, Math.min(270, b.x - 75 - Math.random() * 75));
        if (Math.hypot(defX - b.x, 463 - b.y) >= 65 && snap.discs[1]) {
          snap.discs[1].x = defX / PPM; snap.discs[1].y = 463 / PPM; snap.discs[1].xv = 0; snap.discs[1].yv = 0; snap.discs[1].a1 = false; snap.discs[1].a1a = 1000; snap.discs[1].swing = null; snap.discs[1].ds = 0;
          chkEng.reset([{ id: 0, team: TEAM_RED }, { id: 1, team: TEAM_BLUE }], 1, { initialState: structuredClone(snap) });
          const rc = chkEng.step({ '0': 0, '1': 0 }, 1);
          if (rc.winner === null && rc.state.discs['1']?.alive) { DEFENSE_STATES.push(snap); cap++; }
        }
      }
    }
  }
  for (let si = 0; si < 160 && DEFENSE_STATES.length < 150; si++) {
    genEng.reset([{ id: 0, team: TEAM_RED }, { id: 1, team: TEAM_BLUE }], 9100 + si, { skipCountdown: true });
    const raw = structuredClone(genEng.state), bi = genEng.ballIdx, bb = raw.physics?.bodies?.[bi];
    if (!bb || !raw.discs[1] || !raw.discs[0]) continue;
    const kind = si % 3; let bx, by, bvx, bvy, defX;
    if (kind === 0) { bx = 140 + Math.random() * 160; by = 462.5; bvx = -(100 + Math.random() * 210); bvy = 0; defX = Math.max(55, bx - 65 - Math.random() * 65); }
    else if (kind === 1) { bx = 180 + Math.random() * 180; by = 200 + Math.random() * 190; bvx = -(170 + Math.random() * 230); bvy = -50 + Math.random() * 130; defX = 75 + Math.random() * 155; }
    else { bx = 120 + Math.random() * 160; by = 60 + Math.random() * 140; bvx = -(70 + Math.random() * 170); bvy = 70 + Math.random() * 160; defX = 65 + Math.random() * 155; }
    if ((bx - 22.5) / Math.max(1, -bvx) < 0.38 || Math.hypot(defX - bx, 463 - by) < 65) continue;
    bb.p[0] = bx / PPM; bb.p[1] = by / PPM; bb.lv[0] = bvx / PPM; bb.lv[1] = bvy / PPM;
    raw.discs[1].x = defX / PPM; raw.discs[1].y = 463 / PPM; raw.discs[1].xv = 0; raw.discs[1].yv = 0; raw.discs[1].a1 = false; raw.discs[1].a1a = 1000; raw.discs[1].swing = null; raw.discs[1].ds = 0;
    raw.discs[0].x = (430 + Math.random() * 130) / PPM; raw.discs[0].y = 463 / PPM; raw.discs[0].xv = 0; raw.discs[0].yv = 0; raw.discs[0].swing = null;
    chkEng.reset([{ id: 0, team: TEAM_RED }, { id: 1, team: TEAM_BLUE }], 1, { initialState: structuredClone(raw) });
    const rc = chkEng.step({ '0': 0, '1': 0 }, 1);
    if (rc.winner === null && rc.state.discs['1']?.alive && rc.state.discs['0']?.alive) DEFENSE_STATES.push(raw);
  }
}
console.error(`[turbo_bridge Run12 obs-deadband] K=${K} | obs=${OBS_SIZE} | tapes=${SIM_TAPES.length}/${ALL_TAPES.length} | backplay=${BACKPLAY_STATES.length} | neutral=${NEUTRAL_STATES.length} | defense=${DEFENSE_STATES.length}`);

const MODE_IDLE = 0, MODE_EASY = 1, MODE_MED = 2, MODE_HARD = 3, MODE_TAPE = 4, MODE_SP = 5, MODE_TAPEBOSS = 6, MODE_AGGRO = 7;
const TIER_MIX = {
  0: [[MODE_IDLE, 1.0]], 1: [[MODE_EASY, 0.80], [MODE_IDLE, 0.20]], 2: [[MODE_MED, 0.75], [MODE_EASY, 0.25]],
  3: [[MODE_HARD, 0.30], [MODE_TAPE, 0.25], [MODE_TAPEBOSS, 0.15], [MODE_AGGRO, 0.10], [MODE_SP, 0.15], [MODE_MED, 0.05]],
  4: [[MODE_SP, 0.50], [MODE_TAPE, 0.20], [MODE_TAPEBOSS, 0.12], [MODE_HARD, 0.08], [MODE_AGGRO, 0.05], [MODE_MED, 0.05]],
  8: [[MODE_HARD, 0.50], [MODE_TAPE, 0.50]], 9: [[MODE_TAPE, 1.0]], 10: [[MODE_SP, 1.0]], 11: [[MODE_SP, 1.0]],
  12: [[MODE_HARD, 1.0]], 13: [[MODE_HARD, 0.50], [MODE_TAPEBOSS, 0.50]], 14: [[MODE_MED, 0.50], [MODE_HARD, 0.50]], 15: [[MODE_HARD, 0.50], [MODE_TAPEBOSS, 0.50]],
};
const SHAPING_SCALE = { 0: 1.0, 1: 0.75, 2: 0.45, 3: 0.35, 4: 0.25 };
const BUCKET_NAMES = { 0: 'kickoff', 1: 'neutral', 2: 'backplay', 3: 'defense', 4: 'tape' };

let currentTier = 3, poolList = [], tapeWeights = SIM_TAPES.map(() => 1.0);
const poolCache = new Map();

let decompEps = 0;
const decompSum = { win:0, goal_capture:0, death:0, goal_loss:0, def_geom:0, clutch_save:0, mouth_atk:0, hold_throw:0, ball_prog:0, heavy_tax:0, wall_tax:0, stall_tax:0, stam_cliff:0, air_grab:0 };
const capBinds = { def_geom: 0 };
const possStats = { poss: 0, grabs: 0, throws: 0, threats: 0, touchDeaths: 0, deaths: 0, goalsConc: 0, goalsScored: 0, otd: 0, draws: 0, obs28Flips: 0, koDeaths: 0 };
const bucketStats = {};

function reloadPool(cfg) {
  const dir = cfg.dir, weights = cfg.weights || {};
  if (!dir || !fs.existsSync(dir)) { poolList = []; return; }
  const files = fs.readdirSync(dir).filter((f) => f.endsWith('.json')).sort(), next = [];
  for (const fn of files) {
    const fp = path.join(dir, fn), mt = fs.statSync(fp).mtimeMs;
    let c = poolCache.get(fp);
    if (!c || mt > c.mt) { c = { mt, pol: new JsOppPolicy(fp) }; poolCache.set(fp, c); }
    next.push({ name: fn, weight: Math.max(0.05, Number(weights[fn] ?? 0.2809)), policy: c.pol });
  }
  poolList = next;
}

class SlotEnv {
  constructor() {
    this.eng = new WdbEngine();
    this.easyBoss = new JsRuleBoss(false, false, 3, false, false); this.medBoss = new JsRuleBoss(false, false, 1, false, false);
    this.hardBoss = new JsRuleBoss(true, true, 1, false, true); this.evalHardBoss = new JsRuleBoss(true, true, 1, false, false);
    this.aggroBoss = new JsRuleBoss(true, true, 1, true, false); this.tapeBoss = new JsTapeBoss();
    this.activeBoss = this.hardBoss;
    this.mode = MODE_HARD; this.oppIdx = -1; this.oppPolicy = null; this.oppTemp = 0.65;
    this.tape = null; this.tapeIdx = -1; this.tapeBroken = false;
    this.mirror = false; this.selfId = 1; this.oppId = 0; this.selfTeam = TEAM_BLUE; this.oppTeam = TEAM_RED;
    this.steps = 0; this.activeSteps = 0; this.centerIdleTicks = 0; this.wasGoalThreat = false;
    this.defGeomTotal = 0; this.goalCapPaid = false;
    this.inPoss = false; this.possOffTicks = 99; this.possGrabPaid = false; this.possThrowPaid = false;
    this.epPoss = 0; this.epGrabs = 0; this.epThrows = 0; this.epThreats = 0; this.epTouchD = 0; this.epDeaths = 0; this.epKoD = 0; this.epFlips = 0;
    this.obsCtx = { zb: 0 }; this.oppObsCtx = { zb: 0 }; this.prevZb = 0;
    this.bucketId = 0; this.epRew = {}; this.lagTicks = 0; this.actQueue = []; this.lastSentBits = 0; this.state = null;
  }
  reset(seed) {
    this.steps = 0; this.activeSteps = 0; this.centerIdleTicks = 0; this.wasGoalThreat = false;
    this.defGeomTotal = 0; this.goalCapPaid = false;
    this.inPoss = false; this.possOffTicks = 99; this.possGrabPaid = false; this.possThrowPaid = false;
    this.epPoss = 0; this.epGrabs = 0; this.epThrows = 0; this.epThreats = 0; this.epTouchD = 0; this.epDeaths = 0; this.epKoD = 0; this.epFlips = 0;
    this.obsCtx = { zb: 0 }; this.oppObsCtx = { zb: 0 }; this.prevZb = 0;
    for (const k of Object.keys(decompSum)) this.epRew[k] = 0;
    this.easyBoss.reset(); this.medBoss.reset(); this.hardBoss.reset(); this.evalHardBoss.reset(); this.aggroBoss.reset(); this.tapeBoss.reset();
    this.tape = null; this.tapeIdx = -1; this.tapeBroken = false; this.oppIdx = -1; this.oppPolicy = null;

    const mix = TIER_MIX[currentTier] || TIER_MIX[4];
    let r = Math.random(), chosen = mix[mix.length - 1][0];
    for (const [m, p] of mix) { r -= p; if (r <= 0) { chosen = m; break; } }

    const isTrain = currentTier < 8;
    let stateType = 'kickoff';
    if (currentTier === 12 && DEFENSE_STATES.length) stateType = 'defense';
    else if ((currentTier === 13 || currentTier === 14) && NEUTRAL_STATES.length) stateType = 'neutral';
    else if (currentTier === 15 && BACKPLAY_STATES.length) stateType = 'backplay';
    else if (isTrain && chosen !== MODE_TAPE) {
      const rs = Math.random();
      if (currentTier >= 3 && rs < 0.08 && DEFENSE_STATES.length) stateType = 'defense';
      else if (currentTier >= 2 && rs < 0.33 && BACKPLAY_STATES.length) stateType = 'backplay';
      else if (currentTier >= 2 && rs < 0.53 && NEUTRAL_STATES.length) stateType = 'neutral';
      else stateType = 'kickoff';
    } else if (chosen === MODE_TAPE) stateType = 'tape';

    if (stateType === 'defense' && chosen === MODE_TAPE) chosen = MODE_HARD;
    this.bucketId = stateType === 'neutral' ? 1 : (stateType === 'backplay' ? 2 : (stateType === 'defense' ? 3 : (stateType === 'tape' ? 4 : 0)));
    // §3(a): ALL buckets (including defense!) are 50/50 side-symmetric!
    this.mirror = Math.random() < 0.5;
    this.selfTeam = this.mirror ? TEAM_RED : TEAM_BLUE; this.oppTeam = this.mirror ? TEAM_BLUE : TEAM_RED;
    this.selfId = this.selfTeam === TEAM_RED ? 0 : 1; this.oppId = 1 - this.selfId;

    if (currentTier === 11) this.lagTicks = 2;
    else if (currentTier >= 8) this.lagTicks = 0;
    else if (currentTier >= 3) this.lagTicks = [0, 1, 2, 2, 3, 3][Math.floor(Math.random() * 6)];
    else this.lagTicks = 0;
    this.actQueue = new Array(this.lagTicks).fill(0); this.lastSentBits = 0;

    if (chosen === MODE_SP) {
      if (poolList.length) {
        let tot = 0; for (const it of poolList) tot += it.weight;
        let rp = Math.random() * tot, idx = poolList.length - 1;
        for (let i = 0; i < poolList.length; i++) { rp -= poolList[i].weight; if (rp <= 0) { idx = i; break; } }
        this.oppIdx = idx; this.oppPolicy = poolList[idx].policy;
        this.oppTemp = currentTier >= 8 ? 0.0 : (Math.random() < 0.30 ? 0.0 : 0.65);
      } else chosen = MODE_HARD;
    }
    if (chosen === MODE_TAPE && !SIM_TAPES.length) chosen = MODE_HARD;
    this.mode = chosen;

    if (chosen === MODE_TAPE) {
      if (currentTier >= 8 || tapeWeights.length !== SIM_TAPES.length) this.tapeIdx = Math.floor(Math.random() * SIM_TAPES.length);
      else {
        let tot = 0; for (let i = 0; i < SIM_TAPES.length; i++) tot += (tapeWeights[i] || 1.0);
        let rp = Math.random() * tot, pick = SIM_TAPES.length - 1;
        for (let i = 0; i < SIM_TAPES.length; i++) { rp -= (tapeWeights[i] || 1.0); if (rp <= 0) { pick = i; break; } }
        this.tapeIdx = pick;
      }
      this.tape = SIM_TAPES[this.tapeIdx]; this.activeBoss = currentTier >= 8 ? this.evalHardBoss : this.hardBoss;
    }
    else if (chosen === MODE_EASY) this.activeBoss = this.easyBoss;
    else if (chosen === MODE_MED) this.activeBoss = this.medBoss;
    else if (chosen === MODE_AGGRO) this.activeBoss = this.aggroBoss;
    else if (chosen === MODE_TAPEBOSS) this.activeBoss = this.tapeBoss;
    else this.activeBoss = currentTier >= 8 ? this.evalHardBoss : this.hardBoss;

    if (stateType === 'defense' || stateType === 'backplay' || stateType === 'neutral') {
      const arr = stateType === 'defense' ? DEFENSE_STATES : (stateType === 'backplay' ? BACKPLAY_STATES : NEUTRAL_STATES);
      const snap = arr[Math.floor(Math.random() * arr.length)];
      const initSt = (stateType === 'defense' && this.mirror) ? mirrorRawState(snap, findBallIdx(snap)) : structuredClone(snap);
      this.eng.reset([{ id: 0, team: TEAM_RED }, { id: 1, team: TEAM_BLUE }], seed, { initialState: initSt });
      this.eng.winner = null; this.eng.frame = 0; this.eng.lastBits = {}; this.state = this.eng.getState();
    } else if (isTrain && chosen !== MODE_TAPE && Math.random() < 0.15) {
      this.eng.reset([{ id: 0, team: TEAM_RED }, { id: 1, team: TEAM_BLUE }], seed, { skipCountdown: false });
      const res = this.eng.step({ '0': 0, '1': 0 }, 55 + Math.floor(Math.random() * 30));
      this.eng.frame = 0; this.state = res.state;
    } else {
      this.state = this.eng.reset([{ id: 0, team: TEAM_RED }, { id: 1, team: TEAM_BLUE }], seed, { skipCountdown: true });
    }
    const ob0 = buildObs(this.state, this.selfId, this.oppId, this.mirror, 0, this.obsCtx);
    this.prevZb = ob0[28];
    return ob0;
  }
  step(actionIdx, outBuf, off) {
    this.steps++;
    const prev = this.state, inCd = prev.ftu >= 0;
    if (!inCd) this.activeSteps++;

    const rawBits = ACTION_TABLE[actionIdx] ?? 0;
    this.lastSentBits = inCd ? 0 : rawBits;
    let execRaw = rawBits;
    if (this.lagTicks > 0) { this.actQueue.push(inCd ? 0 : rawBits); execRaw = this.actQueue.shift(); }
    const botBits = (inCd || !execRaw) ? 0 : (this.mirror ? mirrorBits(execRaw) : execRaw);

    let oppBits = 0;
    if (!inCd) {
      const aStep = Math.max(0, this.activeSteps - 1);
      if (this.mode === MODE_IDLE) oppBits = 0;
      else if (this.mode === MODE_SP && this.oppPolicy) {
        const oppObs = buildObs(prev, this.oppId, this.selfId, !this.mirror, 0, this.oppObsCtx);
        const oppRaw = actPolicy(this.oppPolicy, oppObs, this.oppTemp);
        oppBits = (!this.mirror) ? mirrorBits(oppRaw) : oppRaw;
      } else if (this.mode === MODE_TAPE && !this.tapeBroken && this.tape && aStep < this.tape.canon.length) {
        const tr = this.tape.canon[aStep];
        oppBits = this.oppTeam === TEAM_RED ? mirrorBits(tr) : tr;
      } else {
        oppBits = this.activeBoss.act(prev, this.oppId, this.selfId, aStep);
      }
    }

    const res = this.eng.step({ [String(this.selfId)]: botBits, [String(this.oppId)]: oppBits }, 1);
    const curr = res.state, winner = res.winner;
    this.state = curr;

    if (!inCd && this.mode === MODE_TAPE && !this.tapeBroken && this.tape) {
      const exp = expectedBallAt(this.tape.traj, Math.max(0, this.activeSteps - 1));
      if (exp) {
        const bn = curr.ball, bxc = this.oppTeam === TEAM_RED ? WIDTH - bn.x : bn.x;
        if (Math.hypot(bxc - exp[0], bn.y - exp[1]) > 55) this.tapeBroken = true;
      }
    }

    let r = 0;
    const addR = (key, val) => { r += val; this.epRew[key] += val; };
    const mePrev = prev.discs[String(this.selfId)] || {}, meCurr = curr.discs[String(this.selfId)] || {}, bCurr = curr.ball;
    const canonVx = this.mirror ? -bCurr.xv : bCurr.xv;
    const canonBx = this.mirror ? (WIDTH - bCurr.x) : bCurr.x;
    const canonSx = this.mirror ? (WIDTH - (meCurr.x ?? mePrev.x ?? 265)) : (meCurr.x ?? mePrev.x ?? 265);
    const sc = SHAPING_SCALE[currentTier] ?? 0.25;

    const capTheirs = canonBx >= 990, capOurs = canonBx <= -260, endedByCapture = capTheirs || capOurs;
    if (!meCurr.alive && mePrev.alive && !endedByCapture) {
      addR('death', -3.0); this.epDeaths++; this.epTouchD++;
      if (this.activeSteps <= 75) this.epKoD++;
    }
    if (winner === this.selfTeam) addR('win', 6.0 + 1.5 * Math.max(0, 1 - this.activeSteps / MAX_STEPS));
    else if (winner === this.oppTeam && capOurs) addR('goal_loss', -4.0);
    if (capTheirs && !this.goalCapPaid) { this.goalCapPaid = true; addR('goal_capture', 9.0); }

    if (meCurr.alive && curr.ftu < 0) {
      const dist = Math.hypot(bCurr.x - meCurr.x, bCurr.y - meCurr.y), bspd = Math.hypot(bCurr.xv, bCurr.yv);
      const dPrev = Math.hypot(prev.ball.x - (mePrev.x ?? meCurr.x), prev.ball.y - (mePrev.y ?? meCurr.y));
      if (bspd < 45 && Math.abs(canonBx - HALF_W) < 35) this.centerIdleTicks++; else this.centerIdleTicks = 0;
      if ((mePrev.stamina ?? 1000) >= 500 && (meCurr.stamina ?? 1000) === 0) addR('stam_cliff', -0.45);
      if (!meCurr.holdingBall && (execRaw & GRAPPLE) && dist > 125) addR('air_grab', -0.006);
      const sr = meCurr.rope, wallX = Array.isArray(sr) ? (this.mirror ? WIDTH - sr[0] : sr[0]) : 999;
      if (canonSx < 55 && Array.isArray(sr) && wallX < 28 && !meCurr.holdingBall && canonBx > canonSx && canonBx < 180) addR('wall_tax', -0.015);
      if (canonBx < HALF_W && canonVx < -40 && canonSx >= 30 && dist > 30 && this.defGeomTotal < 1.5 * sc) {
        const ax = canonBx, ay = bCurr.y, gx = 35, gy = Math.max(335, Math.min(468, ay + bCurr.yv * 0.35)), dx = gx - ax, dy = gy - ay, l2 = dx*dx + dy*dy;
        let tP = l2 > 1 ? ((canonSx - ax) * dx + (meCurr.y - ay) * dy) / l2 : 0; tP = Math.max(0, Math.min(1, tP));
        const perp = Math.hypot(canonSx - (ax + tP * dx), meCurr.y - (ay + tP * dy));
        const addG = Math.min(sc * 0.02 * Math.max(0, 1 - perp / 120), 1.5 * sc - this.defGeomTotal);
        if (addG > 0) { this.defGeomTotal += addG; addR('def_geom', addG); }
      }
      const inDangerNow = canonBx < 240 && (canonVx < -80 || (canonBx < 110 && bCurr.y > 310));
      if (inDangerNow && !this.wasGoalThreat) { this.wasGoalThreat = true; this.epThreats++; }
      if (this.wasGoalThreat && ((meCurr.holdingBall && !mePrev.holdingBall) || (canonBx < 220 && canonVx > 120))) { addR('clutch_save', sc * 0.35); this.wasGoalThreat = false; }
      else if (canonBx > 310) this.wasGoalThreat = false;
      if (canonBx > 600 && bCurr.y > 324.5 && canonVx > 120 && bspd > 200) addR('mouth_atk', sc * 0.02);
      const wantsHeavy = (execRaw & HEAVY) !== 0, heavyUseful = (execRaw & GRAPPLE) || meCurr.holdingBall || (canonBx < 270 && bspd > 150 && canonVx < -60) || (dist < 90 && bspd > 160);
      if (wantsHeavy && !heavyUseful) addR('heavy_tax', -0.004);
      if (this.centerIdleTicks > 15 && !meCurr.holdingBall) addR('stall_tax', -0.006);
      if (canonSx < 140 && canonBx > 280 && bspd < 100) addR('stall_tax', -0.006);
      if (this.activeSteps <= 60 && this.centerIdleTicks > 5 && dist > 65) addR('ball_prog', sc * 0.010 * Math.max(-2, Math.min(3, dPrev - dist)));
      if (meCurr.holdingBall) {
        if (!this.inPoss) { this.inPoss = true; this.possGrabPaid = false; this.possThrowPaid = false; this.epPoss++; }
        this.possOffTicks = 0;
        if (!this.possGrabPaid) { this.possGrabPaid = true; this.epGrabs++; addR('hold_throw', sc * (canonVx >= -100 ? (this.centerIdleTicks > 10 ? 0.26 : 0.14) : 0.04)); }
        addR('hold_throw', sc * 0.03 * Math.max(0, canonVx / BALL_MAX_V));
      } else {
        this.possOffTicks++;
        if (this.inPoss && mePrev.holdingBall && canonVx > 190 && !this.possThrowPaid) { this.possThrowPaid = true; this.epThrows++; addR('hold_throw', sc * 0.40 * Math.min(1.5, canonVx / BALL_MAX_V)); }
        else if (canonBx <= HALF_W + 30 && dist > 65 && bspd < 480) addR('ball_prog', sc * 0.005 * Math.max(-3, Math.min(3, dPrev - dist)));
        if (this.inPoss && this.possOffTicks >= 4 && dist > 45) this.inPoss = false;
      }
      if (canonBx > HALF_W) addR('ball_prog', sc * 0.007 * Math.max(0, canonVx / BALL_MAX_V));
    }

    const done = winner !== null || this.steps >= MAX_STEPS;
    const winCode = winner === this.selfTeam ? 1 : (winner === this.oppTeam ? 0 : -1);
    const isGoal = canonBx >= 990 || canonBx <= -260;
    const doneCause = !done ? 0 : (winner === this.selfTeam ? (isGoal ? 1 : 2) : (winner === this.oppTeam ? (isGoal ? 3 : 4) : 0));
    const doneMode = this.mode, doneOpp = this.oppIdx, doneTape = this.tapeIdx, doneTicks = Math.min(65535, this.activeSteps), doneBucket = this.bucketId, sideFlag = this.mirror ? 1 : 0;

    if (done && currentTier < 8) {
      decompEps++;
      for (const k of Object.keys(decompSum)) decompSum[k] += this.epRew[k];
      if (this.defGeomTotal >= 1.5 * sc - 1e-6) capBinds.def_geom++;
      possStats.poss += this.epPoss; possStats.grabs += this.epGrabs; possStats.throws += this.epThrows; possStats.threats += this.epThreats;
      possStats.touchDeaths += this.epTouchD; possStats.deaths += this.epDeaths; possStats.koDeaths += this.epKoD; possStats.obs28Flips += this.epFlips;
      if (doneCause === 1) possStats.goalsScored++; else if (doneCause === 2) possStats.otd++; else if (doneCause === 3) possStats.goalsConc++; else if (winCode === -1) possStats.draws++;

      const baseBn = BUCKET_NAMES[doneBucket] || 'other';
      for (const bn of [baseBn, `${baseBn}_${sideFlag ? 'R' : 'B'}`]) {
        const bs = bucketStats[bn] || (bucketStats[bn] = { n: 0, w: 0, gs: 0, gc: 0, otd: 0 });
        bs.n++; if (winCode === 1) bs.w++; if (doneCause === 1) bs.gs++; else if (doneCause === 2) bs.otd++; else if (doneCause === 3) bs.gc++;
      }
    }

    let nextObs;
    if (done) nextObs = this.reset(((Math.random() * 1e9) | 0) + 1);
    else {
      nextObs = buildObs(curr, this.selfId, this.oppId, this.mirror, this.lastSentBits, this.obsCtx);
      if (nextObs[28] !== this.prevZb) { this.epFlips++; this.prevZb = nextObs[28]; }
    }
    for (let i = 0; i < OBS_SIZE; i++) outBuf.writeFloatLE(nextObs[i], off + i * 4);
    const metaOff = off + OBS_SIZE * 4;
    outBuf.writeFloatLE(r, metaOff); outBuf.writeUInt8(done ? 1 : 0, metaOff + 4); outBuf.writeInt8(winCode, metaOff + 5);
    outBuf.writeUInt8(doneMode, metaOff + 6); outBuf.writeInt16LE(doneOpp, metaOff + 7); outBuf.writeInt16LE(doneTape, metaOff + 9);
    outBuf.writeUInt8(doneCause, metaOff + 11); outBuf.writeUInt16LE(doneTicks, metaOff + 12); outBuf.writeUInt8(doneBucket, metaOff + 14); outBuf.writeUInt8(sideFlag, metaOff + 15);
  }
}

const envs = Array.from({ length: K }, () => new SlotEnv()), outBuf = Buffer.allocUnsafe(K * REC_BYTES);
let pending = Buffer.alloc(0);
process.stdin.on('data', (chunk) => {
  pending = pending.length ? Buffer.concat([pending, chunk]) : chunk;
  while (pending.length >= 1) {
    const cmd = pending[0];
    if (cmd === 1) { if (pending.length < 6) break; currentTier = pending[1]; const seed = pending.readUInt32LE(2); pending = pending.subarray(6); outBuf.fill(0); for (let i = 0; i < K; i++) { const obs = envs[i].reset(seed + i * 7919); const off = i * REC_BYTES; for (let j = 0; j < OBS_SIZE; j++) outBuf.writeFloatLE(obs[j], off + j * 4); } process.stdout.write(outBuf); }
    else if (cmd === 2) { if (pending.length < 2) break; currentTier = pending[1]; pending = pending.subarray(2); }
    else if (cmd === 3) { if (pending.length < 5) break; const len = pending.readUInt32LE(1); if (pending.length < 5 + len) break; reloadPool(JSON.parse(pending.subarray(5, 5 + len).toString('utf8'))); pending = pending.subarray(5 + len); }
    else if (cmd === 4) { if (pending.length < 1 + K) break; for (let i = 0; i < K; i++) envs[i].step(pending[1 + i], outBuf, i * REC_BYTES); pending = pending.subarray(1 + K); process.stdout.write(outBuf); }
    else if (cmd === 5) process.exit(0);
    else if (cmd === 6) { if (pending.length < 5) break; const len = pending.readUInt32LE(1); if (pending.length < 5 + len) break; const arr = JSON.parse(pending.subarray(5, 5 + len).toString('utf8')); pending = pending.subarray(5 + len); if (Array.isArray(arr) && arr.length === SIM_TAPES.length) tapeWeights = arr; }
    else if (cmd === 7) {
      pending = pending.subarray(1);
      const jb = Buffer.from(JSON.stringify({ eps: decompEps, decomp: decompSum, buckets: bucketStats, capBinds, possStats }), 'utf8');
      const hdr = Buffer.allocUnsafe(4); hdr.writeUInt32LE(jb.length, 0); process.stdout.write(Buffer.concat([hdr, jb]));
      decompEps = 0;
      for (const k of Object.keys(decompSum)) decompSum[k] = 0;
      for (const k of Object.keys(capBinds)) capBinds[k] = 0;
      for (const k of Object.keys(possStats)) possStats[k] = 0;
      for (const k of Object.keys(bucketStats)) delete bucketStats[k];
    } else process.exit(1);
  }
});
