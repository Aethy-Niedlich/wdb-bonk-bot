export const WIDTH = 730;
export const HEIGHT = 500;
export const HALF_W = 365;
export const HALF_H = 250;
export const LEFT_WALL_X = 35;
export const RIGHT_WALL_X = 695;
export const FLOOR_Y = 462.5;
export const GOAL_Y = 408;
export const PLAYER_MAX_V = 400;
export const BALL_MAX_V = 600;
export const TEAM_RED = 2;
export const TEAM_BLUE = 3;
export const LEFT = 1;
export const RIGHT = 2;
export const UP = 4;
export const DOWN = 8;
export const HEAVY = 16;
export const GRAPPLE = 32;

export const ACTION_TABLE = (() => {
  const out = [];
  for (const h of [0, LEFT, RIGHT]) for (const v of [0, UP, DOWN]) for (const m of [0, HEAVY, GRAPPLE]) out.push(h | v | m);
  for (const h of [0, LEFT, RIGHT]) for (const v of [0, UP, DOWN]) out.push(h | v | HEAVY | GRAPPLE);
  return out;
})();

const BIT_TO_IDX = new Map(ACTION_TABLE.map((b, i) => [b, i]));
export function bitsToActionIndex(bits) {
  let b = bits & 63;
  if ((b & (LEFT | RIGHT)) === (LEFT | RIGHT)) b = (b & ~(LEFT | RIGHT)) | LEFT;
  if ((b & (UP | DOWN)) === (UP | DOWN)) b &= ~(UP | DOWN);
  return BIT_TO_IDX.get(b) ?? 0;
}
export function mirrorBits(bits) {
  let rest = bits & ~(LEFT | RIGHT);
  if (bits & LEFT) rest |= RIGHT;
  if (bits & RIGHT) rest |= LEFT;
  return rest;
}

export const OBS_SIZE = 44;

function ballHazard(sx, sy, sxv, syv, bx, by, bxv, byv) {
  let x = bx, y = by, vx = bxv, vy = byv, px = sx, py = sy, pvx = sxv, pvy = syv;
  const inAir = py < 454.5;
  let minGap = Math.hypot(x - px, y - py) - 24.5, netThreat = 0;
  const dt = 1 / 30;
  for (let i = 1; i <= 36; i++) {
    vy += 4.0; x += vx * dt; y += vy * dt;
    if (y > 462.5) { y = 462.5; if (vy > 0) vy = 0; }
    else if (y < 17.5) { y = 17.5; if (vy < 0) vy = 0; }
    if (y < 324.5) {
      if (x < 35.0) { x = 35.0; if (vx < 0) vx = 0; }
      else if (x > 695.0) { x = 695.0; if (vx > 0) vx = 0; }
    } else if (x <= 35.0 && y <= 475.0) netThreat = 1;
    if (i <= 15) {
      if (inAir && py < 462.5) { pvy += 8.04; py = Math.min(463.0, py + pvy * dt); }
      px = Math.max(12.0, Math.min(353.0, px + pvx * dt));
      const g = Math.hypot(x - px, y - py) - 24.5;
      if (g < minGap) minGap = g;
    }
  }
  return [Math.max(-1, Math.min(3, minGap / 100)), netThreat];
}

export function buildObs(state, selfId, oppId, mirror, lastSentBits = 0, ctx = null) {
  const b = state.ball, d = state.discs[String(selfId)], o = oppId != null ? state.discs[String(oppId)] : null;
  const cx = (x) => (mirror ? WIDTH - x : x), cvx = (xv) => (mirror ? -xv : xv);
  const sx = cx(d?.x ?? 265), sy = d?.y ?? FLOOR_Y - 12, sxv = cvx(d?.xv ?? 0), syv = d?.yv ?? 0;
  const bx = cx(b.x), by = b.y, bxv = cvx(b.xv), byv = b.yv;
  const ox = o?.alive ? cx(o.x) : HALF_W, oy = o?.alive ? o.y : HALF_H, oxv = cvx(o?.xv ?? 0), oyv = o?.yv ?? 0;
  const ostam = o?.alive ? (o.stamina ?? 1000) : 1000;
  const [hazGap, netThreat] = ballHazard(sx, sy, sxv, syv, bx, by, bxv, byv);
  const sr = d?.alive && Array.isArray(d?.rope) ? d.rope : null;
  const orp = o?.alive && Array.isArray(o?.rope) ? o.rope : null;

  let zb = ctx ? (ctx.zb ?? 0) : 0;
  if (bx < HALF_W - 2) zb = 1;
  else if (bx > HALF_W + 2) zb = 0;
  if (ctx) ctx.zb = zb;

  const vals = [
    (sx - HALF_W) / HALF_W, (sy - HALF_H) / HALF_H, sxv / PLAYER_MAX_V, syv / PLAYER_MAX_V,
    (d?.grappleMs ?? 5000) / 5000, (d?.stamina ?? 1000) / 1000,
    d?.onFloor ?? true ? 1 : 0, d?.heavy ? 1 : 0, d?.holdingBall ? 1 : 0,
    (bx - HALF_W) / HALF_W, (by - HALF_H) / HALF_H, bxv / BALL_MAX_V, byv / BALL_MAX_V,
    (bx - sx) / HALF_W, (by - sy) / HALF_H, (bxv - sxv) / BALL_MAX_V, (byv - syv) / BALL_MAX_V,
    Math.hypot(bx - sx, by - sy) / 400,
    (ox - HALF_W) / HALF_W, (oy - HALF_H) / HALF_H, oxv / PLAYER_MAX_V, oyv / PLAYER_MAX_V,
    o?.holdingBall ? 1 : 0, o?.alive ?? false ? 1 : 0,
    (RIGHT_WALL_X - bx) / WIDTH, (GOAL_Y - by) / HEIGHT, (bx - LEFT_WALL_X) / WIDTH, (GOAL_Y - by) / HEIGHT,
    zb, Math.min(Math.max(state.ftu ?? 0, 0), 90) / 90,
    ostam / 1000, ostam < 500 ? 1 : 0, o?.heavy ? 1 : 0, o?.onFloor ?? true ? 1 : 0, hazGap, netThreat,
    sr ? 1 : 0, sr ? (cx(sr[0]) - sx) / 120 : 0, sr ? (sr[1] - sy) / 120 : 0,
    orp ? 1 : 0, orp ? (cx(orp[0]) - ox) / 120 : 0, orp ? (orp[1] - oy) / 120 : 0,
    (lastSentBits & GRAPPLE) ? 1 : 0, (lastSentBits & HEAVY) ? 1 : 0,
  ];
  const out = new Float32Array(OBS_SIZE);
  for (let i = 0; i < OBS_SIZE; i++) out[i] = Math.max(-5, Math.min(5, Math.fround(vals[i])));
  return out;
}
