import 'dotenv/config';
import http from 'node:http';
import crypto from 'node:crypto';
import type { Duplex } from 'node:stream';
import {
  createRoom, joinRoom, decodeInitialState, parseInputFrame,
  TEAM_BLUE, TEAM_RED, type BonkRoom,
} from 'bonktools';
import { WdbEngine } from '../sim/wdb_engine.mjs';
import { ACTION_TABLE, buildObs, mirrorBits, type DiscState, type WdbState } from './features.js';
import { WdbPolicy } from './policy.js';

const POLICY_PATH = process.env.WDB_MODEL ?? 'models/wdb.policy.json';
const ROOM_URL = process.env.BONK_ROOM_URL;
const LAG_FRAMES = Number(process.env.WDB_LAG ?? '3');
const WANT_TEAM = (process.env.BONK_TEAM ?? 'blue').toLowerCase() === 'red' ? TEAM_RED : TEAM_BLUE;
const RELAY_PORT = Number(process.env.WDB_RELAY_PORT ?? '0');
const RELAY_KEY = process.env.WDB_RELAY_KEY ?? '';
const KEEP_HISTORY = 360;

const policy = WdbPolicy.fromFile(POLICY_PATH);
const engine = new WdbEngine();

type RopePt = [number, number] | null;
type RelayDiscTuple = [number, number, number, number, number, number, number, RopePt?];
interface RelayPkt {
  ball: [number, number, number, number];
  discs: RelayDiscTuple[];
}

function startRelayWs(port: number, secretKey: string, onPacket: (pkt: RelayPkt) => void): void {
  const srv = http.createServer((_req, res) => {
    res.writeHead(200, { 'Content-Type': 'text/plain' });
    res.end('WDB Relay OK');
  });
  srv.on('upgrade', (req: http.IncomingMessage, socket: Duplex) => {
    const url = new URL(req.url ?? '/', 'http://localhost');
    if (secretKey && url.searchParams.get('key') !== secretKey) {
      socket.write('HTTP/1.1 403 Forbidden\r\n\r\n');
      socket.destroy();
      return;
    }
    const key = req.headers['sec-websocket-key'];
    if (typeof key !== 'string') { socket.destroy(); return; }
    const accept = crypto.createHash('sha1').update(key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').digest('base64');
    socket.write(
      `HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n`,
    );
    console.log('[relay] Chrome userscript connected!');

    let buf: Buffer = Buffer.alloc(0);
    let fragChunks: Buffer[] = [];
    socket.on('data', (chunk: Buffer) => {
      buf = buf.length ? Buffer.concat([buf, chunk]) : chunk;
      while (buf.length >= 2) {
        const b0 = buf[0]!, b1 = buf[1]!;
        const fin = (b0 & 0x80) !== 0;
        const op = b0 & 0x0f;
        const masked = (b1 & 0x80) !== 0;
        let len = b1 & 0x7f;
        let off = 2;
        if (len === 126) { if (buf.length < 4) break; len = buf.readUInt16BE(2); off = 4; }
        else if (len === 127) { if (buf.length < 10) break; len = Number(buf.readBigUInt64BE(2)); off = 10; }
        const need = off + (masked ? 4 : 0) + len;
        if (buf.length < need) break;
        const payload = Buffer.allocUnsafe(len);
        if (masked) {
          const m = [buf[off]!, buf[off + 1]!, buf[off + 2]!, buf[off + 3]!];
          off += 4;
          for (let i = 0; i < len; i++) payload[i] = buf[off + i]! ^ m[i & 3]!;
        } else {
          buf.copy(payload, 0, off, off + len);
        }
        buf = buf.subarray(need);
        if (op === 0x8) { socket.end(); return; }
        if (op === 0x9) {
          const pong = Buffer.alloc(2 + payload.length);
          pong[0] = 0x8a; pong[1] = payload.length;
          payload.copy(pong, 2);
          socket.write(pong);
          continue;
        }
        if (op === 0x1 || op === 0x0) {
          fragChunks.push(payload);
          if (fin) {
            const msg = Buffer.concat(fragChunks).toString('utf8');
            fragChunks = [];
            try {
              const parsed = JSON.parse(msg) as RelayPkt;
              if (parsed && Array.isArray(parsed.ball) && Array.isArray(parsed.discs)) onPacket(parsed);
            } catch { /* ignore bad frame */ }
          }
        }
      }
    });
    socket.on('close', () => console.log('[relay] Chrome userscript disconnected.'));
    socket.on('error', () => {});
  });
  srv.listen(port, '127.0.0.1', () => {
    console.log(`[relay] listening on ws://127.0.0.1:${port}`);
  });
}

async function connect(): Promise<BonkRoom> {
  const user = process.env.BONK_USER;
  const pass = process.env.BONK_PASS;
  const auth = user && pass
    ? { type: 'registered' as const, username: user, password: pass }
    : { type: 'guest' as const, guestName: process.env.BONK_GUEST_NAME ?? 'WDB_Bot' };

  if (ROOM_URL) {
    console.log('Joining practice room:', ROOM_URL);
    for (let attempt = 1; attempt <= 3; attempt++) {
      try {
        return await joinRoom(ROOM_URL, { auth, password: process.env.BONK_ROOM_PASS ?? '', timeoutMs: 25000 });
      } catch (e) {
        console.warn(`[joinRoom attempt ${attempt}/3 failed]`, (e as Error).message);
        if (attempt === 3) throw e;
        await new Promise((r) => setTimeout(r, 1200));
      }
    }
  }
  if (auth.type !== 'registered') throw new Error('Set BONK_ROOM_URL to join your room.');
  const room = await createRoom({
    auth,
    desiredState: { roomName: 'WDB Practice Bot', password: process.env.BONK_ROOM_PASS ?? 'wdb123', maxPlayers: 4, mode: 'sp', rounds: 5 },
    hidden: true,
  });
  console.log('Room link:', room.shareLink);
  return room;
}

async function main() {
  const relay: {
    lastPkt: RelayPkt | null;
    lastAt: number;
    lastStamAt: number;
    lastInferAt: number;
    blueStam: number;
    redStam: number;
    blueMinMass: number;
    redMinMass: number;
    prevBallAtSpawn: boolean;
    ticks: number;
    driftSum: number;
    driftN: number;
    onTick: (() => void) | null;
    onRoundReset: (() => void) | null;
  } = {
    lastPkt: null, lastAt: 0, lastStamAt: 0, lastInferAt: 0,
    blueStam: 1000, redStam: 1000, blueMinMass: Infinity, redMinMass: Infinity,
    prevBallAtSpawn: false, ticks: 0, driftSum: 0, driftN: 0, onTick: null, onRoundReset: null,
  };

  if (RELAY_PORT > 0) {
    startRelayWs(RELAY_PORT, RELAY_KEY, (pkt) => {
      const now = Date.now();
      const gapMs = now - relay.lastAt;
      const [bx, by, bvx, bvy] = pkt.ball;
      const ballMoving = Math.hypot(bvx, bvy) > 1.5;
      const nearCenter = Math.hypot(bx - 365, by - 445) < 2.0 && !ballMoving;
      const blue = pkt.discs.find((d) => d[0] < 365) ?? null;
      const red = pkt.discs.find((d) => d[0] > 365) ?? null;

      const freshKickoff = nearCenter && !relay.prevBallAtSpawn && (!blue || Math.hypot(blue[2], blue[3]) < 1.5) && (!red || Math.hypot(red[2], red[3]) < 1.5);
      if (gapMs > 450 || freshKickoff) {
        relay.blueStam = 1000;
        relay.redStam = 1000;
        relay.lastStamAt = now;
        if (freshKickoff && relay.onRoundReset) relay.onRoundReset();
      }
      relay.prevBallAtSpawn = nearCenter;

      if (blue && blue[6] > 0.5 && blue[6] < relay.blueMinMass) relay.blueMinMass = blue[6];
      if (red && red[6] > 0.5 && red[6] < relay.redMinMass) relay.redMinMass = red[6];

      // Step stamina at true ~30Hz (ignoring Chrome rollback bursts!)
      if (now - relay.lastStamAt >= 28) {
        relay.lastStamAt = now;
        if (blue) {
          if (blue[5]) { relay.blueStam = Math.max(0, relay.blueStam - 4); if (relay.blueStam < 500) relay.blueStam = 0; }
          else { relay.blueStam = Math.min(1000, relay.blueStam + 3); }
        } else {
          relay.blueStam = 1000;
        }
        if (red) {
          if (red[5]) { relay.redStam = Math.max(0, relay.redStam - 4); if (relay.redStam < 500) relay.redStam = 0; }
          else { relay.redStam = Math.min(1000, relay.redStam + 3); }
        } else {
          relay.redStam = 1000;
        }
      }

      relay.lastPkt = pkt;
      relay.lastAt = now;
      relay.ticks++;
      if (relay.onTick && (now - relay.lastInferAt >= 22)) {
        relay.lastInferAt = now;
        relay.onTick();
      }
    });
  }

  const applyRelay = (simState: WdbState, meId: number, oppId: number, meTeam: number): { state: WdbState; live: boolean } => {
    const pkt = relay.lastPkt;
    if (!pkt || Date.now() - relay.lastAt > 450) return { state: simState, live: false };
    const [bx, by, bvx, bvy] = pkt.ball;
    const blue = pkt.discs.find((d) => d[0] < 365) ?? null;
    const red = pkt.discs.find((d) => d[0] > 365) ?? null;

    if ((simState.ftu ?? 0) < 0 && simState.discs[String(meId)]?.alive) {
      relay.driftSum += Math.hypot(simState.ball.x - bx, simState.ball.y - by);
      relay.driftN++;
    }

    const mkDisc = (raw: RelayDiscTuple | null, team: number, stam: number, minM: number, fb?: DiscState): DiscState => {
      if (!raw) {
        return {
          ...(fb ?? {}),
          x: team === TEAM_BLUE ? 265 : 465, y: 463, xv: 0, yv: 0,
          team, alive: false, heavy: false, stamina: 1000, grappleMs: 5000, onFloor: false, holdingBall: false, rope: null,
        } as DiscState;
      }
      const [x, y, xv, yv, holdBall, , mass, ropePt] = raw;
      const heavy = minM < Infinity && mass > 0.5 ? mass > minM * 1.08 : (fb?.heavy ?? false);
      return {
        ...(fb ?? {}),
        x, y, xv, yv, team, alive: true, heavy,
        stamina: stam, grappleMs: (stam / 1000) * 5000,
        onFloor: y >= 446 && Math.abs(yv) < 25,
        holdingBall: !!holdBall,
        rope: ropePt ?? null,
      } as DiscState;
    };

    const meIsBlue = meTeam === TEAM_BLUE;
    const discs: Record<string, DiscState> = {
      ...simState.discs,
      [String(meId)]: mkDisc(meIsBlue ? blue : red, meTeam, meIsBlue ? relay.blueStam : relay.redStam, meIsBlue ? relay.blueMinMass : relay.redMinMass, simState.discs[String(meId)]),
      [String(oppId)]: mkDisc(meIsBlue ? red : blue, meIsBlue ? TEAM_RED : TEAM_BLUE, meIsBlue ? relay.redStam : relay.blueStam, meIsBlue ? relay.redMinMass : relay.blueMinMass, simState.discs[String(oppId)]),
    };
    const anyMoving = Math.hypot(bvx, bvy) > 1.5
      || (blue !== null && Math.hypot(blue[2], blue[3]) > 1.5)
      || (red !== null && Math.hypot(red[2], red[3]) > 1.5);
    const ftu = ((simState.ftu ?? 0) < 0 || anyMoving) ? -1 : simState.ftu;
    return {
      state: { ...simState, ball: { x: bx, y: by, xv: bvx, yv: bvy }, discs, ftu },
      live: true,
    };
  };

  const room = await connect();
  room.enableAntiAfk();

  let active = false;
  let startedAtMs = 0;
  let simFrame = 0;
  let lastDecisionFrame = -999;
  let lastSentBits = 0;
  let prevFtu = 90;
  let heldActions: Record<string, number> = {};
  let inputLog = new Map<number, Record<string, number>>();
  let history = new Map<number, { rawState: unknown; held: Record<string, number>; ftu: number }>();
  let seenInputs = new Map<number, string[]>();
  let rolledBackState: WdbState | null = null;
  let latestSimState: WdbState = engine.getState();
  let loop: NodeJS.Timeout | null = null;

  let rbCount = 0;
  let rbMiss = 0;
  let oppDiffSum = 0;
  let oppDiffN = 0;
  let lastSyncLog = 0;

  const stopMatch = (reason?: string) => {
    if (active && reason) console.log('[bot] match stopped:', reason);
    active = false;
    relay.onTick = null;
    relay.onRoundReset = null;
    if (loop) { clearInterval(loop); loop = null; }
    if (lastSentBits !== 0) { room.sendInput(0); lastSentBits = 0; }
  };

  if (room.state.myId !== null) {
    const me = room.state.players.get(room.state.myId);
    if (me && me.team !== WANT_TEAM) room.joinTeam(WANT_TEAM);
  }

  const stepOneFrame = (f: number): WdbState => {
    const atF = inputLog.get(f);
    if (atF) Object.assign(heldActions, atF);
    const res = engine.step(heldActions, 1);
    history.set(f + 1, {
      rawState: engine.getRawState(),
      held: { ...heldActions },
      ftu: res.state.ftu,
    });
    const cutoff = f - KEEP_HISTORY;
    if (cutoff > 0) {
      history.delete(cutoff);
      inputLog.delete(cutoff);
    }
    return res.state;
  };

  const queueInput = (playerId: number, bits: number, f: number, seq = -1, src?: string) => {
    if (!active) return;
    if (src) {
      const key = `${bits}:${f & 65535}:${seq & 255}`;
      const list = seenInputs.get(playerId) ?? [];
      if (list.includes(key)) return;
      list.push(key);
      if (list.length > 96) list.shift();
      seenInputs.set(playerId, list);
      if (playerId !== room.state.myId) {
        oppDiffSum += (f - simFrame);
        oppDiffN++;
      }
    }

    let bucket = inputLog.get(f);
    if (!bucket) { bucket = {}; inputLog.set(f, bucket); }
    bucket[String(playerId)] = bits;

    if (f < simFrame) {
      if (history.has(f)) {
        rbCount++;
        const snap = history.get(f)!;
        engine.setRawState(snap.rawState);
        heldActions = { ...snap.held };
        prevFtu = snap.ftu;
        rolledBackState = null;
        for (let t = f; t < simFrame; t++) {
          if (t > f && rolledBackState) prevFtu = rolledBackState.ftu;
          rolledBackState = stepOneFrame(t);
        }
      } else {
        rbMiss++;
        heldActions[String(playerId)] = bits;
      }
    }
  };

  room.on('peer-input', (ev) => {
    if (ev.playerId === room.state.myId) return;
    const parsed = parseInputFrame(ev.data);
    if (!parsed) return;
    const nowF = Math.floor((Date.now() - startedAtMs) * 30 / 1000);
    const f = Math.max(0, parsed.f + Math.round((nowF - parsed.f) / 65536) * 65536);
    queueInput(ev.playerId, parsed.i, f, parsed.c ?? 0, 'webrtc');
  });

  room.on('raw-packet', (pkt: unknown) => {
    const p = pkt as { type?: string; raw?: unknown[] };
    if (!p || p.type !== 'UNKNOWN' || !Array.isArray(p.raw)) return;
    const [id, playerId, data] = p.raw;
    if (id === 7 && typeof playerId === 'number' && playerId !== room.state.myId && data && typeof (data as { i?: number; f?: number }).i === 'number') {
      const d = data as { i: number; f: number; c?: number };
      queueInput(playerId, d.i, d.f, d.c ?? 0, 'pkt7');
    }
  });

  room.on('game-start', (pkt) => {
    stopMatch();
    startedAtMs = Date.now();
    (room as any).gameStartedAtMs = startedAtMs;

    const myId = room.state.myId;
    if (myId === null) return;

    const lineup: Array<{ id: number; team: number } | null> = [];
    const activePlayers: Array<{ id: number; team: number }> = [];
    for (const p of room.state.players.values()) {
      if (p.team === TEAM_RED || p.team === TEAM_BLUE) {
        lineup[p.id] = { id: p.id, team: p.team };
        activePlayers.push({ id: p.id, team: p.team });
      }
    }
    const me = activePlayers.find((p) => p.id === myId);
    const opp = activePlayers.find((p) => p.id !== myId && p.team !== me?.team);
    if (!me || !opp) return;

    let decodedIS: unknown = null;
    if (pkt?.is) {
      try { decodedIS = decodeInitialState(pkt.is); } catch (err) { console.warn('[bot] decodeInitialState fallback:', err); }
    }
    const initState = engine.reset(lineup, 0, { initialState: decodedIS ?? undefined, gs: pkt?.gs as Record<string, unknown> });

    simFrame = 0;
    lastDecisionFrame = -999;
    lastSentBits = 0;
    prevFtu = initState.ftu;
    heldActions = {};
    inputLog = new Map();
    seenInputs = new Map();
    rolledBackState = null;
    latestSimState = initState;
    rbCount = 0; rbMiss = 0; oppDiffSum = 0; oppDiffN = 0; lastSyncLog = 0;
    relay.blueStam = 1000; relay.redStam = 1000; relay.prevBallAtSpawn = false;
    relay.ticks = 0; relay.driftSum = 0; relay.driftN = 0;
    history = new Map([[0, { rawState: engine.getRawState(), held: {}, ftu: initState.ftu }]]);
    let obsCtx = { zb: 0 };
    relay.onRoundReset = () => {
      if (!active) return;
      const rs = engine.reset(lineup, 0, { gs: pkt?.gs as Record<string, unknown>, skipCountdown: false });
      startedAtMs = Date.now(); obsCtx = { zb: 0 };
      simFrame = 0; lastDecisionFrame = -999; lastSentBits = 0; prevFtu = rs.ftu;
      heldActions = {}; inputLog = new Map(); seenInputs = new Map(); rolledBackState = null;
      latestSimState = rs; relay.driftSum = 0; relay.driftN = 0;
      history = new Map([[0, { rawState: engine.getRawState(), held: {}, ftu: rs.ftu }]]);
    };
    active = true;

    const decide = (simSt: WdbState): { state: WdbState; live: boolean } => {
      const ov = applyRelay(simSt, me.id, opp.id, me.team);
      const useState = ov.state;
      const d = useState.discs[String(me.id)];
      let bits = 0;
      const pauseStale = RELAY_PORT > 0 && relay.lastAt > 0 && (Date.now() - relay.lastAt > 1200);
      if (!pauseStale && d && d.alive && (useState.ftu ?? 0) < 0) {
        const mirror = me.team === TEAM_RED;
        const obs = buildObs(useState, me.id, opp.id, mirror, lastSentBits, obsCtx);
        const rawBits = ACTION_TABLE[policy.act(obs)] ?? 0;
        bits = mirror ? mirrorBits(rawBits) : rawBits;
      }
      if (bits !== lastSentBits) {
        lastSentBits = bits;
        const sent = room.sendInput(bits);
        queueInput(me.id, bits, sent.f);
      }
      return ov;
    };

    relay.onTick = () => {
      if (!active) return;
      decide(latestSimState);
    };

    console.log('[bot] match started', { me, opp, lagFrames: LAG_FRAMES, ftu: initState.ftu, relay: RELAY_PORT > 0 });

    loop = setInterval(() => {
      if (!active) return;
      const nowFrame = Math.floor((Date.now() - startedAtMs) * 30 / 1000);
      const targetFrame = Math.max(0, nowFrame - LAG_FRAMES);
      if (rolledBackState) { latestSimState = rolledBackState; rolledBackState = null; }
      while (simFrame < targetFrame) {
        latestSimState = stepOneFrame(simFrame);
        simFrame++;
        if (prevFtu <= 0 && latestSimState.ftu > 0 && lastSentBits !== 0) {
          room.sendInput(0); lastSentBits = 0;
        }
        prevFtu = latestSimState.ftu;
      }

      if (simFrame > lastDecisionFrame) {
        lastDecisionFrame = simFrame;
        const ov = decide(latestSimState);
        if (simFrame - lastSyncLog >= 150) {
          lastSyncLog = simFrame;
          const st = ov.state;
          const d = st.discs[String(me.id)];
          const o = st.discs[String(opp.id)];
          const avgDiff = oppDiffN ? (oppDiffSum / oppDiffN).toFixed(1) : 'n/a';
          const avgDrift = relay.driftN ? (relay.driftSum / relay.driftN).toFixed(1) : '0.0';
          const fmt = (p?: { x: number; y: number; alive: boolean }) => p?.alive ? `(${Math.round(p.x)},${Math.round(p.y)})` : 'DEAD';
          const rStr = ov.live ? `LIVE(${relay.ticks}f,drift=${avgDrift}px)` : (RELAY_PORT > 0 ? 'WAIT' : 'OFF');
          console.log(`[f=${simFrame} sync] me=${fmt(d)} opp=${fmt(o)} ball=(${Math.round(st.ball.x)},${Math.round(st.ball.y)}) | rb=${rbCount} miss=${rbMiss} oppDiff=${avgDiff}f | relay=${rStr}`);
          rbCount = 0; rbMiss = 0; oppDiffSum = 0; oppDiffN = 0;
          relay.ticks = 0; relay.driftSum = 0; relay.driftN = 0;
        }
      }
    }, 33);
  });

  room.on('game-end', () => stopMatch('game-end'));
  room.on('ready-change', () => stopMatch('ready-change'));
  room.on('all-ready-reset', () => stopMatch('all-ready-reset'));
  room.on('map-switch', () => stopMatch('map-switch'));
  room.on('gamemode-change', () => stopMatch('gamemode-change'));
  room.on('host-leave', () => stopMatch('host-leave'));
  room.on('room-dead', (r) => stopMatch(`room-dead: ${String(r)}`));
}

main().catch((err) => { console.error(err); process.exit(1); });
