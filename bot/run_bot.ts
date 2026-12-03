import 'dotenv/config';
import {
  createRoom, joinRoom, decodeInitialState, parseInputFrame,
  TEAM_BLUE, TEAM_RED, type BonkRoom,
} from 'bonktools';
import { WdbEngine } from '../sim/wdb_engine.mjs';
import { ACTION_TABLE, buildObs, mirrorBits, type WdbState } from './features.js';
import { WdbPolicy } from './policy.js';

const POLICY_PATH = process.env.WDB_MODEL ?? 'models/wdb.policy.json';
const ROOM_URL = process.env.BONK_ROOM_URL;
const LAG_FRAMES = Number(process.env.WDB_LAG ?? '4');
const WANT_TEAM = (process.env.BONK_TEAM ?? 'blue').toLowerCase() === 'red' ? TEAM_RED : TEAM_BLUE;
const KEEP_HISTORY = 360;

const policy = WdbPolicy.fromFile(POLICY_PATH);
const engine = new WdbEngine();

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
  let loop: NodeJS.Timeout | null = null;

  // Sync telemetry
  let rbCount = 0;
  let rbMiss = 0;
  let oppDiffSum = 0;
  let oppDiffN = 0;
  let lastSyncLog = 0;

  const stopMatch = (reason?: string) => {
    if (active && reason) console.log('[bot] match stopped:', reason);
    active = false;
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
    // Deduplicate same packet arriving from both WebRTC peer-input and Socket.IO pkt7!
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
    rbCount = 0; rbMiss = 0; oppDiffSum = 0; oppDiffN = 0; lastSyncLog = 0;
    history = new Map([[0, { rawState: engine.getRawState(), held: {}, ftu: initState.ftu }]]);
    active = true;

    console.log('[bot] match started', { me, opp, lagFrames: LAG_FRAMES, ftu: initState.ftu });

    loop = setInterval(() => {
      if (!active) return;
      const nowFrame = Math.floor((Date.now() - startedAtMs) * 30 / 1000);
      const targetFrame = Math.max(0, nowFrame - LAG_FRAMES);
      let latestState: WdbState = engine.getState();

      if (rolledBackState) { latestState = rolledBackState; rolledBackState = null; }
      while (simFrame < targetFrame) {
        latestState = stepOneFrame(simFrame);
        simFrame++;
        if (prevFtu <= 0 && latestState.ftu > 0 && lastSentBits !== 0) {
          room.sendInput(0); lastSentBits = 0;
        }
        prevFtu = latestState.ftu;
      }

      if (simFrame > lastDecisionFrame) {
        lastDecisionFrame = simFrame;
        const d = latestState.discs[String(me.id)];
        let bits = 0;
        if (d && d.alive && latestState.ftu < 0) {
          const mirror = me.team === TEAM_RED;
          const obs = buildObs(latestState, me.id, opp.id, mirror);
          const rawBits = ACTION_TABLE[policy.act(obs)] ?? 0;
          bits = mirror ? mirrorBits(rawBits) : rawBits;
        }
        if (bits !== lastSentBits) {
          lastSentBits = bits;
          const sent = room.sendInput(bits);
          queueInput(me.id, bits, sent.f);
        }
        if (simFrame - lastSyncLog >= 150) {
          lastSyncLog = simFrame;
          const o = latestState.discs[String(opp.id)];
          const avgDiff = oppDiffN ? (oppDiffSum / oppDiffN).toFixed(1) : 'n/a';
          const fmt = (p?: { x: number; y: number; alive: boolean }) => p?.alive ? `(${Math.round(p.x)},${Math.round(p.y)})` : 'DEAD';
          console.log(`[f=${simFrame} sync] me=${fmt(d)} opp=${fmt(o)} ball=(${Math.round(latestState.ball.x)},${Math.round(latestState.ball.y)}) | rb=${rbCount} miss=${rbMiss} oppDiff=${avgDiff}f`);
          rbCount = 0; rbMiss = 0; oppDiffSum = 0; oppDiffN = 0;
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
