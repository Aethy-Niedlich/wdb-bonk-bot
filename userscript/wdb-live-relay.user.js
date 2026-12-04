// ==UserScript==
// @name         WDB Live Relay (0.00px Drift)
// @namespace    wdb-practice-bot
// @version      1.1.0
// @description  Private/practice rooms only. Streams live Box2D positions, masses & rope anchors to your Colab bot.
// @match        https://bonk.io/gameframe-release.html*
// @run-at       document-start
// @grant        none
// ==/UserScript==

(function () {
  'use strict';
  if (window.__wdbRelay) return;

  var MODULE_NAME = 'physics/box2dweb/Box2DModuleGJMod';
  var PPM = 12;
  var STORAGE_KEY = 'wdb_relay_ws_url';
  var ws = null;
  var wsUrl = '';
  var hooked = false;
  var statusText = 'OFF';
  var lastSend = 0;
  var sentCount = 0;
  var ui = {};

  function r2(n) { return Math.round(n * 100) / 100; }

  function bodyRadius(body) {
    try {
      for (var f = body.GetFixtureList(); f; f = f.GetNext()) {
        var sh = f.GetShape();
        if (sh && typeof sh.GetRadius === 'function') return sh.GetRadius();
      }
    } catch (e) {}
    return null;
  }

  function readFrame(world) {
    var ballBody = null, ballArr = null;
    var discBodies = [];
    for (var b = world.GetBodyList(); b; b = b.GetNext()) {
      if (b.GetType() !== 2) continue;
      var r = bodyRadius(b);
      if (r === null) continue;
      var p = b.GetPosition(), v = b.GetLinearVelocity();
      if (r > 1.02 && r < 1.15) {
        ballBody = b;
        ballArr = [r2(p.x * PPM), r2(p.y * PPM), r2(v.x * PPM), r2(v.y * PPM)];
      } else if (r > 0.85 && r <= 1.02) {
        var m = 0;
        try { if (typeof b.GetMass === 'function') m = r2(b.GetMass()); } catch (e) {}
        discBodies.push({ body: b, x: r2(p.x * PPM), y: r2(p.y * PPM), xv: r2(v.x * PPM), yv: r2(v.y * PPM), m: m });
      }
    }
    if (!ballBody) return null;

    var joints = [];
    try {
      for (var j = world.GetJointList(); j; j = j.GetNext()) {
        if (j.GetType() === 3) joints.push(j);
      }
    } catch (e) {}

    var discs = [];
    for (var i = 0; i < discBodies.length; i++) {
      var d = discBodies[i];
      var roped = 0, holdBall = 0, ropePt = null;
      for (var k = 0; k < joints.length; k++) {
        var jt = joints[k], a = jt.GetBodyA(), c = jt.GetBodyB();
        if (a === d.body || c === d.body) {
          roped = 1;
          var other = a === d.body ? c : a;
          if (other === ballBody) holdBall = 1;
          try {
            var anc = (a === d.body) ? jt.GetAnchorB() : jt.GetAnchorA();
            if (anc) ropePt = [r2(anc.x * PPM), r2(anc.y * PPM)];
          } catch (e) {}
          if (!ropePt && other === ballBody) ropePt = [ballArr[0], ballArr[1]];
        }
      }
      discs.push([d.x, d.y, d.xv, d.yv, holdBall, roped, d.m, ropePt]);
    }
    return { ball: ballArr, discs: discs };
  }

  function installHook(physics) {
    var proto = physics.Dynamics.b2World.prototype;
    var original = proto.Step;
    proto.Step = function () {
      var res = original.apply(this, arguments);
      if (ws && ws.readyState === 1) {
        try {
          var pkt = readFrame(this);
          if (pkt) {
            ws.send(JSON.stringify(pkt));
            sentCount++;
            lastSend = Date.now();
          }
        } catch (e) {}
      }
      return res;
    };
    hooked = true;
    refreshUI();
  }

  var timer = setInterval(function () {
    try {
      var ph = window.requirejs && window.requirejs.s.contexts._.defined[MODULE_NAME];
      if (ph) { clearInterval(timer); installHook(ph); }
    } catch (e) {}
  }, 200);

  function connect(url) {
    url = (url || '').trim();
    if (!url) return;
    if (url.indexOf('https://') === 0) url = 'wss://' + url.slice(8);
    if (url.indexOf('http://') === 0) url = 'ws://' + url.slice(7);
    wsUrl = url;
    try { localStorage.setItem(STORAGE_KEY, url); } catch (e) {}
    if (ws) { try { ws.close(); } catch (e) {} ws = null; }
    statusText = 'CONNECTING';
    refreshUI();
    try {
      var sock = new WebSocket(url);
      ws = sock;
      sock.onopen = function () { if (ws === sock) { statusText = 'CONNECTED'; refreshUI(); } };
      sock.onclose = function () { if (ws === sock) { statusText = 'OFF'; ws = null; refreshUI(); } };
      sock.onerror = function () { if (ws === sock) { statusText = 'ERR (check URL)'; refreshUI(); } };
    } catch (e) {
      statusText = 'BLOCKED: ' + e.message;
      refreshUI();
    }
  }

  function disconnect() {
    if (ws) { try { ws.close(); } catch (e) {} ws = null; }
    statusText = 'OFF';
    refreshUI();
  }

  function mkBtn(lbl, fn) {
    var b = document.createElement('button');
    b.textContent = lbl;
    b.tabIndex = -1;
    b.style.cssText = 'margin-left:5px;padding:2px 7px;font:11px sans-serif;cursor:pointer;background:#334155;color:#fff;border:1px solid #64748b;border-radius:4px';
    b.addEventListener('mousedown', function (e) { e.preventDefault(); });
    b.addEventListener('click', fn);
    return b;
  }

  function refreshUI() {
    if (!ui.badge) return;
    var active = ws && ws.readyState === 1 && (Date.now() - lastSend < 400);
    ui.badge.textContent = active ? 'RELAY LIVE' : ('RELAY ' + statusText);
    ui.badge.style.background = active ? '#15803d' : (statusText === 'CONNECTED' ? '#0284c7' : '#334155');
    ui.sub.textContent = (hooked ? 'hooked' : 'loading...') + ' | pkts:' + sentCount;
  }

  function buildUI() {
    var box = document.createElement('div');
    box.style.cssText = 'position:fixed;right:8px;bottom:8px;z-index:2147483647;background:rgba(15,23,42,0.92);color:#e2e8f0;font:11px/1.3 sans-serif;padding:5px 8px;border:1px solid #475569;border-radius:6px;user-select:none';
    ui.badge = document.createElement('span');
    ui.badge.style.cssText = 'font-weight:bold;padding:2px 6px;border-radius:4px;margin-right:4px';
    ui.sub = document.createElement('span');
    ui.sub.style.cssText = 'color:#94a3b8;margin-left:4px';
    box.appendChild(ui.badge);
    box.appendChild(mkBtn('Connect', function () {
      var prev = '';
      try { prev = localStorage.getItem(STORAGE_KEY) || ''; } catch (e) {}
      var u = prompt('Paste the wss://... link printed by Colab:', wsUrl || prev);
      if (u) connect(u);
    }));
    box.appendChild(mkBtn('Off', disconnect));
    box.appendChild(ui.sub);
    document.body.appendChild(box);
    refreshUI();
    setInterval(refreshUI, 500);
  }

  window.__wdbRelay = { connect: connect, disconnect: disconnect };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', buildUI);
  else buildUI();
})();
