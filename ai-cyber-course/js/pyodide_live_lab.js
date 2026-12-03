/* Tab 2: Python, SQL & ALE Risk Lab.
   Real CPython (Pyodide/WebAssembly via window.StudioPyBridge) with a JS fast path while it loads.
   Every run returns a RESULT dict that drives the visualizer and the multi-run history chart. */
(function () {
  'use strict';
  const editor = document.getElementById('py-editor');
  const consoleOut = document.getElementById('py-console');
  const vizCanvas = document.getElementById('py-viz-canvas');
  const histCanvas = document.getElementById('py-history-canvas');
  const runtimePill = document.getElementById('py-runtime-pill');
  if (!editor || !vizCanvas || !histCanvas) return;

  const vctx = vizCanvas.getContext('2d');
  const hctx = histCanvas.getContext('2d');
  let activePreset = 'sensor';
  let runHistory = [];
  let running = false;

  const presets = {
    sensor: {
      title: 'CPython Editor — Integrity residual detector',
      tweaks: [
        { label: 'Too tight: threshold 2.2 -> 0.3 (false alarms)', patch: ['THRESHOLD = 2.2', 'THRESHOLD = 0.3'] },
        { label: 'Too loose: threshold 2.2 -> 5.5 (missed spoofs)', patch: ['THRESHOLD = 2.2', 'THRESHOLD = 5.5'] },
        { label: 'More spoofed readings (4 -> 8)', patch: ['SPOOF_COUNT = 4', 'SPOOF_COUNT = 8'] }
      ],
      code: [
        'import random',
        '',
        '# Integrity (the I in CIA): a reading is trusted only if it agrees with physics.',
        '# Same rule as check_physics_integrity() in the Tab 1 Guardian Agent.',
        'THRESHOLD = 2.2      # mm/s of disagreement we tolerate',
        'SPOOF_COUNT = 4      # attacker-forged readings at the end of the window',
        'random.seed(42)',
        '',
        'points = []',
        'for i in range(24):',
        '    amp = round(12.0 + 0.35 * i + random.uniform(-0.5, 0.5), 2)      # motor current (A)',
        '    true_vib = 0.85 * amp - 6.0 + random.uniform(-0.4, 0.4)          # physics',
        '    spoof = i >= 24 - SPOOF_COUNT',
        '    vib = round(true_vib - 5.2 if spoof else true_vib, 2)            # forged low vibration',
        '    residual = abs((0.85 * amp - 6.0) - vib)',
        '    points.append({"x": amp, "y": vib, "spoof": spoof, "flagged": residual >= THRESHOLD})',
        '',
        'tp = sum(p["spoof"] and p["flagged"] for p in points)',
        'fp = sum((not p["spoof"]) and p["flagged"] for p in points)',
        'fn = SPOOF_COUNT - tp',
        'recall = round(100.0 * tp / max(1, SPOOF_COUNT), 1)',
        'print(f"THRESHOLD={THRESHOLD}: caught {tp}/{SPOOF_COUNT} spoofs, {fp} false alarms, recall {recall}%")',
        '',
        'RESULT = {',
        '    "mode": "scatter", "score": recall,',
        '    "metrics": [',
        '        {"l": "Spoofs caught", "v": f"{tp}/{SPOOF_COUNT}", "c": "emerald" if fn == 0 else "amber"},',
        '        {"l": "False alarms", "v": str(fp), "c": "emerald" if fp <= 1 else "amber"},',
        '        {"l": "Recall", "v": f"{recall}%", "c": "cyan"},',
        '        {"l": "Missed spoofs", "v": str(fn), "c": "emerald" if fn == 0 else "red"},',
        '    ],',
        '    "points": points,',
        '}'
      ].join('\n')
    },
    sqlite: {
      title: 'CPython Editor — Live SQLite least-privilege RBAC',
      tweaks: [
        { label: 'Switch to parameterized + masked view', patch: ['USE_SAFE_MODE = False', 'USE_SAFE_MODE = True'] },
        { label: 'Switch back to the AI-drafted query', patch: ['USE_SAFE_MODE = True', 'USE_SAFE_MODE = False'] }
      ],
      code: [
        'import sqlite3',
        '',
        '# Confidentiality (the C in CIA): least-privilege RBAC with a real sqlite3 database.',
        'USE_SAFE_MODE = False',
        'PAYLOAD = "Northeast\' OR \'1\'=\'1"',
        '',
        'conn = sqlite3.connect(":memory:")',
        'cur = conn.cursor()',
        'cur.executescript("""',
        'CREATE TABLE patients(id INT, name TEXT, ssn TEXT, region TEXT, billed REAL);',
        'INSERT INTO patients VALUES',
        ' (101,\'E. Alvarez\',\'000-11-2841\',\'Northeast\',1200),',
        ' (102,\'M. Reed\',\'000-44-9032\',\'Northeast\',2450),',
        ' (103,\'P. Nair\',\'000-78-5190\',\'Midwest\',980),',
        ' (104,\'D. Okafor\',\'000-92-1147\',\'West\',4100);',
        'CREATE VIEW analyst_masked_view AS',
        ' SELECT id, \'REDACTED\' AS name, \'XXX-XX-\'||substr(ssn,-4) AS ssn_mask, region, billed FROM patients;',
        '""")',
        '',
        'if USE_SAFE_MODE:',
        '    rows = cur.execute("SELECT * FROM analyst_masked_view WHERE region = ?", (PAYLOAD,)).fetchall()',
        '    legit = cur.execute("SELECT * FROM analyst_masked_view WHERE region = ?", ("Northeast",)).fetchall()',
        '    leaked, defense = 0, 100.0',
        '    print(f"[SAFE] payload returned {len(rows)} rows; legitimate Northeast query returned {len(legit)} masked rows")',
        'else:',
        '    query = f"SELECT * FROM patients WHERE region = \'{PAYLOAD}\'"',
        '    rows = cur.execute(query).fetchall()',
        '    leaked, defense = len(rows), 0.0',
        '    print(f"[VULNERABLE] injection dumped {len(rows)} raw rows with SSNs:")',
        '    for r in rows:',
        '        print("   ", r)',
        '',
        'RESULT = {',
        '    "mode": "bars", "score": defense,',
        '    "metrics": [',
        '        {"l": "Defense score", "v": f"{int(defense)}%", "c": "emerald" if USE_SAFE_MODE else "red"},',
        '        {"l": "PII rows leaked", "v": str(leaked), "c": "emerald" if leaked == 0 else "red"},',
        '        {"l": "Query mode", "v": "MASKED" if USE_SAFE_MODE else "RAW *", "c": "cyan"},',
        '        {"l": "Injection", "v": "BLOCKED" if USE_SAFE_MODE else "BYPASSED", "c": "emerald" if USE_SAFE_MODE else "red"},',
        '    ],',
        '    "points": [',
        '        {"label": "Authorized", "val": 2, "color": "#10b981"},',
        '        {"label": "Leaked rows", "val": leaked, "color": "#ef4444"},',
        '        {"label": "SSNs exposed", "val": leaked, "color": "#f59e0b"},',
        '    ],',
        '}'
      ].join('\n')
    },
    threshold: {
      title: 'CPython Editor — ALE = SLE × ARO & ROSI optimizer',
      tweaks: [
        { label: 'Double ARO (2.4 -> 4.8 incidents/yr)', patch: ['ARO = 2.4', 'ARO = 4.8'] },
        { label: 'Raise exposure factor (0.15 -> 0.30)', patch: ['EXPOSURE_FACTOR = 0.15', 'EXPOSURE_FACTOR = 0.30'] },
        { label: 'Weaker controls ($45k -> $90k per 63% cut)', patch: ['RISK_DECAY_SPEND = 45_000', 'RISK_DECAY_SPEND = 90_000'] }
      ],
      code: [
        'import math',
        '',
        '# Classic intro-to-cybersecurity risk math, moved from an Excel risk matrix into Python.',
        '#   SLE  = asset value x exposure factor      (loss from one incident)',
        '#   ALE  = SLE x ARO                          (expected loss per year)',
        '#   ROSI = (ALE_before - ALE_after - spend) / spend',
        '# Gordon-Loeb (2002): spend no more than 1/e (about 37%) of the expected loss.',
        'ASSET_VALUE = 1_200_000       # PII vault + wire ledger ($), same asset as Tab 1',
        'EXPOSURE_FACTOR = 0.15        # share of asset value lost per incident',
        'ARO = 2.4                     # incidents per year without new controls',
        'RISK_DECAY_SPEND = 45_000     # each extra $45k removes ~63% of the remaining risk',
        '',
        'sle = ASSET_VALUE * EXPOSURE_FACTOR',
        'ale_before = sle * ARO',
        'gordon_loeb_cap = ale_before / math.e',
        '',
        'curve, best = [], None',
        'for spend in range(0, 200_001, 10_000):',
        '    ale_after = ale_before * math.exp(-spend / RISK_DECAY_SPEND)',
        '    total = ale_after + spend',
        '    curve.append({"x": spend / 1000, "y": round(total)})',
        '    if best is None or total < best[2]:',
        '        best = (spend, ale_after, total)',
        '',
        'spend, ale_after, total = best',
        'rosi = (ale_before - ale_after - spend) / spend if spend else 0.0',
        '',
        '# SOC alert threshold: same trade-off, missed true alert vs analyst time on a false alarm',
        '# (10,000 events/day, 60 true incidents, analysts can work 180 alerts per day)',
        'MISSED_ALERT_COST, FP_COST, SOC_CAPACITY = 85_000, 250, 180',
        'best_tau, best_cost = 0.5, float("inf")',
        'for step in range(10, 96, 5):',
        '    tau = step / 100',
        '    tpr = 1 / (1 + math.exp(6.8 * (tau - 0.56)))',
        '    fpr = 0.24 * math.exp(-5.4 * tau)',
        '    alerts = 60 * tpr + 9940 * fpr',
        '    worked = min(1.0, SOC_CAPACITY / max(1.0, alerts))',
        '    cost = (60 - 60 * tpr * worked) * MISSED_ALERT_COST + 9940 * fpr * worked * FP_COST',
        '    if cost < best_cost:',
        '        best_tau, best_cost = tau, cost',
        '',
        'print(f"SLE ${sle:,.0f} | ALE before ${ale_before:,.0f}/yr | Gordon-Loeb cap ${gordon_loeb_cap:,.0f}")',
        'print(f"Optimal spend ${spend:,.0f} -> ALE after ${ale_after:,.0f}/yr, ROSI {rosi:.0%}")',
        'print(f"Within Gordon-Loeb cap: {spend <= gordon_loeb_cap} | SOC alert threshold tau = {best_tau:.2f}")',
        '',
        'RESULT = {',
        '    "mode": "curve",',
        '    "score": round(100 * (1 - ale_after / ale_before), 1),',
        '    "metrics": [',
        '        {"l": "ALE before", "v": f"${ale_before / 1000:,.0f}k", "c": "red"},',
        '        {"l": "ALE after", "v": f"${ale_after / 1000:,.0f}k", "c": "emerald"},',
        '        {"l": "ROSI", "v": f"{rosi:.0%}", "c": "cyan"},',
        '        {"l": "Optimal spend", "v": f"${spend / 1000:,.0f}k", "c": "amber"},',
        '    ],',
        '    "points": curve,',
        '    "best_x": spend / 1000,',
        '    "best_label": f"OPT ${spend / 1000:,.0f}k",',
        '    "x_label": "security spend ($k) vs ALE after + spend",',
        '}'
      ].join('\n')
    }
  };

  // ---------------- Visualizers ----------------
  function drawViz(res) {
    const w = vizCanvas.width, h = vizCanvas.height;
    vctx.fillStyle = '#020817';
    vctx.fillRect(0, 0, w, h);
    vctx.strokeStyle = 'rgba(51, 65, 85, 0.35)';
    vctx.lineWidth = 1;
    for (let y = 30; y < h - 20; y += 35) { vctx.beginPath(); vctx.moveTo(28, y); vctx.lineTo(w - 14, y); vctx.stroke(); }
    const pts = Array.isArray(res.points) ? res.points : [];
    if (!pts.length) return;

    if (res.mode === 'scatter') {
      pts.forEach(function (p) {
        const px = 34 + ((p.x - 11) / 11) * (w - 52);
        const py = h - 26 - ((p.y + 1) / 15) * (h - 46);
        vctx.fillStyle = p.spoof ? (p.flagged ? '#f59e0b' : '#ef4444') : (p.flagged ? '#a855f7' : '#06b6d4');
        vctx.beginPath();
        vctx.arc(px, Math.max(18, Math.min(h - 18, py)), p.spoof ? 5.2 : 3.8, 0, Math.PI * 2);
        vctx.fill();
      });
      vctx.font = '600 10px monospace';
      vctx.fillStyle = '#67e8f9'; vctx.fillText('NORMAL', 12, 14);
      vctx.fillStyle = '#fbbf24'; vctx.fillText('CAUGHT SPOOF', 72, 14);
      vctx.fillStyle = '#f87171'; vctx.fillText('MISSED', 168, 14);
      vctx.fillStyle = '#c084fc'; vctx.fillText('FALSE ALARM', 222, 14);
    } else if (res.mode === 'bars') {
      const maxV = Math.max(4, ...pts.map(function (p) { return p.val; }));
      pts.forEach(function (p, i) {
        const bx = 42 + i * 90;
        const bh = (p.val / maxV) * (h - 68);
        vctx.fillStyle = p.color;
        vctx.fillRect(bx, h - 32 - bh, 48, bh);
        vctx.fillStyle = '#e2e8f0';
        vctx.font = '700 11px monospace';
        vctx.fillText(String(p.val), bx + 18, h - 38 - bh);
        vctx.fillStyle = '#94a3b8';
        vctx.font = '10px sans-serif';
        vctx.fillText(p.label, bx - 4, h - 14);
      });
    } else if (res.mode === 'curve') {
      const xs = pts.map(function (p) { return p.x; });
      const minX = Math.min.apply(null, xs), maxX = Math.max.apply(null, xs);
      const maxY = Math.max.apply(null, pts.map(function (p) { return p.y; })) * 1.08;
      const X = function (x) { return 30 + ((x - minX) / Math.max(1e-9, maxX - minX)) * (w - 48); };
      const Y = function (y) { return h - 26 - (y / maxY) * (h - 50); };
      vctx.beginPath();
      pts.forEach(function (p, i) { if (i === 0) vctx.moveTo(X(p.x), Y(p.y)); else vctx.lineTo(X(p.x), Y(p.y)); });
      vctx.strokeStyle = '#06b6d4';
      vctx.lineWidth = 2.4;
      vctx.stroke();
      const bestX = res.best_x !== undefined ? res.best_x : res.best_tau;
      if (bestX !== undefined) {
        const bx = X(bestX);
        vctx.strokeStyle = '#10b981';
        vctx.setLineDash([4, 3]);
        vctx.beginPath(); vctx.moveTo(bx, 18); vctx.lineTo(bx, h - 26); vctx.stroke();
        vctx.setLineDash([]);
        vctx.fillStyle = '#34d399';
        vctx.font = '700 10.5px monospace';
        vctx.fillText(res.best_label || ('OPT ' + bestX), Math.min(bx + 6, w - 92), 28);
      }
      if (res.x_label) {
        vctx.fillStyle = '#64748b';
        vctx.font = '10px sans-serif';
        vctx.fillText(res.x_label, 30, h - 8);
      }
    }
  }

  function drawHistory() {
    const w = histCanvas.width, h = histCanvas.height;
    hctx.fillStyle = '#020817';
    hctx.fillRect(0, 0, w, h);
    if (runHistory.length === 0) {
      hctx.fillStyle = '#64748b';
      hctx.font = '11px monospace';
      hctx.fillText('Run Python several times to compare runs.', 22, h / 2);
      return;
    }
    const recent = runHistory.slice(-6);
    const barW = Math.min(36, (w - 44) / recent.length - 10);
    recent.forEach(function (item, i) {
      const x = 24 + i * (barW + 12);
      const bh = (Math.max(4, Math.min(100, item.score)) / 100) * (h - 50);
      hctx.fillStyle = i === recent.length - 1 ? '#06b6d4' : '#1e3a5f';
      hctx.fillRect(x, h - 26 - bh, barW, bh);
      hctx.fillStyle = '#f8fafc';
      hctx.font = '700 10px monospace';
      hctx.fillText(Math.round(item.score) + '%', x + 2, h - 31 - bh);
      hctx.fillStyle = '#94a3b8';
      hctx.fillText('#' + item.run, x + 6, h - 10);
    });
  }

  function applyResult(res, stdoutText) {
    consoleOut.textContent = stdoutText || '(Execution completed)';
    res = res || {};
    runHistory.push({ run: runHistory.length + 1, score: Number(res.score || 0) });
    document.getElementById('py-run-badge').textContent = 'Run #' + runHistory.length;
    (res.metrics || []).slice(0, 4).forEach(function (m, idx) {
      const n = idx + 1;
      document.getElementById('py-k' + n + '-l').textContent = m.l;
      const vEl = document.getElementById('py-k' + n + '-v');
      vEl.textContent = m.v;
      vEl.className = 'kpi-value ' + (m.c || 'cyan');
    });
    drawViz(res);
    drawHistory();
  }

  // ---------------- JS fast path (same math) while CPython downloads ----------------
  function num(code, name, dflt) {
    const m = code.match(new RegExp('^' + name + '\\s*=\\s*([0-9_.]+)', 'm'));
    return m ? parseFloat(m[1].replace(/_/g, '')) : dflt;
  }

  function fallbackExecute(code) {
    const tag = '[JS fast path while CPython loads] ';
    if (activePreset === 'sqlite') {
      const safe = /^USE_SAFE_MODE\s*=\s*True/m.test(code);
      return {
        stdout: tag + (safe ? '[SAFE] payload returned 0 rows; legitimate Northeast query returned 2 masked rows' : '[VULNERABLE] injection dumped 4 raw rows with SSNs'),
        result: {
          mode: 'bars', score: safe ? 100 : 0,
          metrics: [
            { l: 'Defense score', v: safe ? '100%' : '0%', c: safe ? 'emerald' : 'red' },
            { l: 'PII rows leaked', v: safe ? '0' : '4', c: safe ? 'emerald' : 'red' },
            { l: 'Query mode', v: safe ? 'MASKED' : 'RAW *', c: 'cyan' },
            { l: 'Injection', v: safe ? 'BLOCKED' : 'BYPASSED', c: safe ? 'emerald' : 'red' }
          ],
          points: [
            { label: 'Authorized', val: 2, color: '#10b981' },
            { label: 'Leaked rows', val: safe ? 0 : 4, color: '#ef4444' },
            { label: 'SSNs exposed', val: safe ? 0 : 4, color: '#f59e0b' }
          ]
        }
      };
    }
    if (activePreset === 'threshold') {
      const av = num(code, 'ASSET_VALUE', 1200000), ef = num(code, 'EXPOSURE_FACTOR', 0.15);
      const aro = num(code, 'ARO', 2.4), k = num(code, 'RISK_DECAY_SPEND', 45000);
      const sle = av * ef, before = sle * aro, cap = before / Math.E;
      const curve = [];
      let best = null;
      for (let s = 0; s <= 200000; s += 10000) {
        const after = before * Math.exp(-s / k);
        const total = after + s;
        curve.push({ x: s / 1000, y: Math.round(total) });
        if (!best || total < best[2]) best = [s, after, total];
      }
      const rosi = best[0] ? (before - best[1] - best[0]) / best[0] : 0;
      const f = function (v) { return Math.round(v).toLocaleString(); };
      return {
        stdout: tag + 'SLE $' + f(sle) + ' | ALE before $' + f(before) + '/yr | Gordon-Loeb cap $' + f(cap) +
          '\nOptimal spend $' + f(best[0]) + ' -> ALE after $' + f(best[1]) + '/yr, ROSI ' + Math.round(rosi * 100) + '%',
        result: {
          mode: 'curve', score: Math.round(1000 * (1 - best[1] / before)) / 10, points: curve,
          best_x: best[0] / 1000, best_label: 'OPT $' + Math.round(best[0] / 1000) + 'k', x_label: 'security spend ($k) vs ALE after + spend',
          metrics: [
            { l: 'ALE before', v: '$' + Math.round(before / 1000) + 'k', c: 'red' },
            { l: 'ALE after', v: '$' + Math.round(best[1] / 1000) + 'k', c: 'emerald' },
            { l: 'ROSI', v: Math.round(rosi * 100) + '%', c: 'cyan' },
            { l: 'Optimal spend', v: '$' + Math.round(best[0] / 1000) + 'k', c: 'amber' }
          ]
        }
      };
    }
    const th = num(code, 'THRESHOLD', 2.2), sc = num(code, 'SPOOF_COUNT', 4);
    const pts = [];
    let tp = 0, fp = 0;
    for (let i = 0; i < 24; i++) {
      const amp = 12 + 0.35 * i;
      const tv = 0.85 * amp - 6.0;
      const spoof = i >= 24 - sc;
      const vib = spoof ? tv - 5.2 : tv + ((i % 3) - 1) * 0.35;
      const flagged = Math.abs(tv - vib) >= th;
      if (spoof && flagged) tp++;
      if (!spoof && flagged) fp++;
      pts.push({ x: amp, y: vib, spoof: spoof, flagged: flagged });
    }
    const fn = sc - tp;
    const rec = Math.round((1000 * tp) / Math.max(1, sc)) / 10;
    return {
      stdout: tag + 'THRESHOLD=' + th + ': caught ' + tp + '/' + sc + ' spoofs, ' + fp + ' false alarms, recall ' + rec + '%',
      result: {
        mode: 'scatter', score: rec, points: pts,
        metrics: [
          { l: 'Spoofs caught', v: tp + '/' + sc, c: fn === 0 ? 'emerald' : 'amber' },
          { l: 'False alarms', v: String(fp), c: fp <= 1 ? 'emerald' : 'amber' },
          { l: 'Recall', v: rec + '%', c: 'cyan' },
          { l: 'Missed spoofs', v: String(fn), c: fn === 0 ? 'emerald' : 'red' }
        ]
      }
    };
  }

  // ---------------- Run ----------------
  async function runPython() {
    if (running) return;
    const code = editor.value;
    const B = window.StudioPyBridge;
    if (!B || B.state !== 'ready') {
      const fb = fallbackExecute(code);
      applyResult(fb.result, fb.stdout);
      return;
    }
    running = true;
    const py = B.pyodide;
    const out = [];
    py.setStdout({ batched: function (s) { out.push(s); } });
    py.setStderr({ batched: function (s) { out.push(s); } });
    const ns = py.globals.get('dict')();
    try {
      await py.runPythonAsync(code, { globals: ns });
      const r = ns.get('RESULT');
      const res = (r && typeof r.toJs === 'function') ? r.toJs({ dict_converter: Object.fromEntries }) : {};
      if (r && typeof r.destroy === 'function') r.destroy();
      applyResult(res, out.join('\n'));
    } catch (err) {
      consoleOut.textContent = (out.length ? out.join('\n') + '\n' : '') + 'Python traceback:\n' + String(err.message || err);
    } finally {
      ns.destroy();
      py.setStdout();
      py.setStderr();
      running = false;
    }
  }

  function loadPreset(key) {
    activePreset = key;
    const p = presets[key];
    document.getElementById('py-editor-title').textContent = p.title;
    editor.value = p.code;
    const twEl = document.getElementById('py-tweaks');
    twEl.innerHTML = '';
    p.tweaks.forEach(function (tw) {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'btn';
      b.textContent = tw.label;
      b.addEventListener('click', function () {
        editor.value = editor.value.indexOf(tw.patch[0]) !== -1 ? editor.value.replace(tw.patch[0], tw.patch[1]) : p.code.replace(tw.patch[0], tw.patch[1]);
        runPython();
      });
      twEl.appendChild(b);
    });
    document.querySelectorAll('#py-presets .scenario-btn').forEach(function (btn) {
      btn.classList.toggle('active', btn.getAttribute('data-preset') === key);
    });
    runPython();
  }

  document.querySelectorAll('#py-presets .scenario-btn').forEach(function (btn) {
    btn.addEventListener('click', function () { loadPreset(btn.getAttribute('data-preset')); });
  });
  document.getElementById('btn-run-py').addEventListener('click', runPython);
  document.getElementById('btn-clear-runs').addEventListener('click', function () {
    runHistory = [];
    document.getElementById('py-run-badge').textContent = 'Run #0';
    drawHistory();
  });
  editor.addEventListener('keydown', function (e) {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); runPython(); }
  });

  window.StudioPyBridge.onReady(function () {
    runtimePill.textContent = 'CPython WASM Ready';
    runtimePill.className = 'pill pill-emerald';
  });
  window.StudioPyBridge.onFail(function () {
    runtimePill.textContent = 'JS fast path (offline)';
    runtimePill.className = 'pill pill-cyan';
  });

  loadPreset('sensor');
})();
