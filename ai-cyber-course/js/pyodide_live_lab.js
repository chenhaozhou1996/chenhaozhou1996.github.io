/* Tab 2: Live In-Browser CPython WebAssembly Runtime (Pyodide) + Real-Time Visual Coupling */
(function () {
  const editor = document.getElementById('py-editor');
  const consoleOut = document.getElementById('py-console');
  const vizCanvas = document.getElementById('py-viz-canvas');
  const histCanvas = document.getElementById('py-history-canvas');
  const runtimePill = document.getElementById('py-runtime-pill');
  if (!editor || !vizCanvas || !histCanvas) return;

  const vctx = vizCanvas.getContext('2d');
  const hctx = histCanvas.getContext('2d');

  let pyodide = null;
  let pyodideReady = false;
  let activePreset = 'sensor';
  let runHistory = [];

  const presets = {
    sensor: {
      title: 'CPython Editor — Sensor Spoofing & Anomaly Detector',
      tweaks: [
        { label: 'Tighten Z-Threshold (2.2 -> 1.6)', patch: ['THRESHOLD = 2.2', 'THRESHOLD = 1.6'] },
        { label: 'Loosen Z-Threshold (2.2 -> 3.4)', patch: ['THRESHOLD = 2.2', 'THRESHOLD = 3.4'] },
        { label: 'Boost Spoof Intensity (4 -> 8)', patch: ['SPOOF_COUNT = 4', 'SPOOF_COUNT = 8'] }
      ],
      code: `import math, statistics, random, json

# Tweak parameters and press Ctrl+Enter to watch live visualizers update!
THRESHOLD = 2.2
SPOOF_COUNT = 4
random.seed(42)

# Generate 24 CNC bearing telemetry points (motor current vs reported vibration)
points = []
for i in range(24):
    current_amp = round(12.0 + 0.35 * i + random.uniform(-0.5, 0.5), 2)
    true_vib = 0.85 * current_amp - 6.0 + random.uniform(-0.4, 0.4)
    is_spoof = i >= (24 - SPOOF_COUNT)
    # Attacker spoofs vibration artificially low while motor current spikes!
    reported_vib = round(true_vib - 5.2 if is_spoof else true_vib, 2)
    residual = round(abs((0.85 * current_amp - 6.0) - reported_vib), 2)
    flagged = residual >= THRESHOLD
    points.append({"x": current_amp, "y": reported_vib, "spoof": is_spoof, "flagged": flagged, "res": residual})

tp = sum(1 for p in points if p["spoof"] and p["flagged"])
fp = sum(1 for p in points if (not p["spoof"]) and p["flagged"])
fn = sum(1 for p in points if p["spoof"] and (not p["flagged"]))
recall = round(100.0 * tp / max(1, tp + fn), 1)
print(f"Physics residual check @ THRESHOLD={THRESHOLD}: Caught {tp}/{SPOOF_COUNT} spoofs | FP={fp} | Recall={recall}%")

RESULT = {
    "mode": "scatter",
    "score": recall,
    "score_label": "Recall %",
    "metrics": [
        {"l": "Spoofs Caught", "v": f"{tp}/{SPOOF_COUNT}", "c": "emerald" if fn == 0 else "amber"},
        {"l": "False Alarms", "v": str(fp), "c": "emerald" if fp <= 1 else "amber"},
        {"l": "Detection Recall", "v": f"{recall}%", "c": "cyan"},
        {"l": "Missed Breaches", "v": str(fn), "c": "emerald" if fn == 0 else "red"}
    ],
    "points": points
}`
    },
    sqlite: {
      title: 'CPython Editor — Live SQLite RBAC & Parameterized SQL Defense',
      tweaks: [
        { label: 'Enable Parameterized + Masked View', patch: ['USE_SAFE_MODE = False', 'USE_SAFE_MODE = True'] },
        { label: 'Switch to Vulnerable AI Draft', patch: ['USE_SAFE_MODE = True', 'USE_SAFE_MODE = False'] }
      ],
      code: `import sqlite3, json

# Toggle USE_SAFE_MODE between False (vulnerable) and True (defended) and re-run!
USE_SAFE_MODE = False
PAYLOAD = "Northeast' OR '1'='1"

conn = sqlite3.connect(":memory:")
cur = conn.cursor()
cur.executescript("""
CREATE TABLE patients(id INT, name TEXT, ssn TEXT, region TEXT, billed REAL);
INSERT INTO patients VALUES
 (101,'E. Alvarez','000-11-2841','Northeast',1200),
 (102,'M. Reed','000-44-9032','Northeast',2450),
 (103,'P. Nair','000-78-5190','Midwest',980),
 (104,'D. Okafor','000-92-1147','West',4100);
CREATE VIEW analyst_masked_view AS
 SELECT id, 'REDACTED' AS name, 'XXX-XX-'||substr(ssn,-4) AS ssn_mask, region, billed FROM patients;
""")

if USE_SAFE_MODE:
    rows = cur.execute("SELECT * FROM analyst_masked_view WHERE region = ?", (PAYLOAD,)).fetchall()
    legit = cur.execute("SELECT * FROM analyst_masked_view WHERE region = ?", ("Northeast",)).fetchall()
    pii_leaked = 0
    blocked_pct = 100.0
    print(f"[SAFE] Malicious payload returned {len(rows)} rows (BLOCKED). Legit Northeast rows: {len(legit)}")
else:
    q = f"SELECT * FROM patients WHERE region = '{PAYLOAD}'"
    rows = cur.execute(q).fetchall()
    pii_leaked = len(rows)
    blocked_pct = 0.0
    print(f"[VULNERABLE] SQLi dumped {len(rows)} raw patient rows including SSNs!")
    for r in rows:
        print("  LEAKED:", r)

RESULT = {
    "mode": "bars",
    "score": blocked_pct,
    "score_label": "Defense %",
    "metrics": [
        {"l": "Defense Score", "v": f"{int(blocked_pct)}%", "c": "emerald" if USE_SAFE_MODE else "red"},
        {"l": "PII Rows Leaked", "v": str(pii_leaked), "c": "emerald" if pii_leaked == 0 else "red"},
        {"l": "Query Mode", "v": "MASKED" if USE_SAFE_MODE else "RAW *", "c": "cyan"},
        {"l": "SQLi Payload", "v": "BLOCKED" if USE_SAFE_MODE else "BYPASSED", "c": "emerald" if USE_SAFE_MODE else "red"}
    ],
    "points": [
        {"label": "Authorized", "val": 2, "color": "#10b981"},
        {"label": "Leaked Rows", "val": pii_leaked, "color": "#ef4444"},
        {"label": "SSN Exposed", "val": pii_leaked, "color": "#f59e0b"}
    ]
}`
    },
    threshold: {
      title: 'CPython Editor — Cost-Sensitive Intrusion Threshold Optimizer',
      tweaks: [
        { label: 'Raise Breach Cost ($85k -> $180k)', patch: ['BREACH_COST = 85000', 'BREACH_COST = 180000'] },
        { label: 'Tighten SOC Capacity (180 -> 90)', patch: ['SOC_CAPACITY = 180', 'SOC_CAPACITY = 90'] }
      ],
      code: `import math, json

# Calibrate alert threshold against asymmetric breach & false-alarm costs
BREACH_COST = 85000
FP_COST = 250
SOC_CAPACITY = 180

curve = []
best_tau, best_cost = 0.50, 1e12
for step in range(10, 96, 5):
    tau = step / 100.0
    tpr = 1.0 / (1.0 + math.exp(6.8 * (tau - 0.56)))
    fpr = 0.24 * math.exp(-5.4 * tau)
    raw_tp, raw_fp = 60.0 * tpr, 9940.0 * fpr
    alerts = raw_tp + raw_fp
    frac = min(1.0, SOC_CAPACITY / max(1.0, alerts))
    missed = 60.0 - raw_tp * frac
    cost = round(missed * BREACH_COST + (raw_fp * frac) * FP_COST)
    curve.append({"x": tau, "y": cost})
    if cost < best_cost:
        best_cost, best_tau = cost, tau

print(f"Optimal Threshold tau={best_tau:.2f} | Min Daily Expected Cost=${best_cost:,} | Cap={SOC_CAPACITY}/day")
RESULT = {
    "mode": "curve",
    "score": round(max(0, 100 - best_cost / 40000), 1),
    "score_label": "Cost Efficiency",
    "metrics": [
        {"l": "Optimal Tau", "v": f"{best_tau:.2f}", "c": "cyan"},
        {"l": "Min Daily Cost", "v": f"${best_cost/1000:.0f}k", "c": "emerald"},
        {"l": "Breach Cost", "v": f"${BREACH_COST/1000:.0f}k", "c": "amber"},
        {"l": "SOC Capacity", "v": str(SOC_CAPACITY), "c": "cyan"}
    ],
    "points": curve,
    "best_tau": best_tau
}`
    }
  };

  function drawViz(res) {
    const w = vizCanvas.width, h = vizCanvas.height;
    vctx.fillStyle = '#020817';
    vctx.fillRect(0, 0, w, h);

    vctx.strokeStyle = 'rgba(51, 65, 85, 0.35)';
    for (let y = 30; y < h - 20; y += 35) {
      vctx.beginPath(); vctx.moveTo(28, y); vctx.lineTo(w - 14, y); vctx.stroke();
    }

    if (res.mode === 'scatter') {
      res.points.forEach(function (p) {
        const px = 34 + ((p.x - 11) / 11) * (w - 52);
        const py = h - 26 - ((p.y + 1) / 15) * (h - 46);
        vctx.fillStyle = p.spoof ? (p.flagged ? '#f59e0b' : '#ef4444') : (p.flagged ? '#a855f7' : '#06b6d4');
        vctx.beginPath();
        vctx.arc(px, Math.max(18, Math.min(h - 18, py)), p.spoof ? 5.2 : 3.8, 0, Math.PI * 2);
        vctx.fill();
      });
      vctx.font = '600 10px monospace';
      vctx.fillStyle = '#67e8f9'; vctx.fillText('NORMAL', 12, 14);
      vctx.fillStyle = '#fbbf24'; vctx.fillText('CAUGHT SPOOF', 82, 14);
      vctx.fillStyle = '#f87171'; vctx.fillText('MISSED', 190, 14);
    } else if (res.mode === 'bars') {
      const maxV = Math.max(4, ...res.points.map(function (p) { return p.val; }));
      res.points.forEach(function (p, i) {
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
      const maxY = Math.max(...res.points.map(function (p) { return p.y; })) * 1.08;
      vctx.beginPath();
      res.points.forEach(function (p, i) {
        const px = 30 + ((p.x - 0.1) / 0.85) * (w - 48);
        const py = h - 24 - (p.y / maxY) * (h - 46);
        if (i === 0) vctx.moveTo(px, py); else vctx.lineTo(px, py);
      });
      vctx.strokeStyle = '#06b6d4';
      vctx.lineWidth = 2.4;
      vctx.stroke();
      const bx = 30 + ((res.best_tau - 0.1) / 0.85) * (w - 48);
      vctx.strokeStyle = '#10b981';
      vctx.setLineDash([4, 3]);
      vctx.beginPath(); vctx.moveTo(bx, 18); vctx.lineTo(bx, h - 24); vctx.stroke();
      vctx.setLineDash([]);
      vctx.fillStyle = '#34d399';
      vctx.font = '700 10.5px monospace';
      vctx.fillText('OPT tau=' + res.best_tau.toFixed(2), Math.min(bx + 6, w - 95), 28);
    }
  }

  function drawHistory() {
    const w = histCanvas.width, h = histCanvas.height;
    hctx.fillStyle = '#020817';
    hctx.fillRect(0, 0, w, h);

    if (runHistory.length === 0) {
      hctx.fillStyle = '#64748b';
      hctx.font = '11px monospace';
      hctx.fillText('Run Python multiple times to compare runs.', 22, h / 2);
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

  // Instant JS fallback if user runs before Pyodide finishes downloading
  function fallbackExecute(code) {
    if (activePreset === 'sqlite') {
      const safe = /USE_SAFE_MODE\s*=\s*True/.test(code);
      return {
        stdout: safe
          ? '[JS Fast-Fallback -> CPython WASM loading] [SAFE] Malicious payload returned 0 rows (BLOCKED). Legit Northeast rows: 2'
          : '[JS Fast-Fallback -> CPython WASM loading] [VULNERABLE] SQLi dumped 4 raw patient rows including SSNs!',
        result: {
          mode: 'bars',
          score: safe ? 100 : 0,
          metrics: [
            { l: 'Defense Score', v: safe ? '100%' : '0%', c: safe ? 'emerald' : 'red' },
            { l: 'PII Rows Leaked', v: safe ? '0' : '4', c: safe ? 'emerald' : 'red' },
            { l: 'Query Mode', v: safe ? 'MASKED' : 'RAW *', c: 'cyan' },
            { l: 'SQLi Payload', v: safe ? 'BLOCKED' : 'BYPASSED', c: safe ? 'emerald' : 'red' }
          ],
          points: [
            { label: 'Authorized', val: 2, color: '#10b981' },
            { label: 'Leaked Rows', val: safe ? 0 : 4, color: '#ef4444' },
            { label: 'SSN Exposed', val: safe ? 0 : 4, color: '#f59e0b' }
          ]
        }
      };
    }
    if (activePreset === 'threshold') {
      const bm = code.match(/BREACH_COST\s*=\s*(\d+)/);
      const cm = code.match(/SOC_CAPACITY\s*=\s*(\d+)/);
      const bc = bm ? parseInt(bm[1], 10) : 85000;
      const cap = cm ? parseInt(cm[1], 10) : 180;
      const pts = [];
      let bestT = 0.5, bestC = 1e12;
      for (let s = 10; s <= 95; s += 5) {
        const tau = s / 100;
        const tpr = 1 / (1 + Math.exp(6.8 * (tau - 0.56)));
        const fpr = 0.24 * Math.exp(-5.4 * tau);
        const rtp = 60 * tpr, rfp = 9940 * fpr;
        const frac = Math.min(1, cap / Math.max(1, rtp + rfp));
        const cost = Math.round((60 - rtp * frac) * bc + rfp * frac * 250);
        pts.push({ x: tau, y: cost });
        if (cost < bestC) { bestC = cost; bestT = tau; }
      }
      return {
        stdout: 'Optimal Threshold tau=' + bestT.toFixed(2) + ' | Min Daily Expected Cost=$' + bestC.toLocaleString() + ' | Cap=' + cap + '/day',
        result: {
          mode: 'curve', score: Math.max(10, Math.round(100 - bestC / 40000)), best_tau: bestT, points: pts,
          metrics: [
            { l: 'Optimal Tau', v: bestT.toFixed(2), c: 'cyan' },
            { l: 'Min Daily Cost', v: '$' + Math.round(bestC / 1000) + 'k', c: 'emerald' },
            { l: 'Breach Cost', v: '$' + Math.round(bc / 1000) + 'k', c: 'amber' },
            { l: 'SOC Capacity', v: String(cap), c: 'cyan' }
          ]
        }
      };
    }
    const tm = code.match(/THRESHOLD\s*=\s*([0-9.]+)/);
    const sm = code.match(/SPOOF_COUNT\s*=\s*(\d+)/);
    const th = tm ? parseFloat(tm[1]) : 2.2;
    const sc = sm ? parseInt(sm[1], 10) : 4;
    const pts = [];
    let tp = 0, fp = 0, fn = 0;
    for (let i = 0; i < 24; i++) {
      const amp = 12 + 0.35 * i;
      const tv = 0.85 * amp - 6.0;
      const isSp = i >= 24 - sc;
      const rv = isSp ? tv - 5.2 : tv + ((i % 3) - 1) * 0.35;
      const flagged = Math.abs(tv - rv) >= th;
      if (isSp && flagged) tp++;
      if (!isSp && flagged) fp++;
      if (isSp && !flagged) fn++;
      pts.push({ x: amp, y: rv, spoof: isSp, flagged: flagged });
    }
    const rec = Math.round((100 * tp) / Math.max(1, tp + fn));
    return {
      stdout: 'Physics residual check @ THRESHOLD=' + th + ': Caught ' + tp + '/' + sc + ' spoofs | FP=' + fp + ' | Recall=' + rec + '%',
      result: {
        mode: 'scatter', score: rec, points: pts,
        metrics: [
          { l: 'Spoofs Caught', v: tp + '/' + sc, c: fn === 0 ? 'emerald' : 'amber' },
          { l: 'False Alarms', v: String(fp), c: fp <= 1 ? 'emerald' : 'amber' },
          { l: 'Detection Recall', v: rec + '%', c: 'cyan' },
          { l: 'Missed Breaches', v: String(fn), c: fn === 0 ? 'emerald' : 'red' }
        ]
      }
    };
  }

  async function runPython() {
    const code = editor.value;
    if (!pyodideReady || !pyodide) {
      const fb = fallbackExecute(code);
      applyResult(fb.result, fb.stdout);
      return;
    }
    try {
      const wrapped = `
import io, sys, json
_buf = io.StringIO()
_old = sys.stdout
sys.stdout = _buf
RESULT = {}
try:
${code.split('\n').map(function (l) { return '    ' + l; }).join('\n')}
finally:
    sys.stdout = _old
json.dumps({"stdout": _buf.getvalue(), "result": RESULT})
`;
      const raw = await pyodide.runPythonAsync(wrapped);
      const parsed = JSON.parse(raw);
      applyResult(parsed.result, parsed.stdout);
    } catch (err) {
      consoleOut.textContent = 'Python Traceback:\n' + String(err);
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
        if (editor.value.includes(tw.patch[0])) {
          editor.value = editor.value.replace(tw.patch[0], tw.patch[1]);
        } else {
          editor.value = p.code.replace(tw.patch[0], tw.patch[1]);
        }
        runPython();
      });
      twEl.appendChild(b);
    });

    document.querySelectorAll('#py-presets .scenario-btn').forEach(function (btn) {
      btn.classList.toggle('active', btn.getAttribute('data-preset') === key);
    });
    runPython();
  }

  // Load Pyodide lazily from jsDelivr CDN
  function bootPyodide() {
    const sc = document.createElement('script');
    sc.src = 'https://cdn.jsdelivr.net/pyodide/v0.26.4/full/pyodide.js';
    sc.onload = async function () {
      try {
        pyodide = await window.loadPyodide();
        await pyodide.loadPackage(['sqlite3']);
        pyodideReady = true;
        runtimePill.textContent = 'CPython WASM Ready';
        runtimePill.className = 'pill pill-emerald';
      } catch (e) {
        runtimePill.textContent = 'Fast JS Engine';
        runtimePill.className = 'pill pill-cyan';
      }
    };
    sc.onerror = function () {
      runtimePill.textContent = 'Offline Fast Engine';
      runtimePill.className = 'pill pill-cyan';
    };
    document.head.appendChild(sc);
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
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      runPython();
    }
  });

  loadPreset('sensor');
  bootPyodide();
})();
