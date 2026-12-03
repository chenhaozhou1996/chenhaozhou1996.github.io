/* Tab 4: Multi-Site Federated AI Orbit & Compact Curriculum Stack */
(function () {
  const canvas = document.getElementById('federated-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const cx = W / 2, cy = H / 2;

  const sites = [
    { name: 'Plant A · Northeast', x: 185, y: 140, angle: 0 },
    { name: 'Hospital B · Metro',  x: 755, y: 140, angle: 1.5 },
    { name: 'Plant C · Midwest',   x: 185, y: 400, angle: 3.1 },
    { name: 'Plant D · Edge Node', x: 755, y: 400, angle: 4.7 }
  ];

  let pulses = [];
  let roundNum = 1;
  let poisonedCaught = 0;
  let tick = 0;

  const syllabus = {
    '15w': [
      ['Wk 1–2', 'Enterprise AI Risk & NIST CSF 2.0'],
      ['Wk 3–5', 'SQL Access Control, RBAC & SQLi Lab'],
      ['Wk 6–8', 'OT/IT Anomaly Detection & Class Imbalance'],
      ['Wk 9–10', 'Cost-Sensitive ML Triage & SOC Capacity'],
      ['Wk 11–12', 'Federated Learning (Flower) & DP Privacy'],
      ['Wk 13–14', 'Agentic AI Guardrails & OWASP LLM Top 10'],
      ['Wk 15', 'Capstone Simulation & Executive Risk Brief']
    ],
    '8w': [
      ['Wk 1', 'NIST CSF 2.0 & AI RMF Governance Baseline'],
      ['Wk 2', 'Live SQLite RBAC, Parameterization & Fan-Out'],
      ['Wk 3', 'Smart Factory OT/IT Digital Twin Defense'],
      ['Wk 4', 'Cost-Sensitive ML Intrusion Triage'],
      ['Wk 5', 'Public Breach Cost Modeling (HHS Ledger)'],
      ['Wk 6', 'Multi-Site Federated Learning & DP Budget'],
      ['Wk 7', 'Prompt Injection & Tool-Permission Arena'],
      ['Wk 8', 'Workplace Capstone & Live Audit Defense']
    ]
  };

  function renderSyllabus(mode) {
    document.getElementById('syl-15w').classList.toggle('active', mode === '15w');
    document.getElementById('syl-8w').classList.toggle('active', mode === '8w');
    document.getElementById('syl-body').innerHTML = syllabus[mode].map(function (r) {
      return '<tr><td style="color:#67e8f9;font-family:monospace;white-space:nowrap;">' + r[0] + '</td><td>' + r[1] + '</td></tr>';
    }).join('');
  }

  function updateMetrics() {
    const eps = parseFloat(document.getElementById('fed-eps').value);
    const byzAtk = document.getElementById('fed-byz-attack').checked;
    const byzDef = document.getElementById('fed-byz-defense').checked;
    const central = document.getElementById('fed-central').checked;

    document.getElementById('fed-eps-val').textContent = eps.toFixed(1);
    let auc = 0.918 - 0.052 / Math.pow(eps, 0.7);
    if (central) auc = 0.934;
    if (byzAtk && !byzDef && !central) auc -= 0.17;

    document.getElementById('fk-auc').textContent = auc.toFixed(3);
    document.getElementById('fk-auc').className = 'kpi-value ' + (auc > 0.85 ? 'cyan' : 'red');

    const riskEl = document.getElementById('fk-risk');
    const stPill = document.getElementById('fed-status-pill');
    if (central) {
      riskEl.textContent = 'HIGH'; riskEl.className = 'kpi-value red';
      stPill.textContent = 'RAW POOLING'; stPill.className = 'pill pill-red';
    } else if (eps <= 3.0) {
      riskEl.textContent = 'LOW (DP)'; riskEl.className = 'kpi-value emerald';
      stPill.textContent = 'STRONG DP'; stPill.className = 'pill pill-emerald';
    } else {
      riskEl.textContent = 'MODERATE'; riskEl.className = 'kpi-value amber';
      stPill.textContent = 'BALANCED'; stPill.className = 'pill pill-amber';
    }

    document.getElementById('fk-rows').textContent = central ? '100,000' : '0';
    document.getElementById('fk-rows').className = 'kpi-value ' + (central ? 'red' : 'emerald');
    document.getElementById('fk-poison').textContent = String(poisonedCaught);
  }

  function stepFed(dtScale) {
    tick += dtScale;
    const byzAtk = document.getElementById('fed-byz-attack').checked;
    const byzDef = document.getElementById('fed-byz-defense').checked;
    const central = document.getElementById('fed-central').checked;

    sites.forEach(function (s) { s.angle += 0.035 * dtScale; });

    if (Math.floor(tick) % 52 === 0 && Math.random() < 0.5) {
      roundNum += 1;
      document.getElementById('fed-round-pill').textContent = 'Round #' + roundNum;
      sites.forEach(function (s, idx) {
        const poisoned = !central && byzAtk && idx === 3;
        pulses.push({
          sx: s.x, sy: s.y, tx: cx, ty: cy,
          p: 0, poisoned: poisoned,
          color: central ? '#ef4444' : poisoned ? '#ef4444' : '#06b6d4'
        });
      });
    }

    for (let i = pulses.length - 1; i >= 0; i--) {
      const pl = pulses[i];
      pl.p += 0.02 * dtScale;
      if (pl.poisoned && byzDef && pl.p >= 0.72) {
        poisonedCaught += 1;
        updateMetrics();
        pulses.splice(i, 1);
        continue;
      }
      if (pl.p >= 1) {
        pulses.splice(i, 1);
      }
    }
  }

  function renderFed() {
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#020817';
    ctx.fillRect(0, 0, W, H);

    const central = document.getElementById('fed-central').checked;
    const byzAtk = document.getElementById('fed-byz-attack').checked;
    const byzDef = document.getElementById('fed-byz-defense').checked;

    // Orbit rings
    ctx.strokeStyle = 'rgba(51, 65, 85, 0.35)';
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.arc(cx, cy, 130, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.arc(cx, cy, 240, 0, Math.PI * 2); ctx.stroke();

    // Links
    sites.forEach(function (s, idx) {
      const poisoned = !central && byzAtk && idx === 3;
      ctx.beginPath();
      ctx.moveTo(s.x, s.y);
      ctx.lineTo(cx, cy);
      ctx.strokeStyle = central ? 'rgba(239, 68, 68, 0.45)' : poisoned ? 'rgba(239, 68, 68, 0.5)' : 'rgba(6, 182, 212, 0.38)';
      ctx.lineWidth = 2;
      ctx.setLineDash(central ? [] : [6, 5]);
      ctx.stroke();
      ctx.setLineDash([]);
    });

    // Central Aggregator
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, 62, 0, Math.PI * 2);
    ctx.fillStyle = central ? 'rgba(127, 29, 29, 0.45)' : 'rgba(15, 23, 42, 0.95)';
    ctx.fill();
    ctx.strokeStyle = central ? '#ef4444' : byzDef ? '#06b6d4' : '#f59e0b';
    ctx.lineWidth = 2.8;
    ctx.shadowColor = central ? '#ef4444' : '#06b6d4';
    ctx.shadowBlur = 16;
    ctx.stroke();
    ctx.restore();

    ctx.textAlign = 'center';
    ctx.fillStyle = '#f8fafc';
    ctx.font = '700 13px -apple-system, sans-serif';
    ctx.fillText(central ? 'Central Raw Lake' : 'FedAvg Aggregator', cx, cy - 5);
    ctx.fillStyle = '#94a3b8';
    ctx.font = '10.5px monospace';
    ctx.fillText(central ? 'All PII/PHI Pooled' : (byzDef ? 'Krum Guard ON' : 'Unfiltered Avg'), cx, cy + 14);

    // Site Vaults with rotating local training rings
    sites.forEach(function (s, idx) {
      const poisoned = !central && byzAtk && idx === 3;
      ctx.save();
      ctx.translate(s.x, s.y);
      ctx.rotate(s.angle);
      ctx.beginPath();
      ctx.arc(0, 0, 48, 0, Math.PI * 1.45);
      ctx.strokeStyle = poisoned ? '#ef4444' : '#10b981';
      ctx.lineWidth = 3;
      ctx.stroke();
      ctx.restore();

      ctx.beginPath();
      ctx.arc(s.x, s.y, 38, 0, Math.PI * 2);
      ctx.fillStyle = '#0f172a';
      ctx.fill();
      ctx.strokeStyle = poisoned ? '#ef4444' : '#334155';
      ctx.lineWidth = 1.6;
      ctx.stroke();

      ctx.fillStyle = '#f8fafc';
      ctx.font = '700 11.5px -apple-system, sans-serif';
      ctx.fillText(s.name, s.x, s.y - 3);
      ctx.fillStyle = central ? '#f87171' : poisoned ? '#fca5a5' : '#34d399';
      ctx.font = '10px monospace';
      ctx.fillText(central ? 'Exporting Raw' : poisoned ? 'BYZANTINE!' : 'Local Vault', s.x, s.y + 13);
    });
    ctx.textAlign = 'left';

    // Gradient / Raw Pulses
    pulses.forEach(function (pl) {
      const px = pl.sx + (pl.tx - pl.sx) * pl.p;
      const py = pl.sy + (pl.ty - pl.sy) * pl.p;
      ctx.save();
      ctx.fillStyle = pl.color;
      ctx.shadowColor = pl.color;
      ctx.shadowBlur = 12;
      ctx.beginPath();
      ctx.arc(px, py, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    });
  }

  function loop() {
    if (window.StudioBus.running && window.StudioBus.activeTab === 'federated') {
      stepFed(window.StudioBus.speed);
    }
    if (window.StudioBus.activeTab === 'federated') {
      renderFed();
    }
    requestAnimationFrame(loop);
  }

  ['fed-eps', 'fed-byz-attack', 'fed-byz-defense', 'fed-central'].forEach(function (id) {
    document.getElementById(id).addEventListener('input', updateMetrics);
    document.getElementById(id).addEventListener('change', updateMetrics);
  });
  document.getElementById('syl-15w').addEventListener('click', function () { renderSyllabus('15w'); });
  document.getElementById('syl-8w').addEventListener('click', function () { renderSyllabus('8w'); });

  window.StudioBus.onReset(function () {
    pulses = [];
    roundNum = 1;
    poisonedCaught = 0;
    document.getElementById('fed-round-pill').textContent = 'Round #1';
    updateMetrics();
  });

  renderSyllabus('15w');
  updateMetrics();
  requestAnimationFrame(loop);
})();
