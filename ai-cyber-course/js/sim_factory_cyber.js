/* Tab 1: 60fps Smart Manufacturing OT/IT Cyber-Physical Digital Twin */
(function () {
  const canvas = document.getElementById('factory-canvas');
  const scopeCanvas = document.getElementById('factory-scope');
  if (!canvas || !scopeCanvas) return;
  const ctx = canvas.getContext('2d');
  const sctx = scopeCanvas.getContext('2d');

  const W = canvas.width;
  const H = canvas.height;

  const nodes = {
    supplier: { x: 86, y: 115, w: 132, h: 56, label: 'Supplier Cloud API', sub: 'REST / EDI Orders' },
    gateway:  { x: 280, y: 115, w: 132, h: 56, label: 'API Gateway', sub: 'WAF + Param Guard' },
    erp:      { x: 486, y: 115, w: 148, h: 56, label: 'Enterprise ERP / SQL', sub: 'RBAC Masked Views' },
    ai:       { x: 735, y: 115, w: 162, h: 56, label: 'AI Predictive Maint.', sub: 'Physics-Verified ML' }
  };

  const lines = [
    { id: 1, name: 'Line 1 · CNC Precision', y: 265, health: 98, wear: 18, halted: false, flash: 0, phase: 0, parts: [0.1, 0.42, 0.76] },
    { id: 2, name: 'Line 2 · Robotic Assembly', y: 375, health: 95, wear: 32, halted: false, flash: 0, phase: 1.4, parts: [0.22, 0.58, 0.88] },
    { id: 3, name: 'Line 3 · QA & Packaging', y: 485, health: 97, wear: 24, halted: false, flash: 0, phase: 2.7, parts: [0.15, 0.5, 0.82] }
  ];

  const agvs = [
    { x: 760, y: 265, line: 0, dir: 1, speed: 1.15, queued: false },
    { x: 805, y: 375, line: 1, dir: -1, speed: 1.05, queued: false },
    { x: 780, y: 485, line: 2, dir: 1, speed: 1.1, queued: false }
  ];

  let state = {
    scenario: 'normal',
    defSqli: true,
    defDmz: true,
    defPhysics: true,
    defPdm: true,
    packets: [],
    bursts: [],
    drones: [],
    scopeThroughput: new Array(70).fill(140),
    scopeOee: new Array(70).fill(96),
    throughput: 142,
    blocked: 0,
    downtime: 0,
    oee: 96.4,
    tick: 0
  };

  const logEl = document.getElementById('factory-log');
  function pushLog(msg, level) {
    const ts = document.getElementById('sim-clock').textContent || '00:00:00';
    const div = document.createElement('div');
    div.className = 'log-line';
    div.innerHTML = '<span class="log-ts">[' + ts + ']</span><span class="log-' + level + '">' + msg + '</span>';
    logEl.prepend(div);
    while (logEl.children.length > 26) logEl.removeChild(logEl.lastChild);
  }

  function updateDefPill() {
    const n = [state.defSqli, state.defDmz, state.defPhysics, state.defPdm].filter(Boolean).length;
    const pill = document.getElementById('factory-def-count');
    pill.textContent = n + '/4 ON';
    pill.className = 'pill ' + (n === 4 ? 'pill-emerald' : n >= 2 ? 'pill-amber' : 'pill-red');
  }

  function spawnBurst(x, y, color) {
    for (let i = 0; i < 12; i++) {
      const ang = (Math.PI * 2 * i) / 12 + Math.random() * 0.3;
      state.bursts.push({
        x: x, y: y,
        vx: Math.cos(ang) * (1.4 + Math.random() * 2.2),
        vy: Math.sin(ang) * (1.4 + Math.random() * 2.2),
        life: 1.0,
        color: color
      });
    }
  }

  function dispatchDrone(lineIdx) {
    if (state.drones.some(function (d) { return d.lineIdx === lineIdx; })) return;
    state.drones.push({
      x: nodes.ai.x, y: nodes.ai.y + 30,
      tx: 380, ty: lines[lineIdx].y - 16,
      lineIdx: lineIdx,
      mode: 'toLine',
      timer: 0
    });
    pushLog('PdM repair drone dispatched to ' + lines[lineIdx].name + ' (bearing wear preempted).', 'info');
  }

  function spawnPacket() {
    // Routine telemetry & verified orders
    if (Math.random() < 0.55) {
      state.packets.push({
        x: nodes.supplier.x + 66, y: nodes.supplier.y,
        tx: nodes.erp.x - 74, ty: nodes.erp.y,
        color: '#10b981', kind: 'order', progress: 0, speed: 0.015
      });
    }
    if (Math.random() < 0.65) {
      const li = Math.floor(Math.random() * 3);
      state.packets.push({
        x: 420, y: lines[li].y,
        tx: nodes.ai.x, ty: nodes.ai.y + 28,
        color: '#06b6d4', kind: 'telemetry', lineIdx: li, progress: 0, speed: 0.016
      });
    }

    // Scenario-specific threats or wear alerts
    if (state.scenario === 'normal' && Math.random() < 0.12) {
      const li = Math.floor(Math.random() * 3);
      lines[li].wear = Math.min(95, lines[li].wear + 14);
      state.packets.push({
        x: 340, y: lines[li].y,
        tx: nodes.ai.x, ty: nodes.ai.y + 28,
        color: '#f59e0b', kind: 'wear', lineIdx: li, progress: 0, speed: 0.014
      });
    } else if (state.scenario === 'sqli' && Math.random() < 0.42) {
      state.packets.push({
        x: nodes.supplier.x + 66, y: nodes.supplier.y + 8,
        tx: nodes.erp.x - 74, ty: nodes.erp.y + 8,
        color: '#ef4444', kind: 'sqli', progress: 0, speed: 0.017
      });
    } else if (state.scenario === 'ransomware' && Math.random() < 0.42) {
      const li = Math.floor(Math.random() * 3);
      state.packets.push({
        x: nodes.erp.x, y: nodes.erp.y + 28,
        tx: 250, ty: lines[li].y,
        color: '#ef4444', kind: 'ransomware', lineIdx: li, progress: 0, speed: 0.016
      });
    } else if (state.scenario === 'spoof' && Math.random() < 0.4) {
      const li = Math.floor(Math.random() * 3);
      lines[li].wear = Math.min(100, lines[li].wear + 12);
      state.packets.push({
        x: 310, y: lines[li].y,
        tx: nodes.ai.x, ty: nodes.ai.y + 28,
        color: '#ef4444', kind: 'spoof', lineIdx: li, progress: 0, speed: 0.016
      });
    }
  }

  function stepSimulation(dtScale) {
    state.tick += dtScale;
    if (Math.floor(state.tick) % 14 === 0 && Math.random() < 0.55) {
      spawnPacket();
    }

    // Update packets
    for (let i = state.packets.length - 1; i >= 0; i--) {
      const p = state.packets[i];
      p.progress += p.speed * dtScale;
      const cx = p.x + (p.tx - p.x) * p.progress;
      const cy = p.y + (p.ty - p.y) * p.progress;
      p.cx = cx; p.cy = cy;

      // Midpoint interceptions
      if (p.kind === 'sqli' && state.defSqli && p.progress >= 0.48) {
        spawnBurst(nodes.gateway.x, nodes.gateway.y, '#06b6d4');
        state.blocked += 1;
        pushLog('API Gateway blocked SQLi payload (`OR 1=1`) via parameterized query.', 'ok');
        state.packets.splice(i, 1);
        continue;
      }
      if (p.kind === 'ransomware' && state.defDmz && p.progress >= 0.44) {
        spawnBurst(cx, 206, '#06b6d4');
        state.blocked += 1;
        pushLog('IT/OT DMZ Shield dropped lateral ransomware packet targeting Line ' + (p.lineIdx + 1) + '.', 'ok');
        state.packets.splice(i, 1);
        continue;
      }
      if (p.kind === 'spoof' && state.defPhysics && p.progress >= 0.78) {
        spawnBurst(nodes.ai.x - 40, nodes.ai.y + 28, '#06b6d4');
        state.blocked += 1;
        pushLog('Physics-informed AI caught spoofed vibration packet on Line ' + (p.lineIdx + 1) + '.', 'ok');
        if (state.defPdm) dispatchDrone(p.lineIdx);
        state.packets.splice(i, 1);
        continue;
      }

      if (p.progress >= 1) {
        if (p.kind === 'sqli' && !state.defSqli) {
          state.downtime += 4200;
          pushLog('CRITICAL: Unparameterized SQLi exfiltrated ERP records & stalled order queue!', 'crit');
        } else if (p.kind === 'ransomware' && !state.defDmz) {
          const ln = lines[p.lineIdx];
          ln.halted = true;
          ln.flash = 1.0;
          ln.health = Math.max(25, ln.health - 28);
          state.downtime += 6800;
          pushLog('CRITICAL: Ransomware locked PLC on ' + ln.name + ' — conveyor halted!', 'crit');
        } else if (p.kind === 'spoof' && !state.defPhysics) {
          const ln = lines[p.lineIdx];
          ln.health = Math.max(30, ln.health - 18);
          if (ln.health < 55) {
            ln.halted = true;
            ln.flash = 1.0;
            state.downtime += 5400;
            pushLog('CRITICAL: Spoofed sensor blinded AI PdM — bearing seizure on ' + ln.name + '!', 'crit');
          }
        } else if (p.kind === 'wear' && state.defPdm) {
          dispatchDrone(p.lineIdx);
        }
        state.packets.splice(i, 1);
      }
    }

    // Update repair drones
    for (let i = state.drones.length - 1; i >= 0; i--) {
      const d = state.drones[i];
      if (d.mode === 'toLine') {
        d.x += (d.tx - d.x) * 0.08 * dtScale;
        d.y += (d.ty - d.y) * 0.08 * dtScale;
        if (Math.hypot(d.tx - d.x, d.ty - d.y) < 8) {
          d.mode = 'repair';
          d.timer = 35;
        }
      } else if (d.mode === 'repair') {
        d.timer -= dtScale;
        const ln = lines[d.lineIdx];
        ln.health = Math.min(99, ln.health + 1.5 * dtScale);
        ln.wear = Math.max(10, ln.wear - 2.2 * dtScale);
        ln.halted = false;
        if (d.timer <= 0) {
          spawnBurst(d.x, d.y, '#10b981');
          pushLog('Maintenance drone restored ' + ln.name + ' to 99% OEE health.', 'ok');
          d.mode = 'return';
        }
      } else {
        d.x += (nodes.ai.x - d.x) * 0.09 * dtScale;
        d.y += (nodes.ai.y + 30 - d.y) * 0.09 * dtScale;
        if (Math.hypot(nodes.ai.x - d.x, nodes.ai.y + 30 - d.y) < 12) {
          state.drones.splice(i, 1);
        }
      }
    }

    // Update factory lines & AGVs
    let activeLines = 0;
    let avgHealth = 0;
    lines.forEach(function (ln, idx) {
      if (ln.flash > 0) ln.flash = Math.max(0, ln.flash - 0.02 * dtScale);
      // Auto-recover if DMZ/PdM restored
      if (ln.halted && state.defPdm && state.defDmz && Math.random() < 0.015 * dtScale) {
        dispatchDrone(idx);
      }
      if (!ln.halted) {
        activeLines += 1;
        ln.phase += 0.09 * dtScale;
        for (let k = 0; k < ln.parts.length; k++) {
          ln.parts[k] += 0.0045 * dtScale;
          if (ln.parts[k] > 1) ln.parts[k] = 0;
        }
        ln.health = Math.min(99, ln.health + 0.02 * dtScale);
      }
      avgHealth += ln.health;
    });

    agvs.forEach(function (a) {
      const ln = lines[a.line];
      a.queued = ln.halted;
      if (!a.queued) {
        a.x += a.dir * a.speed * dtScale;
        if (a.x > 875) a.dir = -1;
        if (a.x < 715) a.dir = 1;
      }
    });

    // Bursts
    for (let i = state.bursts.length - 1; i >= 0; i--) {
      const b = state.bursts[i];
      b.x += b.vx * dtScale;
      b.y += b.vy * dtScale;
      b.life -= 0.04 * dtScale;
      if (b.life <= 0) state.bursts.splice(i, 1);
    }

    // KPIs
    const targetTp = activeLines * 47 + (state.scenario === 'sqli' && !state.defSqli ? -28 : 0);
    state.throughput += (Math.max(0, targetTp) - state.throughput) * 0.06;
    state.oee = avgHealth / 3;

    if (Math.floor(state.tick) % 10 === 0) {
      state.scopeThroughput.push(state.throughput);
      if (state.scopeThroughput.length > 70) state.scopeThroughput.shift();
      state.scopeOee.push(state.oee);
      if (state.scopeOee.length > 70) state.scopeOee.shift();
      updateKPIs();
    }
  }

  function updateKPIs() {
    document.getElementById('kpi-throughput').textContent = Math.round(state.throughput);
    document.getElementById('kpi-blocked').textContent = state.blocked;
    const oeeEl = document.getElementById('kpi-oee');
    oeeEl.textContent = state.oee.toFixed(1) + '%';
    oeeEl.className = 'kpi-value ' + (state.oee > 85 ? 'emerald' : state.oee > 65 ? 'amber' : 'red');

    const dtEl = document.getElementById('kpi-downtime');
    dtEl.textContent = '$' + state.downtime.toLocaleString();
    dtEl.className = 'kpi-value ' + (state.downtime === 0 ? 'emerald' : state.downtime < 15000 ? 'amber' : 'red');

    const posture = document.getElementById('factory-posture');
    const anyHalted = lines.some(function (l) { return l.halted; });
    if (anyHalted) {
      posture.textContent = 'OT BREACH';
      posture.className = 'pill pill-red';
    } else if (state.scenario !== 'normal' && state.blocked > 0) {
      posture.textContent = 'DEFENDED';
      posture.className = 'pill pill-cyan';
    } else {
      posture.textContent = 'NOMINAL';
      posture.className = 'pill pill-emerald';
    }
  }

  function drawRoundedBox(c, x, y, w, h, r, fill, stroke) {
    c.beginPath();
    c.roundRect(x, y, w, h, r);
    c.fillStyle = fill;
    c.fill();
    c.strokeStyle = stroke;
    c.lineWidth = 1.5;
    c.stroke();
  }

  function renderFactory() {
    ctx.clearRect(0, 0, W, H);
    // Subtle dark tactical grid
    ctx.strokeStyle = 'rgba(30, 41, 59, 0.55)';
    ctx.lineWidth = 1;
    for (let gx = 0; gx < W; gx += 40) {
      ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, H); ctx.stroke();
    }
    for (let gy = 0; gy < H; gy += 40) {
      ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke();
    }

    // Zone Headers
    ctx.font = '600 11px -apple-system, sans-serif';
    ctx.fillStyle = '#64748b';
    ctx.fillText('ENTERPRISE IT & CLOUD LAYER', 24, 34);
    ctx.fillText('OT MANUFACTURING FLOOR (3 AUTOMATED PRODUCTION LINES)', 24, 224);
    ctx.fillText('AGV DISPATCH DOCK', 765, 224);

    // IT/OT DMZ Shield Line
    const dmzY = 204;
    ctx.save();
    ctx.beginPath();
    ctx.setLineDash([8, 6]);
    ctx.moveTo(20, dmzY);
    ctx.lineTo(W - 20, dmzY);
    ctx.strokeStyle = state.defDmz ? '#06b6d4' : 'rgba(239, 68, 68, 0.5)';
    ctx.lineWidth = state.defDmz ? 2.5 : 1.5;
    if (state.defDmz) {
      ctx.shadowColor = '#06b6d4';
      ctx.shadowBlur = 12;
    }
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = state.defDmz ? '#22d3ee' : '#f87171';
    ctx.font = '700 10.5px monospace';
    ctx.fillText(state.defDmz ? 'IT/OT MICRO-SEGMENTATION DMZ SHIELD: ACTIVE' : 'IT/OT DMZ FIREWALL: DISABLED (EXPOSED)', 310, dmzY - 6);

    // Network Links
    ctx.strokeStyle = 'rgba(100, 116, 139, 0.45)';
    ctx.lineWidth = 2;
    function link(a, b) {
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    }
    link({ x: nodes.supplier.x + 66, y: nodes.supplier.y }, { x: nodes.gateway.x - 66, y: nodes.gateway.y });
    link({ x: nodes.gateway.x + 66, y: nodes.gateway.y }, { x: nodes.erp.x - 74, y: nodes.erp.y });
    link({ x: nodes.erp.x + 74, y: nodes.erp.y }, { x: nodes.ai.x - 81, y: nodes.ai.y });

    // Links from ERP & AI to Production Lines
    lines.forEach(function (ln) {
      ctx.beginPath();
      ctx.moveTo(nodes.erp.x, nodes.erp.y + 28);
      ctx.lineTo(250, ln.y);
      ctx.strokeStyle = 'rgba(71, 85, 105, 0.35)';
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(420, ln.y);
      ctx.lineTo(nodes.ai.x, nodes.ai.y + 28);
      ctx.strokeStyle = 'rgba(6, 182, 212, 0.25)';
      ctx.stroke();
    });

    // Draw IT Nodes
    Object.keys(nodes).forEach(function (k) {
      const n = nodes[k];
      const highlight = (k === 'gateway' && state.defSqli) || (k === 'ai' && state.defPhysics);
      drawRoundedBox(ctx, n.x - n.w / 2, n.y - n.h / 2, n.w, n.h, 9, '#0f172a', highlight ? '#06b6d4' : '#334155');
      ctx.fillStyle = '#f8fafc';
      ctx.font = '700 12px -apple-system, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(n.label, n.x, n.y - 4);
      ctx.fillStyle = '#94a3b8';
      ctx.font = '10.5px monospace';
      ctx.fillText(n.sub, n.x, n.y + 14);
    });
    ctx.textAlign = 'left';

    // Draw Outbound Dispatch Dock
    drawRoundedBox(ctx, 882, 240, 62, 275, 8, 'rgba(15, 23, 42, 0.85)', '#1e3a5f');
    ctx.save();
    ctx.translate(913, 380);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = '#67e8f9';
    ctx.font = '700 11px monospace';
    ctx.textAlign = 'center';
    ctx.fillText('OUTBOUND DISPATCH DOCK', 0, 4);
    ctx.restore();

    // Draw 3 Animated Production Lines
    lines.forEach(function (ln) {
      const borderCol = ln.halted ? '#ef4444' : ln.wear > 65 ? '#f59e0b' : '#1e3a5f';
      const fillCol = ln.halted ? 'rgba(127, 29, 29, 0.34)' : 'rgba(15, 23, 42, 0.82)';
      drawRoundedBox(ctx, 24, ln.y - 42, 660, 84, 9, fillCol, borderCol);

      // Line Label & Health Bar
      ctx.fillStyle = ln.halted ? '#fca5a5' : '#f1f5f9';
      ctx.font = '700 12px -apple-system, sans-serif';
      ctx.fillText(ln.name + (ln.halted ? ' [HALTED]' : ''), 38, ln.y - 22);

      // Health bar
      ctx.fillStyle = '#1e293b';
      ctx.fillRect(540, ln.y - 31, 126, 8);
      ctx.fillStyle = ln.health > 80 ? '#10b981' : ln.health > 55 ? '#f59e0b' : '#ef4444';
      ctx.fillRect(540, ln.y - 31, (126 * ln.health) / 100, 8);
      ctx.fillStyle = '#94a3b8';
      ctx.font = '10px monospace';
      ctx.fillText('OEE ' + Math.round(ln.health) + '%', 482, ln.y - 24);

      // PLC Box
      drawRoundedBox(ctx, 38, ln.y - 10, 62, 34, 5, '#020617', ln.halted ? '#ef4444' : '#06b6d4');
      ctx.fillStyle = ln.halted ? '#f87171' : '#67e8f9';
      ctx.font = '700 10px monospace';
      ctx.fillText('PLC-' + ln.id, 51, ln.y + 11);

      // Conveyor Belt Track
      ctx.fillStyle = '#0b1220';
      ctx.fillRect(118, ln.y + 6, 545, 16);
      ctx.strokeStyle = '#334155';
      ctx.strokeRect(118, ln.y + 6, 545, 16);

      // Moving Parts on Conveyor
      ln.parts.forEach(function (pt) {
        const px = 126 + pt * 520;
        ctx.fillStyle = ln.halted ? '#ef4444' : '#10b981';
        ctx.fillRect(px, ln.y + 1, 18, 12);
        ctx.strokeStyle = '#020617';
        ctx.strokeRect(px, ln.y + 1, 18, 12);
      });

      // Spinning CNC Toolhead
      const cncX = 240, cncY = ln.y - 4;
      ctx.save();
      ctx.translate(cncX, cncY);
      ctx.rotate(ln.phase);
      ctx.strokeStyle = ln.halted ? '#ef4444' : '#22d3ee';
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(0, 0, 12, 0, Math.PI * 2); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(-12, 0); ctx.lineTo(12, 0); ctx.moveTo(0, -12); ctx.lineTo(0, 12); ctx.stroke();
      ctx.restore();

      // Articulating Robotic Assembly Arm
      const armBaseX = 430, armBaseY = ln.y + 6;
      const swing = Math.sin(ln.phase * 0.8) * 0.45;
      const jx = armBaseX + Math.cos(-1.1 + swing) * 24;
      const jy = armBaseY + Math.sin(-1.1 + swing) * 24;
      const ex = jx + Math.cos(-0.2 - swing) * 20;
      const ey = jy + Math.sin(-0.2 - swing) * 20;
      ctx.strokeStyle = '#94a3b8';
      ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(armBaseX, armBaseY); ctx.lineTo(jx, jy); ctx.lineTo(ex, ey); ctx.stroke();
      ctx.fillStyle = ln.halted ? '#ef4444' : '#f59e0b';
      ctx.beginPath(); ctx.arc(ex, ey, 3.5, 0, Math.PI * 2); ctx.fill();
    });

    // Draw AGV Shuttles
    agvs.forEach(function (a) {
      drawRoundedBox(ctx, a.x - 18, a.y - 11, 36, 22, 4, a.queued ? '#450a0a' : '#0c4a6e', a.queued ? '#ef4444' : '#38bdf8');
      ctx.fillStyle = '#e0f2fe';
      ctx.font = '700 9.5px monospace';
      ctx.fillText('AGV', a.x - 10, a.y + 3);
    });

    // Draw Animated Glowing Packets
    state.packets.forEach(function (p) {
      if (p.cx === undefined) return;
      ctx.save();
      ctx.fillStyle = p.color;
      ctx.shadowColor = p.color;
      ctx.shadowBlur = 10;
      ctx.beginPath();
      ctx.arc(p.cx, p.cy, p.kind === 'telemetry' ? 4 : 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    });

    // Draw Repair Drones
    state.drones.forEach(function (d) {
      ctx.save();
      ctx.fillStyle = '#10b981';
      ctx.shadowColor = '#10b981';
      ctx.shadowBlur = 12;
      ctx.beginPath();
      ctx.arc(d.x, d.y, 7, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#ecfdf5';
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(d.x - 11, d.y); ctx.lineTo(d.x + 11, d.y); ctx.stroke();
      ctx.restore();
    });

    // Draw Interception Bursts
    state.bursts.forEach(function (b) {
      ctx.globalAlpha = Math.max(0, b.life);
      ctx.fillStyle = b.color;
      ctx.beginPath();
      ctx.arc(b.x, b.y, 2.8, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.globalAlpha = 1;
  }

  function renderOscilloscope() {
    const sw = scopeCanvas.width, sh = scopeCanvas.height;
    sctx.fillStyle = '#020817';
    sctx.fillRect(0, 0, sw, sh);

    sctx.strokeStyle = 'rgba(51, 65, 85, 0.35)';
    sctx.lineWidth = 1;
    for (let y = 25; y < sh; y += 30) {
      sctx.beginPath(); sctx.moveTo(0, y); sctx.lineTo(sw, y); sctx.stroke();
    }

    function plotLine(arr, maxVal, color) {
      sctx.beginPath();
      arr.forEach(function (v, idx) {
        const x = (idx / (arr.length - 1)) * (sw - 12) + 6;
        const y = sh - 14 - (Math.min(maxVal, v) / maxVal) * (sh - 34);
        if (idx === 0) sctx.moveTo(x, y); else sctx.lineTo(x, y);
      });
      sctx.strokeStyle = color;
      sctx.lineWidth = 2;
      sctx.stroke();
    }

    plotLine(state.scopeThroughput, 170, '#06b6d4');
    plotLine(state.scopeOee, 105, '#10b981');

    sctx.font = '600 10px monospace';
    sctx.fillStyle = '#22d3ee';
    sctx.fillText('THROUGHPUT (CYAN)', 8, 14);
    sctx.fillStyle = '#34d399';
    sctx.fillText('OEE % (EMERALD)', 155, 14);
  }

  function loop() {
    if (window.StudioBus.running && window.StudioBus.activeTab === 'factory') {
      stepSimulation(window.StudioBus.speed);
    }
    if (window.StudioBus.activeTab === 'factory') {
      renderFactory();
      renderOscilloscope();
    }
    requestAnimationFrame(loop);
  }

  // Bind UI Controls
  document.querySelectorAll('#factory-scenarios .scenario-btn').forEach(function (btn) {
    btn.addEventListener('click', function () {
      state.scenario = btn.getAttribute('data-sc');
      document.querySelectorAll('#factory-scenarios .scenario-btn').forEach(function (b) { b.classList.remove('active'); });
      btn.classList.add('active');
      pushLog('Switched scenario -> ' + btn.querySelector('.sc-name').textContent, state.scenario === 'normal' ? 'info' : 'warn');
    });
  });

  ['sqli', 'dmz', 'physics', 'pdm'].forEach(function (k) {
    const el = document.getElementById('def-' + k);
    el.addEventListener('change', function () {
      if (k === 'sqli') state.defSqli = el.checked;
      if (k === 'dmz') state.defDmz = el.checked;
      if (k === 'physics') state.defPhysics = el.checked;
      if (k === 'pdm') state.defPdm = el.checked;
      updateDefPill();
      pushLog('Control [' + k.toUpperCase() + '] set to ' + (el.checked ? 'ENABLED' : 'DISABLED'), el.checked ? 'ok' : 'warn');
    });
  });

  window.StudioBus.onReset(function () {
    state.packets = [];
    state.bursts = [];
    state.drones = [];
    state.blocked = 0;
    state.downtime = 0;
    state.throughput = 142;
    state.oee = 96.4;
    lines.forEach(function (l) { l.health = 97; l.wear = 20; l.halted = false; });
    logEl.innerHTML = '';
    pushLog('Digital Twin reset to clean baseline.', 'info');
    updateKPIs();
  });

  updateDefPill();
  pushLog('Smart Factory OT/IT Digital Twin online (60fps). Toggle defenses or launch attack scenarios.', 'info');
  requestAnimationFrame(loop);
})();
