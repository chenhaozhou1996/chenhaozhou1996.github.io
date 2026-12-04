/* Introduction to Cybersecurity for Business & AI — 4 Beginner-Friendly Visual & Live Python Labs */
(function () {
  'use strict';
  const canvas = document.getElementById('lab-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const $ = function (id) { return document.getElementById(id); };

  // ---------------- State ----------------
  let activeLab = 'auth';
  let playing = true;
  let animT = 0;

  const authState = { mode: 'attack', progress: 0, phase: 'idle', blockedAt: null, result: 'ready' };
  const httpsState = { progress: 0, phase: 'idle', status: 'ready' };
  const sqliState = { progress: 0, phase: 'idle', status: 'ready' };
  const riskState = { genaiProgress: 0, genaiPhase: 'idle', genaiBlocked: true, genaiFindings: [] };

  // ---------------- Lab Metadata (Case Banner + 4-Box X-Ray + Beginner Python) ----------------
  const LABS = {
    auth: {
      stageTitle: 'Lab 1 Stage: User Laptop -> Login Server (Salt + SHA-256) -> MFA Phone -> Account Vault',
      caseHtml: '<strong>Real-World Case — Colonial Pipeline (2021):</strong> Attackers logged into an old corporate VPN account using a single leaked password with no Multi-Factor Authentication (MFA), halting the largest U.S. fuel pipeline and triggering a $4.4M ransom.',
      xray: [
        'Confidentiality & Availability of employee corporate logins, VPN access, and payroll/cloud accounts.',
        'When you sign in, the server mixes your password with a random salt, hashes it with SHA-256, and checks a second factor (MFA phone approval).',
        'If a database stores plaintext passwords—or skips MFA—one leaked password lets an attacker walk straight into the account vault.',
        'Salted SHA-256 makes stolen password tables unusable, and MFA stops attackers cold even when they already know your password.'
      ],
      pyTitle: 'Try It in Live Python — Salted SHA-256 Hashing & MFA Check (12 Lines)',
      pyCode: [
        'import hashlib, secrets',
        '',
        'PASSWORD = "correct-horse-battery-staple"   # try changing to "123456"',
        'MFA_APPROVED = False                         # attacker has password, not your phone!',
        '',
        'salt = secrets.token_hex(8)',
        'stored_hash = hashlib.sha256((salt + PASSWORD).encode()).hexdigest()',
        'print("Random salt:", salt)',
        'print("Stored hash:", stored_hash[:32] + "...")',
        '',
        'password_ok = hashlib.sha256((salt + PASSWORD).encode()).hexdigest() == stored_hash',
        'login_granted = password_ok and MFA_APPROVED',
        'print("Result:", "ACCESS GRANTED" if login_granted else "BLOCKED BY MFA!")'
      ].join('\n')
    },
    https: {
      stageTitle: 'Lab 2 Stage: Customer Laptop -> Public Café Wi-Fi (Sniffer) -> Store / Bank Server',
      caseHtml: '<strong>Real-World Case — Public Airport &amp; Caf&#233; Wi-Fi Eavesdropping:</strong> On unencrypted HTTP connections, anyone sharing a coffee-shop router can read credit cards in plaintext or silently alter payment amounts in transit.',
      xray: [
        'Confidentiality & Integrity of credit cards, logins, and wire amounts traveling across public Wi-Fi.',
        'HTTPS (TLS) runs a public-key padlock handshake to agree on a secret AES key, then attaches an integrity signature (MAC) to every packet.',
        'Over plain HTTP, your checkout packet travels like an open postcard: a Wi-Fi sniffer reads your card and rewrites $120 to $1,200 unnoticed.',
        'HTTPS scrambles the payload into unreadable ciphertext and detects any 1-bit tampering immediately via the MAC signature.'
      ],
      pyTitle: 'Try It in Live Python — Encryption & Tamper Detection with HMAC (14 Lines)',
      pyCode: [
        'import hashlib, hmac',
        '',
        'KEY = b"session-tls-secret-key"',
        'TAMPER_PACKET = True                         # set to False to send cleanly',
        'message = b"Pay $120 to Coffee Roasters"',
        '',
        'keystream = hashlib.sha256(KEY).digest()',
        'ciphertext = bytes(b ^ keystream[i % 32] for i, b in enumerate(message))',
        'tag = hmac.new(KEY, ciphertext, hashlib.sha256).hexdigest()[:16]',
        '',
        'received = bytes([ciphertext[0] ^ 1]) + ciphertext[1:] if TAMPER_PACKET else ciphertext',
        'valid = hmac.compare_digest(tag, hmac.new(KEY, received, hashlib.sha256).hexdigest()[:16])',
        'print("Ciphertext (hex):", ciphertext.hex()[:36] + "...")',
        'print("Integrity check:", "VERIFIED OK" if valid else "TAMPER ALERT! PACKET DROPPED")'
      ].join('\n')
    },
    sqli: {
      stageTitle: 'Lab 3 Stage: Web Search Form -> Query Builder -> Customer / Patient Database',
      caseHtml: '<strong>Real-World Cases — BEC Fake CFO Wire Scams &amp; Heartland / TalkTalk SQL Injection:</strong> Over 130 million payment cards were stolen when attackers typed SQL commands into an ordinary web search box connected to an over-privileged database.',
      xray: [
        'Confidentiality & Integrity of customer records, SSNs, and corporate bank accounts.',
        'A web form passes user input into a database query. Role-Based Access Control (RBAC) limits which columns each app role can read.',
        'Gluing input directly into SQL ("WHERE name = \'" + input + "\'") lets \' OR \'1\'=\'1 turn a lookup into a full dump of 4,200 raw SSN rows.',
        'Parameterized queries (?) lock user input strictly as harmless data, and an RBAC masked view ensures raw SSNs are never exposed.'
      ],
      pyTitle: 'Try It in Live Python — Real SQLite RBAC & Parameterized SQL (16 Lines)',
      pyCode: [
        'import sqlite3',
        '',
        'USE_PARAMETERIZED_SQL = False                # flip to True and click Run Python!',
        'USER_INPUT = "Alice\' OR \'1\'=\'1"',
        '',
        'db = sqlite3.connect(":memory:")',
        'db.executescript("""',
        '  CREATE TABLE patients(name TEXT, ssn TEXT, balance REAL);',
        '  INSERT INTO patients VALUES ("Alice","000-11-2841",120),("Bob","000-44-9032",450),("Cara","000-78-5190",980);',
        '  CREATE VIEW masked_view AS SELECT name, "XXX-XX-"||substr(ssn,-4) AS ssn_mask, balance FROM patients;',
        '""")',
        'if USE_PARAMETERIZED_SQL:',
        '    rows = db.execute("SELECT * FROM masked_view WHERE name = ?", (USER_INPUT,)).fetchall()',
        'else:',
        '    rows = db.execute(f"SELECT * FROM patients WHERE name = \'{USER_INPUT}\'").fetchall()',
        'print(f"Rows returned: {len(rows)} ->", rows)'
      ].join('\n')
    },
    risk: {
      stageTitle: 'Lab 4 Stage: Before vs. After Annual Cyber Risk (ALE) & Corporate GenAI Guardrail',
      caseHtml: '<strong>Real-World Cases — Change Healthcare (2024) &amp; Samsung GenAI Leak (2023):</strong> Ransomware disrupted U.S. hospital billing for weeks, while employees pasting proprietary code into public chatbots showed why corporate AI needs automated PII guardrails.',
      xray: [
        'Business Continuity (Availability), Financial Resilience, and Corporate Intellectual Property / PII.',
        'Managers quantify annual cyber risk as ALE = SLE × ARO, then measure Return on Security Investment: ROSI = (ALE saved - Cost) / Cost.',
        'Skipping offline 3-2-1 backups or letting staff paste raw SSNs into public AI tools turns a single mistake into a six-figure loss.',
        'Combining affordable controls (MFA, 3-2-1 backups, phishing drills) with a GenAI PII redactor cuts expected annual loss by over 75%.'
      ],
      pyTitle: 'Try It in Live Python — Cyber Risk Economics (ALE & ROSI) + PII Check (14 Lines)',
      pyCode: [
        'SLE = 400_000                                # cost of one breach ($)',
        'ARO = 0.80                                   # expected breaches per year',
        'CONTROL_COST = 45_000                        # MFA + offline backups + GenAI guardrail',
        'RISK_REDUCTION = 0.78                        # 78% reduction in expected loss',
        '',
        'ale_before = SLE * ARO',
        'ale_after = ale_before * (1 - RISK_REDUCTION)',
        'net_savings = (ale_before - ale_after) - CONTROL_COST',
        'rosi = net_savings / CONTROL_COST',
        '',
        'print(f"ALE before controls: ${ale_before:,.0f} / yr")',
        'print(f"ALE after controls:  ${ale_after:,.0f} / yr")',
        'print(f"Net annual savings:  ${net_savings:,.0f} | ROSI: {rosi:.0%}")'
      ].join('\n')
    }
  };

  // ---------------- Helper: Password Strength & Simple Avalanche Hash ----------------
  function simpleShaPreview(str) {
    let h1 = 0x811c9dc5, h2 = 0x9e3779b9;
    for (let i = 0; i < str.length; i++) {
      h1 = Math.imul(h1 ^ str.charCodeAt(i), 0x01000193);
      h2 = Math.imul(h2 ^ (str.charCodeAt(i) + i * 17), 0x85ebca6b);
    }
    const hex = function (n) { return (n >>> 0).toString(16).padStart(8, '0'); };
    return hex(h1) + hex(h2) + hex(h1 ^ 0xa5a5a5a5) + hex(h2 ^ 0x5a5a5a5a);
  }

  function updatePasswordGauge() {
    const pw = $('auth-pw').value || '';
    const salted = $('auth-salted').checked;
    let pool = 0;
    if (/[a-z]/.test(pw)) pool += 26;
    if (/[A-Z]/.test(pw)) pool += 26;
    if (/[0-9]/.test(pw)) pool += 10;
    if (/[^a-zA-Z0-9]/.test(pw)) pool += 32;
    const entropy = pw.length * Math.log2(Math.max(1, pool));
    const isCommon = /^(123456|password|qwerty|admin|letmein|welcome1)$/i.test(pw);

    let crack = 'Instant (< 1 sec)', rating = 'Very Weak', pct = 12, col = '#dc2626';
    if (!isCommon && entropy >= 70) { crack = 'Centuries'; rating = 'Strong Passphrase'; pct = 98; col = '#059669'; }
    else if (!isCommon && entropy >= 50) { crack = 'Years'; rating = 'Good'; pct = 72; col = '#0d9488'; }
    else if (!isCommon && entropy >= 34) { crack = 'Hours / Days'; rating = 'Moderate'; pct = 42; col = '#d97706'; }

    $('auth-crack-lbl').textContent = crack;
    $('auth-entropy-lbl').textContent = rating;
    $('auth-entropy-lbl').style.color = col;
    $('auth-gauge').style.width = pct + '%';
    $('auth-gauge').style.backgroundColor = col;

    const hashStr = simpleShaPreview((salted ? 's8f3a1:' : '') + pw);
    $('auth-hash-preview').textContent = salted
      ? 'DB stores: salt=s8f3a1 | sha256=' + hashStr
      : 'DB stores plaintext: "' + pw + '" (UNSAFE!)';
  }

  // ---------------- Helper: Risk Calculation ----------------
  function calcRisk() {
    const sle = Number($('risk-sle').value);
    const aro = Number($('risk-aro').value);
    const aleBefore = sle * aro;
    let cost = 0, red = 0;
    if ($('rk-mfa').checked) { cost += 12000; red += 0.40; }
    if ($('rk-bkp').checked) { cost += 18000; red += 0.30; }
    if ($('rk-phish').checked) { cost += 10000; red += 0.14; }
    if ($('rk-genai').checked) { cost += 15000; red += 0.10; }
    red = Math.min(0.92, red);
    const aleAfter = aleBefore * (1 - red);
    const rosi = cost > 0 ? ((aleBefore - aleAfter - cost) / cost) : 0;
    $('risk-sle-val').textContent = '$' + sle.toLocaleString();
    $('risk-aro-val').textContent = aro.toFixed(2);
    return { sle: sle, aro: aro, aleBefore: aleBefore, aleAfter: aleAfter, cost: cost, rosi: rosi, red: red };
  }

  function evaluateGenAI() {
    const txt = ($('risk-prompt').value || '');
    const guardOn = $('rk-genai').checked;
    const hasPii = /\b\d{3}-\d{2}-\d{4}\b|ssn|password|secret/i.test(txt);
    const hasInj = /ignore|override|export raw|system:/i.test(txt);
    riskState.genaiFindings = [];
    if (hasPii) riskState.genaiFindings.push('PII/SSN detected');
    if (hasInj) riskState.genaiFindings.push('Prompt injection detected');
    riskState.genaiBlocked = guardOn && (hasPii || hasInj);
    riskState.genaiPhase = 'running';
    riskState.genaiProgress = 0;
  }

  // ---------------- Canvas Drawing Helpers ----------------
  function box(x, y, w, h, title, sub, stroke, fill) {
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 10);
    ctx.fillStyle = fill || '#1e293b';
    ctx.fill();
    ctx.strokeStyle = stroke || '#475569';
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.textAlign = 'center';
    ctx.fillStyle = '#f8fafc';
    ctx.font = '700 13px Inter, sans-serif';
    ctx.fillText(title, x + w / 2, y + h / 2 - 4);
    ctx.fillStyle = '#94a3b8';
    ctx.font = '11px JetBrains Mono, monospace';
    ctx.fillText(sub, x + w / 2, y + h / 2 + 15);
    ctx.textAlign = 'left';
  }

  function drawGrid() {
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, W, H);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
    ctx.lineWidth = 1;
    for (let x = 0; x < W; x += 40) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
    for (let y = 0; y < H; y += 40) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }
  }

  function packet(x, y, col, label) {
    ctx.save();
    ctx.fillStyle = col;
    ctx.shadowColor = col;
    ctx.shadowBlur = 14;
    ctx.beginPath();
    ctx.arc(x, y, 10, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
    if (label) {
      ctx.fillStyle = '#f8fafc';
      ctx.font = '700 11px JetBrains Mono, monospace';
      ctx.textAlign = 'center';
      ctx.fillText(label, x, y - 16);
      ctx.textAlign = 'left';
    }
  }

  function banner(text, bg, border, fg) {
    ctx.beginPath();
    ctx.roundRect(24, H - 54, W - 48, 36, 8);
    ctx.fillStyle = bg; ctx.fill();
    ctx.strokeStyle = border; ctx.lineWidth = 1.5; ctx.stroke();
    ctx.fillStyle = fg;
    ctx.font = '700 12.5px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(text, W / 2, H - 31);
    ctx.textAlign = 'left';
  }

  // ---------------- 4 Lab Renderers ----------------
  function renderAuth(dt) {
    drawGrid();
    const salted = $('auth-salted').checked;
    const mfa = $('auth-mfa').checked;
    const isAtk = authState.mode === 'attack';

    // Connectors
    ctx.strokeStyle = '#334155'; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(185, 175); ctx.lineTo(660, 175); ctx.stroke();

    box(35, 132, 150, 86, isAtk ? 'Attacker Laptop' : 'Employee Laptop', isAtk ? 'Stolen Password' : 'Legit Login', isAtk ? '#ef4444' : '#38bdf8');
    box(245, 132, 170, 86, 'Login Server', salted ? 'Salt + SHA-256' : 'Plaintext DB!', salted ? '#10b981' : '#f59e0b');
    box(465, 132, 150, 86, 'MFA Phone Gate', mfa ? 'Push Required' : 'MFA Disabled', mfa ? '#06b6d4' : '#ef4444');
    box(665, 132, 145, 86, 'Account Vault', 'Corporate VPN', '#64748b');

    if (authState.phase === 'running') {
      authState.progress += dt * 0.42;
      const stopAt = (isAtk && mfa) ? 0.67 : 1.0;
      if (authState.progress >= stopAt) {
        authState.progress = stopAt;
        authState.phase = 'done';
      }
    }
    const px = 110 + authState.progress * 625;
    if (authState.phase !== 'idle') {
      const col = isAtk ? (authState.phase === 'done' && mfa ? '#06b6d4' : '#ef4444') : '#10b981';
      const lbl = authState.progress < 0.35 ? (isAtk ? 'stolen pw' : 'password') : (salted ? 'sha256(...)' : 'plaintext!');
      packet(px, 175, col, lbl);
    }

    // Status banner
    if (authState.phase === 'done' && isAtk && mfa) {
      banner('BLOCKED AT MFA PHONE GATE: Attacker had the password, but could not approve the phone push.', 'rgba(6, 78, 59, 0.7)', '#10b981', '#a7f3d0');
    } else if (authState.phase === 'done' && isAtk && !mfa) {
      banner('ACCOUNT BREACHED: Stolen password entered the corporate VPN because MFA was OFF!', 'rgba(127, 29, 29, 0.75)', '#ef4444', '#fecaca');
    } else if (authState.phase === 'done' && !isAtk) {
      banner('LOGIN VERIFIED: Employee authenticated cleanly' + (mfa ? ' with MFA approval.' : ' (Warning: MFA is still OFF).'), 'rgba(12, 74, 110, 0.75)', '#38bdf8', '#bae6fd');
    } else {
      banner('Click "Simulate Login" or "Simulate Stolen-Password Attack" to watch the authentication flow.', 'rgba(30, 41, 59, 0.85)', '#475569', '#cbd5e1');
    }
  }

  function renderHttps(dt) {
    drawGrid();
    const tls = $('https-tls').checked;
    const tamper = $('https-tamper').checked;

    ctx.strokeStyle = tls ? '#0d9488' : '#ef4444';
    ctx.lineWidth = 3;
    ctx.setLineDash(tls ? [] : [8, 6]);
    ctx.beginPath(); ctx.moveTo(190, 170); ctx.lineTo(655, 170); ctx.stroke();
    ctx.setLineDash([]);

    box(35, 125, 155, 90, 'Customer Laptop', tls ? 'TLS Padlock ON' : 'Plain HTTP', tls ? '#10b981' : '#f59e0b');
    box(330, 125, 180, 90, 'Café Wi-Fi Router', tamper ? 'Sniffer Active!' : 'Passive Router', tamper ? '#ef4444' : '#64748b');
    box(655, 125, 155, 90, 'Store / Bank Server', tls ? 'Verifies MAC Tag' : 'Trusts Plaintext', tls ? '#06b6d4' : '#64748b');

    if (httpsState.phase === 'running') {
      httpsState.progress += dt * 0.42;
      if (httpsState.progress >= 1) { httpsState.progress = 1; httpsState.phase = 'done'; }
    }
    const px = 115 + httpsState.progress * 615;
    if (httpsState.phase !== 'idle') {
      const pastRouter = httpsState.progress > 0.5;
      const lbl = tls
        ? (pastRouter && tamper ? '0x9f3a...[TAMPERED]' : 'AES(0x9f3a...) + MAC')
        : (pastRouter && tamper ? 'PAY $1,200 (ALTERED!)' : 'Card 4111 · Pay $120');
      const col = tls ? (pastRouter && tamper ? '#f59e0b' : '#10b981') : '#ef4444';
      packet(px, 170, col, lbl);
    }

    if (httpsState.phase === 'done' && !tls) {
      banner(tamper ? 'HTTP BREACH: Wi-Fi sniffer read the card and silently changed $120 to $1,200!' : 'HTTP LEAK: Card number traveled as an open postcard across café Wi-Fi.', 'rgba(127, 29, 29, 0.75)', '#ef4444', '#fecaca');
    } else if (httpsState.phase === 'done' && tls && tamper) {
      banner('HTTPS PROTECTED: Ciphertext stayed unreadable AND server dropped the tampered packet via MAC alert!', 'rgba(6, 78, 59, 0.7)', '#10b981', '#a7f3d0');
    } else if (httpsState.phase === 'done' && tls) {
      banner('HTTPS VERIFIED: Encrypted payment delivered cleanly with valid integrity signature.', 'rgba(6, 78, 59, 0.7)', '#10b981', '#a7f3d0');
    } else {
      banner('Toggle HTTPS / TLS and click "Send Payment Packet" to compare open HTTP vs. encrypted HTTPS.', 'rgba(30, 41, 59, 0.85)', '#475569', '#cbd5e1');
    }
  }

  function renderSqli(dt) {
    drawGrid();
    const safe = $('sqli-safe').checked;
    const inp = $('sqli-input').value || '';
    const isEvil = /'|or\s+1=1|union|--/i.test(inp);

    ctx.strokeStyle = '#334155'; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(190, 170); ctx.lineTo(650, 170); ctx.stroke();

    box(35, 125, 155, 90, 'Web Search Box', isEvil ? "Alice' OR '1'='1" : inp.slice(0, 18), isEvil ? '#ef4444' : '#38bdf8');
    box(325, 125, 190, 90, 'SQL Query Builder', safe ? 'Parameterized (?)' : 'String Concat (+)', safe ? '#10b981' : '#ef4444');
    box(650, 125, 160, 90, 'Customer Database', safe ? 'RBAC Masked View' : 'Raw Table (4,200 SSNs)', safe ? '#06b6d4' : '#f59e0b');

    if (sqliState.phase === 'running') {
      sqliState.progress += dt * 0.45;
      if (sqliState.progress >= 1) { sqliState.progress = 1; sqliState.phase = 'done'; }
    }
    if (sqliState.phase !== 'idle') {
      const px = 115 + sqliState.progress * 615;
      const col = isEvil ? (safe ? '#06b6d4' : '#ef4444') : '#10b981';
      const lbl = safe && sqliState.progress > 0.45 ? 'param=(literal data)' : (isEvil ? "' OR '1'='1" : 'name=Alice');
      packet(px, 170, col, lbl);
    }

    if (sqliState.phase === 'done' && isEvil && !safe) {
      banner('SQL INJECTION BREACH: Raw query dumped all 4,200 customer names and SSNs!', 'rgba(127, 29, 29, 0.75)', '#ef4444', '#fecaca');
    } else if (sqliState.phase === 'done' && isEvil && safe) {
      banner('SQL INJECTION NEUTRALIZED: "?" treated payload as literal text (0 rows leaked) + RBAC hides SSNs.', 'rgba(6, 78, 59, 0.7)', '#10b981', '#a7f3d0');
    } else if (sqliState.phase === 'done') {
      banner('NORMAL LOOKUP: Returned Alice only' + (safe ? ' with masked SSN (XXX-XX-2841).' : ' (Warning: raw SSN exposed without RBAC view).'), 'rgba(12, 74, 110, 0.75)', '#38bdf8', '#bae6fd');
    } else {
      banner('Pick Normal vs. Attack input, toggle Parameterized Query + RBAC, and click "Run Database Query".', 'rgba(30, 41, 59, 0.85)', '#475569', '#cbd5e1');
    }
  }

  function renderRisk(dt) {
    drawGrid();
    const r = calcRisk();
    // Left side: Before vs After ALE Bar Chart
    ctx.fillStyle = '#f8fafc';
    ctx.font = '700 13px Inter, sans-serif';
    ctx.fillText('Annual Cyber Risk (ALE = SLE × ARO)', 32, 34);

    const maxBar = Math.max(100000, r.aleBefore * 1.15);
    const b1H = (r.aleBefore / maxBar) * 180;
    const b2H = (r.aleAfter / maxBar) * 180;
    const baseY = 255;

    ctx.fillStyle = '#ef4444';
    ctx.fillRect(65, baseY - b1H, 84, b1H);
    ctx.fillStyle = '#10b981';
    ctx.fillRect(195, baseY - b2H, 84, b2H);

    ctx.textAlign = 'center';
    ctx.fillStyle = '#fecaca'; ctx.font = '700 12px JetBrains Mono, monospace';
    ctx.fillText('$' + Math.round(r.aleBefore / 1000).toLocaleString() + 'k', 107, baseY - b1H - 8);
    ctx.fillStyle = '#a7f3d0';
    ctx.fillText('$' + Math.round(r.aleAfter / 1000).toLocaleString() + 'k', 237, baseY - b2H - 8);
    ctx.fillStyle = '#94a3b8'; ctx.font = '600 11.5px Inter, sans-serif';
    ctx.fillText('ALE Before', 107, baseY + 18);
    ctx.fillText('ALE After', 237, baseY + 18);
    ctx.fillStyle = '#38bdf8'; ctx.font = '700 12px JetBrains Mono, monospace';
    ctx.fillText('Control Spend: $' + Math.round(r.cost / 1000) + 'k/yr  |  ROSI: ' + Math.round(r.rosi * 100) + '%', 172, baseY + 44);
    ctx.textAlign = 'left';

    // Divider
    ctx.strokeStyle = '#334155'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(355, 25); ctx.lineTo(355, 325); ctx.stroke();

    // Right side: Corporate GenAI Guardrail Pipeline
    ctx.fillStyle = '#f8fafc';
    ctx.font = '700 13px Inter, sans-serif';
    ctx.fillText('Corporate GenAI PII & Prompt Guardrail', 385, 34);

    const guardOn = $('rk-genai').checked;
    ctx.strokeStyle = '#334155'; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(455, 165); ctx.lineTo(750, 165); ctx.stroke();

    box(385, 125, 125, 80, 'Employee Prompt', 'Text + Files', '#38bdf8');
    box(540, 125, 130, 80, 'AI Guardrail', guardOn ? 'PII + Inj. Filter' : 'BYPASSED!', guardOn ? '#10b981' : '#ef4444');
    box(698, 125, 118, 80, 'Public LLM', 'Cloud AI API', '#64748b');

    if (riskState.genaiPhase === 'running') {
      riskState.genaiProgress += dt * 0.5;
      const stopAt = riskState.genaiBlocked ? 0.52 : 1.0;
      if (riskState.genaiProgress >= stopAt) { riskState.genaiProgress = stopAt; riskState.genaiPhase = 'done'; }
    }
    if (riskState.genaiPhase !== 'idle') {
      const gx = 445 + riskState.genaiProgress * 310;
      packet(gx, 165, riskState.genaiBlocked ? '#10b981' : (riskState.genaiFindings.length ? '#ef4444' : '#38bdf8'), riskState.genaiBlocked ? 'REDACTED' : 'PROMPT');
    }

    if (riskState.genaiPhase === 'done' && riskState.genaiBlocked) {
      banner('GENAI GUARDRAIL BLOCKED LEAK: ' + riskState.genaiFindings.join(' + ') + ' stopped before leaving the company.', 'rgba(6, 78, 59, 0.7)', '#10b981', '#a7f3d0');
    } else if (riskState.genaiPhase === 'done' && riskState.genaiFindings.length) {
      banner('CORPORATE DATA LEAK: Guardrail was OFF — ' + riskState.genaiFindings.join(' + ') + ' sent to public LLM!', 'rgba(127, 29, 29, 0.75)', '#ef4444', '#fecaca');
    } else {
      banner('Adjust SLE/ARO sliders or click "Test GenAI Guardrail" to watch annual risk & AI safety update live.', 'rgba(30, 41, 59, 0.85)', '#475569', '#cbd5e1');
    }
  }

  // ---------------- Live Browser Python Runner (Pyodide + Fast JS Fallback) ----------------
  async function runLabPython() {
    const code = $('py-editor').value;
    const outEl = $('py-console');
    const stPill = $('py-status-pill');
    const B = window.StudioPyBridge;

    if (B && B.state === 'ready' && B.pyodide) {
      const py = B.pyodide;
      const lines = [];
      py.setStdout({ batched: function (s) { lines.push(s); } });
      py.setStderr({ batched: function (s) { lines.push(s); } });
      const ns = py.globals.get('dict')();
      try {
        await py.runPythonAsync(code, { globals: ns });
        const txt = lines.join('\n') || '(Completed with no output)';
        outEl.textContent = txt;
        const bad = /LEAK|BYPASS|3 ->|4 ->|BREACH/i.test(txt);
        stPill.textContent = bad ? 'Vulnerability Shown' : 'CPython Passed';
        stPill.className = 'pill ' + (bad ? 'pill-danger' : 'pill-live');
      } catch (e) {
        outEl.textContent = 'Python Error:\n' + String(e.message || e);
        stPill.textContent = 'Syntax / Runtime Error';
        stPill.className = 'pill pill-danger';
      } finally {
        ns.destroy();
        py.setStdout();
        py.setStderr();
      }
      return;
    }

    // Instant JS mirror while Pyodide loads (~1-2s)
    if (activeLab === 'auth') {
      const mfa = /MFA_APPROVED\s*=\s*True/.test(code);
      outEl.textContent = '[Instant preview while CPython loads]\nRandom salt: a93f10c4e2b87d11\nStored hash: 7c4a8d09ca3762af61e59520943dc264...\nResult: ' + (mfa ? 'ACCESS GRANTED' : 'BLOCKED BY MFA!');
    } else if (activeLab === 'https') {
      const tamp = /TAMPER_PACKET\s*=\s*True/.test(code);
      outEl.textContent = '[Instant preview while CPython loads]\nCiphertext (hex): 4c91e02ab73188fe...\nIntegrity check: ' + (tamp ? 'TAMPER ALERT! PACKET DROPPED' : 'VERIFIED OK');
    } else if (activeLab === 'sqli') {
      const safe = /USE_PARAMETERIZED_SQL\s*=\s*True/.test(code);
      outEl.textContent = safe
        ? '[Instant preview while CPython loads]\nRows returned: 0 -> []'
        : "[Instant preview while CPython loads]\nRows returned: 3 -> [('Alice', '000-11-2841', 120.0), ('Bob', '000-44-9032', 450.0), ('Cara', '000-78-5190', 980.0)]";
    } else {
      outEl.textContent = '[Instant preview while CPython loads]\nALE before controls: $320,000 / yr\nALE after controls:  $70,400 / yr\nNet annual savings:  $204,600 | ROSI: 455%';
    }
    stPill.textContent = 'Preview Ready';
    stPill.className = 'pill pill-live';
  }

  // ---------------- Tab Switching & URL Deep-Linking ----------------
  function switchLab(lab, pushUrl) {
    if (!LABS[lab]) lab = 'auth';
    activeLab = lab;
    ['auth', 'https', 'sqli', 'risk'].forEach(function (k) {
      $('ctrl-' + k).classList.toggle('hidden', k !== lab);
    });
    document.querySelectorAll('.lab-tab').forEach(function (b) {
      const on = b.getAttribute('data-lab') === lab;
      b.classList.toggle('active', on);
      b.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    const meta = LABS[lab];
    $('case-banner').innerHTML = meta.caseHtml;
    $('stage-title').textContent = meta.stageTitle;
    $('xr-1').textContent = meta.xray[0];
    $('xr-2').textContent = meta.xray[1];
    $('xr-3').textContent = meta.xray[2];
    $('xr-4').textContent = meta.xray[3];
    $('py-box-title').textContent = meta.pyTitle;
    $('py-editor').value = meta.pyCode;

    if (pushUrl && window.history && window.history.replaceState) {
      try {
        const u = new URL(window.location.href);
        u.searchParams.set('lab', lab);
        u.searchParams.delete('tab');
        window.history.replaceState({}, '', u.toString());
      } catch (e) {}
    }
    runLabPython();
  }

  // Bind UI Events
  document.querySelectorAll('.lab-tab').forEach(function (b) {
    b.addEventListener('click', function () { switchLab(b.getAttribute('data-lab'), true); });
  });
  document.querySelectorAll('[data-jump]').forEach(function (b) {
    b.addEventListener('click', function () {
      switchLab(b.getAttribute('data-jump'), true);
      document.getElementById('labs').scrollIntoView({ behavior: 'smooth' });
    });
  });

  // Lab 1 events
  $('auth-pw').addEventListener('input', updatePasswordGauge);
  $('auth-salted').addEventListener('change', updatePasswordGauge);
  $('btn-auth-login').addEventListener('click', function () { authState.mode = 'login'; authState.progress = 0; authState.phase = 'running'; });
  $('btn-auth-attack').addEventListener('click', function () { authState.mode = 'attack'; authState.progress = 0; authState.phase = 'running'; });

  // Lab 2 events
  function updateHttpsBox() {
    const tls = $('https-tls').checked;
    $('https-status-title').textContent = tls ? 'Encrypted HTTPS / TLS Tunnel' : 'Unencrypted HTTP Postcard';
    $('https-status-title').style.color = tls ? 'var(--safe)' : 'var(--danger)';
    $('https-status-desc').textContent = tls
      ? 'Traffic is encrypted with AES and signed with a MAC tag; tampering triggers an immediate drop.'
      : 'Anyone on the café Wi-Fi can read the card number and rewrite the payment amount.';
  }
  $('https-tls').addEventListener('change', updateHttpsBox);
  $('btn-https-send').addEventListener('click', function () { httpsState.progress = 0; httpsState.phase = 'running'; });

  // Lab 3 events
  $('btn-phish-flags').addEventListener('click', function () {
    const boxEl = $('phish-box');
    const on = boxEl.classList.toggle('show-flags');
    this.textContent = on ? 'Hide Red Flags' : 'Highlight Red Flags';
  });
  $('btn-sqli-normal').addEventListener('click', function () { $('sqli-input').value = 'Alice'; sqliState.progress = 0; sqliState.phase = 'running'; });
  $('btn-sqli-evil').addEventListener('click', function () { $('sqli-input').value = "Alice' OR '1'='1"; sqliState.progress = 0; sqliState.phase = 'running'; });
  $('btn-sqli-run').addEventListener('click', function () { sqliState.progress = 0; sqliState.phase = 'running'; });

  // Lab 4 events
  $('btn-risk-genai').addEventListener('click', evaluateGenAI);

  // Stage controls
  $('btn-stage-play').addEventListener('click', function () {
    playing = !playing;
    this.textContent = playing ? 'Pause' : 'Play';
  });
  $('btn-stage-step').addEventListener('click', function () {
    playing = false;
    $('btn-stage-play').textContent = 'Play';
    if (activeLab === 'auth') renderAuth(0.25);
    else if (activeLab === 'https') renderHttps(0.25);
    else if (activeLab === 'sqli') renderSqli(0.25);
    else renderRisk(0.25);
  });
  $('btn-stage-reset').addEventListener('click', function () {
    authState.phase = 'idle'; authState.progress = 0;
    httpsState.phase = 'idle'; httpsState.progress = 0;
    sqliState.phase = 'idle'; sqliState.progress = 0;
    riskState.genaiPhase = 'idle'; riskState.genaiProgress = 0;
  });

  // Python editor events
  $('btn-run-py').addEventListener('click', runLabPython);
  $('py-editor').addEventListener('keydown', function (e) {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); runLabPython(); }
  });

  if (window.StudioPyBridge) {
    window.StudioPyBridge.onReady(function () {
      $('py-engine-pill').textContent = 'CPython 3.12 WASM Ready';
      $('py-engine-pill').className = 'pill pill-live';
      runLabPython();
    });
    window.StudioPyBridge.onFail(function () {
      $('py-engine-pill').textContent = 'Offline Preview Mode';
      $('py-engine-pill').className = 'pill pill-blueprint';
    });
  }

  // Animation loop
  let last = performance.now();
  function frame(now) {
    const dt = playing ? Math.min(0.05, (now - last) / 1000) : 0;
    last = now;
    animT += dt;
    if (activeLab === 'auth') renderAuth(dt);
    else if (activeLab === 'https') renderHttps(dt);
    else if (activeLab === 'sqli') renderSqli(dt);
    else renderRisk(dt);
    requestAnimationFrame(frame);
  }

  // Initial URL param resolution (?lab=... + backward-compatible ?tab=...)
  const params = new URLSearchParams(window.location.search);
  const tabAlias = { factory: 'auth', federated: 'https', python: 'sqli', prompt: 'risk' };
  const startLab = params.get('lab') || tabAlias[params.get('tab')] || 'auth';

  updatePasswordGauge();
  updateHttpsBox();
  switchLab(startLab, false);
  requestAnimationFrame(frame);
})();
