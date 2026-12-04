/* Business-School Online Courseware LMS Engine (12 Modules):
   - Progress tracking across Modules 01-12 (localStorage)
   - Track filtering on homepage (All / Foundations 1-4 / Operations 5-8 / Assurance 9-12)
   - Interactive Self-Check Quizzes with immediate rationale feedback
   - Live Browser Python & SQLite execution via Pyodide (+ offline deterministic fallback)
   - Active TOC section highlighting & legacy ?lab= deep-link routing */
(function () {
  'use strict';

  const STORAGE_KEY = 'cz_biz_cyber_course_v2';
  const TOTAL_MODULES = 12;

  function loadProgress() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) return JSON.parse(raw);
    } catch (e) {}
    return { visited: {}, completed: {} };
  }

  function saveProgress(p) {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(p)); } catch (e) {}
  }

  function markVisited(modId) {
    if (!modId) return;
    const p = loadProgress();
    p.visited[modId] = true;
    saveProgress(p);
    renderProgressUI();
  }

  function markCompleted(modId) {
    if (!modId) return;
    const p = loadProgress();
    p.visited[modId] = true;
    p.completed[modId] = true;
    saveProgress(p);
    renderProgressUI();
  }

  function renderProgressUI() {
    const p = loadProgress();
    const doneCount = Object.keys(p.completed).length;
    const pct = Math.round((doneCount / TOTAL_MODULES) * 100);

    document.querySelectorAll('[data-progress-text]').forEach(function (el) {
      el.textContent = doneCount + ' of ' + TOTAL_MODULES + ' modules completed';
    });
    document.querySelectorAll('[data-progress-pct]').forEach(function (el) {
      el.textContent = pct + '%';
    });
    document.querySelectorAll('[data-progress-fill]').forEach(function (el) {
      el.style.width = pct + '%';
    });
    document.querySelectorAll('[data-mod-dot]').forEach(function (dot) {
      const id = dot.getAttribute('data-mod-dot');
      const num = id.replace(/^m0?/, '');
      if (p.completed[id]) {
        dot.classList.add('done');
        dot.textContent = '\u2713';
      } else {
        dot.classList.remove('done');
        dot.textContent = num;
      }
    });
  }

  window.CourseLMS = {
    markCompleted: markCompleted,
    markVisited: markVisited,
    renderProgressUI: renderProgressUI
  };

  const currentMod = document.body.getAttribute('data-module');
  if (currentMod) markVisited(currentMod);
  renderProgressUI();

  // Deep-link redirect support on index.html
  if (document.body.classList.contains('home-page')) {
    const params = new URLSearchParams(window.location.search);
    const lab = (params.get('lab') || params.get('tab') || '').toLowerCase();
    const map = {
      risk: 'm01.html#tool',
      investment: 'm01.html#tool',
      auth: 'm02.html#tool',
      payment: 'm02.html#workshop',
      sqli: 'm03.html#sim',
      sql: 'm03.html#python-lab',
      python: 'm03.html#python-lab',
      network: 'm04.html#sim',
      vendor: 'm05.html#workshop',
      audit: 'm06.html#sim',
      continuity: 'm07.html#sim',
      genai: 'm08.html#genai-lab',
      https: 'm04.html#sim'
    };
    if (map[lab]) {
      window.location.replace(map[lab]);
      return;
    }

    // Track filter tabs on Course Homepage
    const filterBtns = Array.from(document.querySelectorAll('[data-track-filter]'));
    const modRows = Array.from(document.querySelectorAll('[data-track]'));
    filterBtns.forEach(function (btn) {
      btn.addEventListener('click', function () {
        const chosen = btn.getAttribute('data-track-filter');
        filterBtns.forEach(function (b) { b.classList.toggle('active', b === btn); });
        modRows.forEach(function (row) {
          const ok = chosen === 'all' || row.getAttribute('data-track') === chosen;
          row.classList.toggle('hidden', !ok);
        });
      });
    });
  }

  // ===== INTERACTIVE SELF-CHECK QUIZZES =====
  document.querySelectorAll('[data-quiz]').forEach(function (quizBox) {
    const modId = quizBox.getAttribute('data-quiz');
    const questions = Array.from(quizBox.querySelectorAll('.quiz-q'));
    const checkBtn = quizBox.querySelector('[data-quiz-check]');
    const resetBtn = quizBox.querySelector('[data-quiz-reset]');
    const scoreEl = quizBox.querySelector('[data-quiz-score]');

    if (checkBtn) {
      checkBtn.addEventListener('click', function () {
        let correct = 0;
        let answered = 0;
        questions.forEach(function (qEl, idx) {
          const correctVal = qEl.getAttribute('data-answer');
          const okText = qEl.getAttribute('data-ok') || 'Correct.';
          const noText = qEl.getAttribute('data-no') || 'Review the lesson notes above and try again.';
          const selected = qEl.querySelector('input[type="radio"]:checked');
          const fb = qEl.querySelector('.quiz-feedback');
          qEl.querySelectorAll('.quiz-opt').forEach(function (opt) {
            opt.classList.remove('is-correct', 'is-wrong');
          });
          if (!selected) {
            if (fb) {
              fb.textContent = 'Select an option for Question ' + (idx + 1) + ' first.';
              fb.className = 'quiz-feedback show no';
            }
            return;
          }
          answered++;
          const label = selected.closest('.quiz-opt');
          if (selected.value === correctVal) {
            correct++;
            if (label) label.classList.add('is-correct');
            if (fb) {
              fb.textContent = 'Correct: ' + okText;
              fb.className = 'quiz-feedback show ok';
            }
          } else {
            if (label) label.classList.add('is-wrong');
            const rightInput = qEl.querySelector('input[value="' + correctVal + '"]');
            if (rightInput && rightInput.closest('.quiz-opt')) {
              rightInput.closest('.quiz-opt').classList.add('is-correct');
            }
            if (fb) {
              fb.textContent = 'Not quite: ' + noText;
              fb.className = 'quiz-feedback show no';
            }
          }
        });

        if (scoreEl) {
          scoreEl.textContent = 'Score: ' + correct + ' / ' + questions.length + (correct === questions.length ? ' (Completed)' : '');
        }
        if (answered === questions.length && correct === questions.length && modId) {
          markCompleted(modId);
        }
      });
    }

    if (resetBtn) {
      resetBtn.addEventListener('click', function () {
        questions.forEach(function (qEl) {
          qEl.querySelectorAll('input[type="radio"]').forEach(function (r) { r.checked = false; });
          qEl.querySelectorAll('.quiz-opt').forEach(function (o) { o.classList.remove('is-correct', 'is-wrong'); });
          const fb = qEl.querySelector('.quiz-feedback');
          if (fb) { fb.className = 'quiz-feedback'; fb.textContent = ''; }
        });
        if (scoreEl) scoreEl.textContent = 'Not graded yet';
      });
    }
  });

  // ===== LIVE BROWSER PYTHON & SQLITE RUNNER (Lazy-loaded for instant page paint) =====
  const pyLabs = Array.from(document.querySelectorAll('[data-py-lab]'));
  if (pyLabs.length && window.CoursePyBridge) {
    function setAllBadges(text, ready) {
      document.querySelectorAll('[data-py-badge]').forEach(function (b) {
        b.textContent = text;
        if (ready) b.classList.add('ready'); else b.classList.remove('ready');
      });
    }

    setAllBadges('Python 3.12 + SQLite (Click Run)', true);

    window.CoursePyBridge.onReady(function () {
      setAllBadges('Python 3.12 + SQLite active', true);
    });
    window.CoursePyBridge.onFail(function () {
      setAllBadges('Offline preview mode', false);
    });

    pyLabs.forEach(function (box) {
      const editor = box.querySelector('.py-editor');
      const consoleEl = box.querySelector('.py-console');
      const runBtn = box.querySelector('[data-py-run]');
      const resetBtn = box.querySelector('[data-py-reset]');
      const starter = editor ? editor.value : '';
      const labKey = box.getAttribute('data-py-lab');

      function offlineFallback(code) {
        if (labKey === 'risk_register') {
          return [
            '[Offline preview — connect online for live CPython WASM]',
            '1. Supplier Invoice Portal | ALE: $168,000 | Control: $14,000 | ROSI: 800%',
            '2. POS Checkout Terminals  | ALE: $240,000 | Control: $28,000 | ROSI: 414%',
            '3. Online Customer Portal  | ALE: $135,000 | Control: $22,000 | ROSI: 299%',
            'Recommended within $45,000 budget: Fund #1 + #2 ($42,000 total; avoids $270,000/yr loss).'
          ].join('\n');
        }
        if (labKey === 'clinical_sql') {
          const safe = /USE_PARAMETERIZED_SQL\s*=\s*True/.test(code);
          return [
            '[Offline preview — connect online for live SQLite + CPython WASM]',
            'Regional Order Summary: East=$42,800 (2 orders), Midwest=$31,500 (2 orders)',
            safe
              ? 'Clinical Lookup (Parameterized + RBAC Masked View): 0 rows matched injection payload -> SAFE'
              : "Clinical Lookup (Vulnerable f-string): LEAKED ALL 4 RAW SSN ROWS -> [('Alice', '000-11-2841', ...), ...]"
          ].join('\n');
        }
        if (labKey === 'genai_guard') {
          return [
            '[Offline preview — connect online for live CPython WASM]',
            'Policy findings: [\'SSN redacted\', \'Email redacted\', \'Prompt-injection phrase blocked\']',
            'Sanitized prompt ready for enterprise zero-retention model.'
          ].join('\n');
        }
        return 'Preview executed.';
      }

      async function executeCode() {
        if (!editor || !consoleEl) return;
        const code = editor.value;
        consoleEl.classList.remove('err');

        if (window.CoursePyBridge.state === 'idle') {
          setAllBadges('Loading Python 3.12 WASM...', false);
          window.CoursePyBridge.boot();
        }
        if (window.CoursePyBridge.state === 'loading') {
          consoleEl.textContent = 'Starting Python 3.12 + SQLite runtime in your browser (takes a few seconds on first run)...';
          window.CoursePyBridge.onReady(function () { executeCode(); });
          window.CoursePyBridge.onFail(function () { consoleEl.textContent = offlineFallback(code); });
          return;
        }
        if (window.CoursePyBridge.state !== 'ready' || !window.CoursePyBridge.pyodide) {
          consoleEl.textContent = offlineFallback(code);
          return;
        }
        try {
          const py = window.CoursePyBridge.pyodide;
          py.globals.set('_student_code', code);
          const out = await py.runPythonAsync(
            'import io, contextlib\n' +
            '_buf = io.StringIO()\n' +
            'with contextlib.redirect_stdout(_buf):\n' +
            '    exec(_student_code, {})\n' +
            '_buf.getvalue()'
          );
          consoleEl.textContent = (out && out.trim()) ? out : '(Code ran cleanly with no printed output.)';
        } catch (err) {
          consoleEl.classList.add('err');
          consoleEl.textContent = String(err);
        }
      }

      if (runBtn) runBtn.addEventListener('click', executeCode);
      if (resetBtn && editor) {
        resetBtn.addEventListener('click', function () {
          editor.value = starter;
          if (consoleEl) {
            consoleEl.classList.remove('err');
            consoleEl.textContent = 'Starter code restored. Click "Run Python" to execute.';
          }
        });
      }
      if (editor) {
        editor.addEventListener('keydown', function (e) {
          if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
            e.preventDefault();
            executeCode();
          }
        });
      }
    });
  }

  // ===== ACTIVE TOC HIGHLIGHTING =====
  const tocLinks = Array.from(document.querySelectorAll('.rail-toc a[href^="#"]'));
  if (tocLinks.length && 'IntersectionObserver' in window) {
    const sections = tocLinks
      .map(function (a) { return document.querySelector(a.getAttribute('href')); })
      .filter(Boolean);
    const obs = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          tocLinks.forEach(function (l) { l.classList.remove('active'); });
          const active = tocLinks.find(function (l) { return l.getAttribute('href') === '#' + entry.target.id; });
          if (active) active.classList.add('active');
        }
      });
    }, { rootMargin: '-20% 0px -65% 0px' });
    sections.forEach(function (s) { obs.observe(s); });
  }
})();
