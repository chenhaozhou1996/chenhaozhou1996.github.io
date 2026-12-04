/* Shared CPython WebAssembly bridge (Pyodide) for live browser labs.
   Boots only on pages that contain a [data-py-lab] widget. */
window.CoursePyBridge = (function () {
  'use strict';
  const SRC = 'https://cdn.jsdelivr.net/pyodide/v0.26.4/full/pyodide.js';
  let py = null;
  let state = 'idle';
  const readyCbs = [];
  const failCbs = [];

  function fail(err) {
    if (state === 'ready') return;
    state = 'failed';
    failCbs.splice(0).forEach(function (fn) { try { fn(err); } catch (e) { console.error(e); } });
  }

  function boot() {
    if (state !== 'idle') return;
    state = 'loading';
    const s = document.createElement('script');
    s.src = SRC;
    s.async = true;
    s.onload = function () {
      if (typeof window.loadPyodide !== 'function') {
        fail(new Error('loadPyodide unavailable'));
        return;
      }
      window.loadPyodide()
        .then(function (p) {
          py = p;
          return p.loadPackage(['sqlite3']).catch(function () {});
        })
        .then(function () {
          state = 'ready';
          readyCbs.splice(0).forEach(function (fn) { try { fn(py); } catch (e) { console.error(e); } });
        })
        .catch(fail);
    };
    s.onerror = function () { fail(new Error('Pyodide CDN unreachable')); };
    document.head.appendChild(s);
  }

  return {
    get state() { return state; },
    get pyodide() { return py; },
    onReady: function (fn) { if (state === 'ready') fn(py); else readyCbs.push(fn); },
    onFail: function (fn) { if (state === 'failed') fn(); else failCbs.push(fn); },
    boot: boot
  };
})();
