/* Shared CPython runtime (Pyodide / WebAssembly) for the whole Studio.
   Downloaded once; Tab 1 (Guardian Agent brain) and Tab 2 (Python & SQL lab) both use it. */
window.StudioPyBridge = (function () {
  'use strict';
  const SRC = 'https://cdn.jsdelivr.net/pyodide/v0.26.4/full/pyodide.js';
  let py = null;
  let state = 'loading';
  const readyCbs = [];
  const failCbs = [];

  function fail(err) {
    if (state === 'ready') return;
    state = 'failed';
    failCbs.splice(0).forEach(function (fn) { try { fn(err); } catch (e) { console.error(e); } });
  }

  function boot() {
    const s = document.createElement('script');
    s.src = SRC;
    s.async = true;
    s.onload = function () {
      window.loadPyodide()
        .then(function (p) {
          py = p;
          return p.loadPackage(['sqlite3']).catch(function () { /* sqlite3 optional for Tab 1 */ });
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
window.StudioPyBridge.boot();
