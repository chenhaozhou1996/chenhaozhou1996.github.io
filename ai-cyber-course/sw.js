const CACHE = 'cyberai-studio-v2';
const ASSETS = [
  './index.html',
  './css/studio.css',
  './js/py_bridge.js',
  './js/guardian_presets.js',
  './js/sim_factory_cyber.js',
  './js/pyodide_live_lab.js',
  './js/prompt_arena.js',
  './js/federated_sim.js'
];
self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(ASSETS)).catch(() => {}));
  self.skipWaiting();
});
self.addEventListener('fetch', (e) => {
  if (e.request.method !== 'GET') return;
  e.respondWith(fetch(e.request).catch(() => caches.match(e.request)));
});
