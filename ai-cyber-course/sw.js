const CACHE = 'intro-cyber-course-v3';
const ASSETS = [
  './index.html',
  './css/studio.css',
  './js/py_bridge.js',
  './js/intro_cyber_labs.js'
];
self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(ASSETS)).catch(() => {}));
  self.skipWaiting();
});
self.addEventListener('fetch', (e) => {
  if (e.request.method !== 'GET') return;
  e.respondWith(fetch(e.request).catch(() => caches.match(e.request)));
});
