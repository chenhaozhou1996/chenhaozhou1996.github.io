const CACHE = 'biz-cyber-course-v5';
const ASSETS = [
  './index.html',
  './m01.html',
  './m02.html',
  './m03.html',
  './m04.html',
  './m05.html',
  './m06.html',
  './m07.html',
  './m08.html',
  './assurance.html',
  './css/course.css',
  './js/py_bridge.js',
  './js/course-core.js',
  './js/course-labs.js'
];
self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(ASSETS)).catch(() => {}));
  self.skipWaiting();
});
self.addEventListener('fetch', (e) => {
  if (e.request.method !== 'GET') return;
  e.respondWith(fetch(e.request).catch(() => caches.match(e.request)));
});
