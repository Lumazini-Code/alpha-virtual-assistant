/* Alpha AI — service worker do shell PWA.
   HTML: network-first (uma atualização do index.html chega sempre; o cache é
   só o fallback offline). Assets: cache-first. API/SSE: network-only. */
const CACHE = 'ava-shell-v3';
const SHELL = [
  '/',
  '/index.html',
  '/favicon.ico',
  '/assets/alpha-icon.svg',
  '/assets/icon-192.png',
  '/assets/icon-512.png',
  '/assets/vis-network.min.js',
  '/assets/three.min.js',
  '/assets/three-OrbitControls.js',
  '/assets/three-GLTFLoader.js',
  '/assets/three-STLLoader.js',
  '/assets/three-OBJLoader.js',
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE).then((cache) => cache.addAll(SHELL)).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

const API_PREFIXES = ['/orch', '/memory', '/mcpapi', '/graph/events', '/preview', '/device', '/pair', '/devices'];

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  if (API_PREFIXES.some((p) => url.pathname === p || url.pathname.startsWith(p + '/'))) {
    return; // network-only: nunca cacheia API/SSE
  }

  const isHtml = req.mode === 'navigate' || url.pathname === '/' || url.pathname === '/index.html';
  if (isHtml) {
    // network-first: o HTML novo sempre chega; offline cai no cache.
    event.respondWith(
      fetch(req)
        .then((resp) => {
          if (resp && resp.ok) {
            const copy = resp.clone();
            caches.open(CACHE).then((cache) => cache.put(req, copy)).catch(() => {});
          }
          return resp;
        })
        .catch(() => caches.match(req).then((c) => c || caches.match('/index.html')))
    );
    return;
  }

  event.respondWith(
    caches.match(req).then((cached) => {
      if (cached) return cached;
      return fetch(req)
        .then((resp) => {
          if (resp && resp.ok && resp.type === 'basic') {
            const copy = resp.clone();
            caches.open(CACHE).then((cache) => cache.put(req, copy)).catch(() => {});
          }
          return resp;
        })
        .catch(() => caches.match('/index.html'));
    })
  );
});
