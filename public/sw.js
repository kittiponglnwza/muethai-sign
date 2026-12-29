/* SIGNLINK (MueThai Sign) Offline-First Service Worker */
const APP_CACHE = 'signlink-app-v1';
const MODEL_CACHE = 'signlink-models-v1';
const VALID_CACHES = new Set([APP_CACHE, MODEL_CACHE]);

const PRECACHE_CORE = [
  '/',
  '/index.html',
  '/manifest.webmanifest',
  '/icons/icon.svg',
  '/models/label_map_dual_52.json',
  '/models/muethai_2d_v1_meta.json',
  '/models/muethai_3d_v1_meta.json',
];

const MEDIAPIPE_CDN_HOSTS = new Set([
  'cdn.jsdelivr.net',
  'storage.googleapis.com',
]);

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches
      .open(APP_CACHE)
      .then((cache) => cache.addAll(PRECACHE_CORE))
      .catch(() => undefined)
      .then(() => self.skipWaiting()),
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys.map((key) => (VALID_CACHES.has(key) ? Promise.resolve(false) : caches.delete(key))),
        ),
      )
      .then(() => self.clients.claim()),
  );
});

function isHeavyModelOrMediaRequest(url) {
  const p = url.pathname;
  return (
    p.startsWith('/models/') ||
    p.startsWith('/videos/') ||
    p.startsWith('/signs/') ||
    p.endsWith('.wasm') ||
    p.endsWith('.onnx') ||
    p.endsWith('.task') ||
    (MEDIAPIPE_CDN_HOSTS.has(url.hostname) &&
      (p.includes('mediapipe') || p.endsWith('.wasm') || p.endsWith('.task') || p.endsWith('.js')))
  );
}

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;

  const url = new URL(req.url);

  // Never intercept serverless API calls or Chrome extensions
  if (url.pathname.startsWith('/api/') || (url.protocol !== 'http:' && url.protocol !== 'https:')) {
    return;
  }

  // Range requests (MP4 seeking) pass straight to network unless full fetch
  if (req.headers.has('range')) {
    return;
  }

  // Navigation / HTML: Network-first with offline cache fallback
  if (req.mode === 'navigate') {
    event.respondWith(
      fetch(req)
        .then((resp) => {
          if (resp && resp.ok && resp.type === 'basic') {
            const copy = resp.clone();
            void caches.open(APP_CACHE).then((c) => c.put(req, copy));
          }
          return resp;
        })
        .catch(() => caches.match(req).then((hit) => hit || caches.match('/index.html'))),
    );
    return;
  }

  // ONNX, WASM, MediaPipe .task, and static assets: Cache-first (populates offline cache automatically)
  if (isHeavyModelOrMediaRequest(url)) {
    event.respondWith(
      caches.open(MODEL_CACHE).then((cache) =>
        cache.match(req).then((cached) => {
          if (cached) return cached;
          return fetch(req).then((resp) => {
            if (resp && (resp.ok || resp.type === 'opaque')) {
              void cache.put(req, resp.clone());
            }
            return resp;
          });
        }),
      ),
    );
    return;
  }

  // Same-origin JS/CSS/icons: Stale-While-Revalidate
  if (url.origin === self.location.origin) {
    event.respondWith(
      caches.open(APP_CACHE).then((cache) =>
        cache.match(req).then((cached) => {
          const networkFetch = fetch(req)
            .then((resp) => {
              if (resp && resp.ok && resp.type === 'basic') {
                void cache.put(req, resp.clone());
              }
              return resp;
            })
            .catch(() => cached);
          return cached || networkFetch;
        }),
      ),
    );
  }
});
