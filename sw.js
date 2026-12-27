const CACHE_NAME = "1game-star-merge-v3";
const PRECACHE_ASSETS = [
  "./",
  "./index.html",
  "./styles.css?v=2",
  "./ai-engine.js?v=2",
  "./ai-weights.json?v=2",
  "./game.js?v=2",
  "./manifest.json",
  "./icon-192.png",
  "./icon-512.png",
  "./icon-maskable-512.png",
  "./apple-touch-icon.png",
  "./icon.ico"
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(PRECACHE_ASSETS))
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(
        keys
          .filter((key) => key !== CACHE_NAME)
          .map((key) => caches.delete(key))
      )
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET") return;

  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;

  const isCodeAsset = /\.(html|css|js|json)$/i.test(url.pathname);
  if (request.mode === "navigate" || isCodeAsset) {
    event.respondWith(
      fetch(request)
        .then((response) => {
          if (response && response.status === 200 && response.type === "basic") {
            const clone = response.clone();
            const key = request.mode === "navigate" ? "./index.html" : request;
            caches.open(CACHE_NAME).then((cache) => cache.put(key, clone));
          }
          return response;
        })
        .catch(() => caches.match(request.mode === "navigate" ? "./index.html" : request))
    );
    return;
  }

  event.respondWith(
    caches.match(request).then((cached) => {
      if (cached) return cached;
      return fetch(request).then((response) => {
        if (!response || response.status !== 200 || response.type !== "basic") {
          return response;
        }
        const clone = response.clone();
        caches.open(CACHE_NAME).then((cache) => cache.put(request, clone));
        return response;
      });
    })
  );
});
