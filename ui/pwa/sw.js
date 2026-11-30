/* Spasht service worker.
 * Saves only the app's static files. Pages, API calls, recordings and results are never stored:
 * voice data must not outlive the conversion. Converting needs the Spasht server running.
 */
const VERSION = "spasht-v1";
const SHELL = ["/offline.html", "/icons/icon-192.png", "/icons/icon-512.png"];
const STATIC = ["/assets/", "/static/", "/icons/"];

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(VERSION).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k.startsWith("spasht-") && k !== VERSION).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const { request } = event;
  const url = new URL(request.url);
  if (request.method !== "GET" || url.origin !== self.location.origin || request.headers.has("range")) return;

  if (request.mode === "navigate") {
    event.respondWith(fetch(request).catch(() => caches.match("/offline.html")));
    return;
  }

  if (STATIC.some((prefix) => url.pathname.startsWith(prefix))) {
    event.respondWith(
      caches.open(VERSION).then(async (cache) => {
        const saved = await cache.match(request);
        if (saved) return saved;
        const response = await fetch(request);
        if (response.ok && response.type === "basic") event.waitUntil(cache.put(request, response.clone()));
        return response;
      })
    );
  }
});
