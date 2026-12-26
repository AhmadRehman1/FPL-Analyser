// App-shell service worker: caches the static PWA shell (HTML/CSS/JS/fonts/icons/manifest) for
// installability and offline load, but never touches data/ -- the pages fetch that themselves with
// cache: "no-store", and it must always hit the network for fresh gameweek data. Bumping CACHE_NAME
// is the only thing needed to invalidate old shells on a deploy. index.html keeps its own offline
// copy of the feeds in another cache, "fq-feeds", which updates here must leave alone.
//
// App gap 1: also handles real Web Push -- `push` renders the deadline/injury alert the
// scheduled pipeline sent via scripts/push_notify.py; `notificationclick` opens the app.
const CACHE_NAME = "fq-shell-v12";
const SHELL_URLS = [
  "./",
  "./index.html",
  "./landing.html",
  "./track-record.html",
  "./manifest.json",
  "./assets/ui.css?v=bd0bd458",
  "./assets/ui.js?v=fbb964d4",
  "./assets/fonts/archivo.woff2",
  "./assets/fonts/archivo-ext.woff2",
  "./icons/icon-192.png",
  "./icons/icon-512.png",
  "./icons/icon-512-maskable.png",
  "./icons/apple-touch-icon.png",
  "./planner/rules.js",
  "./planner/model.js",
  "./planner/fixtures.js",
  "./planner/solver.js",
  "./planner/storage.js",
];

// Cloudflare 307-redirects /index.html -> / and /landing.html -> /landing. A redirected
// response served to a page navigation is a network error in Chrome/Safari, so every link to
// a *.html page would break once this worker is installed. Store a plain copy instead.
async function unredirected(response) {
  if (!response.redirected) return response;
  const body = await response.blob();
  return new Response(body, { status: response.status, statusText: response.statusText, headers: response.headers });
}

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME)
      .then((cache) => Promise.all(SHELL_URLS.map(async (url) => {
        const response = await fetch(url, { cache: "no-cache" });
        if (!response.ok) throw new Error(`precache failed: ${url} ${response.status}`);
        await cache.put(url, await unredirected(response));
      })))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys()
      .then((names) => Promise.all(names.filter((n) => n.startsWith("fq-shell-") && n !== CACHE_NAME).map((n) => caches.delete(n))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);
  // Only same-origin GETs for the app shell. Data passes straight through: it lives on another origin
  // in production, and next to the app in local and staging copies.
  if (event.request.method !== "GET" || url.origin !== self.location.origin || url.pathname.includes("/data/")) return;

  event.respondWith(
    caches.match(event.request).then((cached) => {
      const network = fetch(event.request)
        .then((response) => {
          if (response.ok) {
            const copy = response.clone();
            unredirected(copy).then((clean) => caches.open(CACHE_NAME).then((cache) => cache.put(event.request, clean)));
          }
          return response;
        })
        .catch(() => cached);
      return cached || network;
    })
  );
});

// ---- Web Push (app gap 1) --------------------------------------------------
// The payload is the JSON scripts/push_alerts.build_push_payload() produced, sent by
// scripts/push_notify.py. Defensive: a malformed / bodyless push still shows something rather
// than the browser's own "This site has been updated in the background" fallback.
self.addEventListener("push", (event) => {
  let data = {};
  try { data = event.data ? event.data.json() : {}; } catch (e) { data = { body: event.data && event.data.text() }; }
  const title = data.title || "FPL Quant";
  const options = {
    body: data.body || "You have a new deadline alert.",
    tag: data.tag || "fpl-quant-deadline",
    renotify: true,
    icon: "./icons/icon-192.png",
    badge: "./icons/icon-192.png",
    data: { url: data.url || "./" },
  };
  event.waitUntil(self.registration.showNotification(title, options));
});

self.addEventListener("notificationclick", (event) => {
  event.notification.close();
  const target = (event.notification.data && event.notification.data.url) || "./";
  event.waitUntil(
    self.clients.matchAll({ type: "window", includeUncontrolled: true }).then((clients) => {
      for (const c of clients) {
        if ("focus" in c) { c.focus(); if ("navigate" in c) c.navigate(target); return; }
      }
      return self.clients.openWindow(target);
    })
  );
});
