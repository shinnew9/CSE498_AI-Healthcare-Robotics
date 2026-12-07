/* teleROM service worker.
 *
 * What it is for: making the installed app open and work with no network. The
 * page already loads its pose library and its 9 MB model from ./vendor, so the
 * only thing standing between it and a phone in a room with no signal is the
 * browser having to fetch those files again. This keeps them.
 *
 * Two strategies, on purpose:
 *
 *   - The page itself is NETWORK FIRST. It is edited often, and a cached
 *     index.html that outlives its edits is the classic service-worker injury:
 *     you change the app, reload, and nothing happens. Online, the network wins
 *     and the fresh copy is kept; offline, the kept copy is served.
 *
 *   - Everything else same-origin is CACHE FIRST. The vendored library, the
 *     WASM and the model never change under a given version, and the model is
 *     9 MB: fetching it twice is the whole problem this exists to solve.
 *
 * Bump CACHE whenever the shell changes. The old cache is deleted on activate,
 * so a stale version cannot survive a deploy.
 */
const CACHE = "telerom-v34";

/* The shell: enough to open the app offline. The model and the sample clips are
   deliberately NOT here -- precaching 9 MB on first visit would make the first
   visit feel broken. They land in the cache the first time they are actually
   used, which for the model is the first measurement. */
const SHELL = [
  "./",
  "./index.html",
  "./manifest.webmanifest",
  "./icon-192.png",
  "./icon-512.png",
  "./icon-maskable-512.png",
  "./apple-touch-icon.png"
];

self.addEventListener("install", event => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE);
    // One miss must not fail the whole install, or a single 404 leaves the app
    // with no worker at all.
    await Promise.all(SHELL.map(u => cache.add(u).catch(() => {})));
    self.skipWaiting();
  })());
});

self.addEventListener("activate", event => {
  event.waitUntil((async () => {
    for(const k of await caches.keys()) if(k !== CACHE) await caches.delete(k);
    await self.clients.claim();
  })());
});

self.addEventListener("message", ev => {
  if(ev.data === "skipWaiting") self.skipWaiting();
});

self.addEventListener("fetch", event => {
  const req = event.request;
  if(req.method !== "GET") return;

  const url = new URL(req.url);
  if(url.origin !== self.location.origin) return;   // CDN fallbacks go straight out
  // The middle server's answers (records, health) change all the time; never cache them.
  if(url.pathname.includes("/api/") || url.pathname.endsWith("/ws")) return;

  // Range requests are how a browser seeks inside a video. A cached whole-file
  // response does not satisfy one, so these are left to the network entirely.
  if(req.headers.has("range")) return;

  const isPage = req.mode === "navigate" ||
                 url.pathname.endsWith("/") ||
                 url.pathname.endsWith("/index.html");

  if(isPage){
    event.respondWith((async () => {
      try{
        const fresh = await fetch(req);
        const cache = await caches.open(CACHE);
        cache.put("./index.html", fresh.clone());
        return fresh;
      }catch(e){
        const cache = await caches.open(CACHE);
        return (await cache.match("./index.html")) ||
               (await cache.match("./")) ||
               new Response("Offline, and this app was never opened online.",
                 { status: 503, headers: { "Content-Type": "text/plain" } });
      }
    })());
    return;
  }

  event.respondWith((async () => {
    const cache = await caches.open(CACHE);
    const hit = await cache.match(req);
    if(hit) return hit;
    try{
      const fresh = await fetch(req);
      // Only keep what came back whole. A 206 or an opaque error page in the
      // cache is worse than no cache at all.
      if(fresh && fresh.status === 200 && fresh.type === "basic") cache.put(req, fresh.clone());
      return fresh;
    }catch(e){
      return new Response("", { status: 504, statusText: "offline" });
    }
  })());
});
