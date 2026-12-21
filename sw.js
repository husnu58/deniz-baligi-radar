// Deniz Balığı Radar — çevrimdışı destek
// Uygulama dosyaları önbellekten, hava/deniz verisi önce ağdan (ağ yoksa son kayıtlı veri).
const CACHE = 'dbr-v1';
const SHELL = ['./', 'index.html', 'manifest.json', 'icon.svg',
  'https://unpkg.com/leaflet@1.9.4/dist/leaflet.css', 'https://unpkg.com/leaflet@1.9.4/dist/leaflet.js'];

self.addEventListener('install', e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', e => {
  e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim()));
});
self.addEventListener('fetch', e => {
  const url = new URL(e.request.url);
  if (e.request.method !== 'GET') return;
  const isData = /open-meteo\.com|rainviewer\.com/.test(url.hostname);
  const isTile = /tile\.openstreetmap|arcgisonline|tilecache\.rainviewer/.test(url.hostname);
  if (isTile) return; // harita döşemeleri önbelleğe alınmaz
  if (isData || url.pathname.endsWith('/') || url.pathname.endsWith('index.html')) {
    e.respondWith(fetch(e.request).then(r => { const cp = r.clone(); caches.open(CACHE).then(c => c.put(e.request, cp)); return r; })
      .catch(() => caches.match(e.request)));
  } else {
    e.respondWith(caches.match(e.request).then(m => m || fetch(e.request)));
  }
});
