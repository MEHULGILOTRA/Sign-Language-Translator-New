/**
 * Sign Language Translator — Service Worker (PWA)
 *
 * Strategy:
 *  - Static assets (CSS, JS, fonts): Cache-first with network fallback
 *  - API calls (/predict, /ws/*, /export/*): Network-only (never cache)
 *  - HTML pages: Network-first with cache fallback for offline shell
 */

'use strict';

const CACHE_NAME = 'slt-v3';
const OFFLINE_SHELL = '/';

// Assets to pre-cache on install
const PRECACHE_ASSETS = [
  '/',
  '/static/css/style.css',
  '/static/js/app.js',
  '/static/manifest.json',
];

// Patterns that should NEVER be cached (API, WebSocket, streaming)
const NETWORK_ONLY_PATTERNS = [
  /\/ws\//,
  /\/predict$/,
  /\/train/,
  /\/dataset/,
  /\/export\//,
  /\/batch\//,
  /\/metrics$/,
  /\/history/,
  /\/signs\//,
  /\/health$/,
  /\/model\/info$/,
];

// ── Install ───────────────────────────────────────────────────────────────────
self.addEventListener('install', event => {
  event.waitUntil(
    caches.open(CACHE_NAME).then(cache => {
      console.log('[SW] Pre-caching shell assets');
      return cache.addAll(PRECACHE_ASSETS).catch(err => {
        console.warn('[SW] Pre-cache partial failure (expected in dev):', err);
      });
    })
  );
  self.skipWaiting();
});

// ── Activate ──────────────────────────────────────────────────────────────────
self.addEventListener('activate', event => {
  event.waitUntil(
    caches.keys().then(keys =>
      Promise.all(
        keys.filter(k => k !== CACHE_NAME).map(k => {
          console.log('[SW] Deleting old cache:', k);
          return caches.delete(k);
        })
      )
    )
  );
  self.clients.claim();
});

// ── Fetch ─────────────────────────────────────────────────────────────────────
self.addEventListener('fetch', event => {
  const { request } = event;
  const url = new URL(request.url);

  // Skip non-GET and cross-origin requests
  if (request.method !== 'GET' || url.origin !== self.location.origin) return;

  // Network-only for API and WebSocket routes
  if (NETWORK_ONLY_PATTERNS.some(p => p.test(url.pathname))) return;

  // Static assets: cache-first
  if (url.pathname.startsWith('/static/')) {
    event.respondWith(cacheFirst(request));
    return;
  }

  // HTML / root: network-first with offline fallback
  event.respondWith(networkFirstWithFallback(request));
});

// ── Strategies ────────────────────────────────────────────────────────────────

async function cacheFirst(request) {
  const cached = await caches.match(request);
  if (cached) return cached;

  try {
    const response = await fetch(request);
    if (response.ok) {
      const cache = await caches.open(CACHE_NAME);
      cache.put(request, response.clone());
    }
    return response;
  } catch (_) {
    return new Response('Offline — asset not cached.', { status: 503 });
  }
}

async function networkFirstWithFallback(request) {
  try {
    const response = await fetch(request);
    if (response.ok) {
      const cache = await caches.open(CACHE_NAME);
      cache.put(request, response.clone());
    }
    return response;
  } catch (_) {
    const cached = await caches.match(request) || await caches.match(OFFLINE_SHELL);
    return cached || new Response('<h1>Offline</h1><p>Please reconnect to use the Sign Language Translator.</p>', {
      status: 503,
      headers: { 'Content-Type': 'text/html' },
    });
  }
}
