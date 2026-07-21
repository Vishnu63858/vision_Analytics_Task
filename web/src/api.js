// Frontend API client. In production the React build is served by FastAPI on the
// same origin, so calls are relative. In dev, Vite proxies /api -> backend.
// Deep frontend logging: every API call is logged to the browser console with a
// [API] tag so you can debug from DevTools while the app runs.

const log = (...a) => console.log('%c[API]', 'color:#4f8cff;font-weight:bold', ...a);
const err = (...a) => console.error('%c[API]', 'color:#ec5b54;font-weight:bold', ...a);

async function req(path, opts = {}) {
  const t0 = performance.now();
  log('→', opts.method || 'GET', path);
  try {
    const r = await fetch(path, opts);
    const ms = (performance.now() - t0).toFixed(0);
    if (!r.ok) { err('✗', path, r.status, `${ms}ms`); throw new Error(`${r.status} ${path}`); }
    const data = r.headers.get('content-type')?.includes('json') ? await r.json() : await r.text();
    log('✓', path, `${ms}ms`, data);
    return data;
  } catch (e) { err('exception', path, e.message); throw e; }
}

export const api = {
  violations: (status) => req('/api/violations' + (status ? `?status=${status}` : '')),
  stats: () => req('/api/stats'),
  jobs: () => req('/api/jobs'),
  config: () => req('/api/config'),
  approve: (id, reviewer, note) => {
    const fd = new FormData(); fd.append('reviewer', reviewer); fd.append('note', note);
    return req(`/api/violations/${id}/approve`, { method: 'POST', body: fd });
  },
  reject: (id, reviewer, note) => {
    const fd = new FormData(); fd.append('reviewer', reviewer); fd.append('note', note);
    return req(`/api/violations/${id}/reject`, { method: 'POST', body: fd });
  },
  upload: (file) => {
    const fd = new FormData(); fd.append('video', file);
    return req('/api/upload', { method: 'POST', body: fd });
  },
};

export const fileName = (p) => (p ? p.split('/').pop() : null);

// Build a browser-safe evidence URL. The backend now sends `evidence_*_url`
// already percent-encoded; this is a fallback for any raw path we must encode
// ourselves. encodeURIComponent is essential — filenames contain spaces,
// apostrophes and '#' (the '#' was being read as a URL fragment → 404).
export const evidenceUrl = (p) => {
  const n = fileName(p);
  return n ? '/evidence/' + encodeURIComponent(n) : null;
};

// Deep media logging: surfaces broken images/clips in the browser console with a
// [MEDIA] tag so you can debug "video not visible" straight from DevTools (F12).
export const mediaLog = (...a) =>
  console.log('%c[MEDIA]', 'color:#7c5cff;font-weight:bold', ...a);
export const mediaErr = (url) =>
  console.error('%c[MEDIA]', 'color:#ec5b54;font-weight:bold', '✗ failed to load', url);
