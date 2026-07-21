import { useEffect, useState, useCallback, useRef } from 'react';
import { api, evidenceUrl, mediaErr, mediaLog } from './api';

const ui = (...a) => console.log('%c[UI]', 'color:#2563eb;font-weight:bold', ...a);
const ACCIDENT = ['SUDDEN_STOP', 'STALLED_VEHICLE', 'POSSIBLE_COLLISION'];
const isAccident = (t) => ACCIDENT.includes(t) || /COLLISION|ACCIDENT|CRASH/i.test(t || '');
const pretty = (s) => (s || '').replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
const clipOf = (v) => v.evidence_clip_url || evidenceUrl(v.evidence_clip);
const imgOf = (v) => v.evidence_image_url || evidenceUrl(v.evidence_image);
const conf = (v) => (v.vlm_confidence ?? v.plate_conf ?? 0);
const rupee = (n) => (n == null ? '—' : 'Rs. ' + Number(n).toLocaleString('en-IN') + '/-');
function ago(iso) {
  if (!iso) return '';
  const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  if (s < 60) return `${Math.round(s)}s ago`;
  if (s < 3600) return `${Math.round(s / 60)}m ago`;
  if (s < 86400) return `${Math.round(s / 3600)}h ago`;
  return `${Math.round(s / 86400)}d ago`;
}
function timeOf(iso) { try { return new Date(iso).toLocaleTimeString('en-GB'); } catch { return ''; } }

const I = {
  overview: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/></svg>,
  feed: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9"><rect x="2" y="6" width="14" height="12" rx="2"/><path d="m16 10 6-3v10l-6-3z"/></svg>,
  violations: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9"><path d="M12 3 2 20h20z"/><path d="M12 9v5M12 17h.01"/></svg>,
  analytics: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9"><path d="M4 20V10M10 20V4M16 20v-8M22 20H2"/></svg>,
  video: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="m10 9 5 3-5 3z"/></svg>,
  settings: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9"><circle cx="12" cy="12" r="3"/><path d="M19 12a7 7 0 0 0-.1-1l2-1.5-2-3.5-2.4 1a7 7 0 0 0-1.7-1l-.3-2.5h-4l-.3 2.5a7 7 0 0 0-1.7 1l-2.4-1-2 3.5L4.1 11a7 7 0 0 0 0 2l-2 1.5 2 3.5 2.4-1a7 7 0 0 0 1.7 1l.3 2.5h4l.3-2.5a7 7 0 0 0 1.7-1l2.4 1 2-3.5-2-1.5c.1-.3.1-.7.1-1z"/></svg>,
  eye: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9"><path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7z"/><circle cx="12" cy="12" r="3"/></svg>,
  search: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><circle cx="11" cy="11" r="7"/><path d="m20 20-3-3"/></svg>,
  bell: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8"><path d="M18 8a6 6 0 1 0-12 0c0 7-3 8-3 8h18s-3-1-3-8M13.7 21a2 2 0 0 1-3.4 0"/></svg>,
  contrast: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8"><circle cx="12" cy="12" r="9"/><path d="M12 3v18" /><path d="M12 3a9 9 0 0 1 0 18z" fill="currentColor" stroke="none"/></svg>,
  logout: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8"><path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4M16 17l5-5-5-5M21 12H9"/></svg>,
  cam: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7"><path d="M3 7h4l2-2h6l2 2h4v12H3z"/><circle cx="12" cy="13" r="3.5"/></svg>,
  gauge: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8"><path d="M12 13a2 2 0 1 0 2 2"/><path d="M12 13 8 9"/><path d="M4 18a9 9 0 1 1 16 0"/></svg>,
  receipt: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8"><path d="M5 3h14v18l-3-2-2 2-2-2-2 2-2-2-3 2z"/><path d="M8 8h8M8 12h6"/></svg>,
  cloud: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6"><path d="M7 18a4 4 0 0 1-1-7.9A5.5 5.5 0 0 1 17 8a4.5 4.5 0 0 1 .5 9H7z"/><path d="M12 12v6M9.5 14.5 12 12l2.5 2.5"/></svg>,
  plus: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M12 5v14M5 12h14"/></svg>,
  download: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8"><path d="M12 3v12M8 11l4 4 4-4M4 21h16"/></svg>,
  filter: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8"><path d="M3 5h18l-7 8v6l-4-2v-4z"/></svg>,
  x: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M6 6l12 12M18 6 6 18"/></svg>,
  check: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="m5 12 4 4 10-11"/></svg>,
  arrow: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M5 12h14M13 6l6 6-6 6"/></svg>,
  sparkle: <svg viewBox="0 0 24 24" fill="currentColor"><path d="M12 2l1.6 5.4L19 9l-5.4 1.6L12 16l-1.6-5.4L5 9l5.4-1.6z"/></svg>,
  clock: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>,
  flame: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7"><path d="M12 3c1 4-2 5-2 8a2 2 0 0 0 4 0c2 2 3 3 3 6a5 5 0 0 1-10 0c0-4 5-6 5-14z"/></svg>,
  archive: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7"><rect x="3" y="4" width="18" height="4" rx="1"/><path d="M5 8v11h14V8M10 12h4"/></svg>,
  info: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8"><circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/></svg>,
  film: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 9h18M8 4v16M16 4v16"/></svg>,
};

function Plate({ text }) { return text ? <span className="plate">{text}</span> : <span className="plate unread">UNREADABLE</span>; }
function Media({ v, cls, imgOnly }) {
  const clip = clipOf(v), img = imgOf(v);
  const [cb, setCb] = useState(false), [ib, setIb] = useState(false);
  const showClip = !imgOnly && clip && !cb;
  const showImg = (imgOnly || !showClip) && img && !ib;
  if (showClip) return <video className={cls} src={clip} poster={img || undefined} controls muted playsInline preload="metadata"
    onLoadedData={() => mediaLog('✓ clip', clip)} onError={() => { mediaErr(clip); setCb(true); }} />;
  if (showImg) return <img className={cls} src={img} alt="evidence" onError={() => { mediaErr(img); setIb(true); }} />;
  return null;
}

/* ── charts ─────────────────────────────────────────────────────────────── */
const PAL = ['#2563eb', '#ef4444', '#e8930c', '#17a34a', '#7c5cff', '#0ea5b7'];
function Donut({ data }) {
  const total = data.reduce((s, d) => s + d.value, 0) || 1;
  let acc = 0; const R = 62, C = 2 * Math.PI * R;
  return (
    <div className="donut-wrap">
      <svg width="150" height="150" viewBox="0 0 150 150">
        <circle cx="75" cy="75" r={R} fill="none" stroke="var(--card-3)" strokeWidth="18" />
        {data.map((d, i) => {
          const frac = d.value / total, dash = frac * C, off = acc * C; acc += frac;
          return <circle key={i} cx="75" cy="75" r={R} fill="none" stroke={PAL[i % PAL.length]} strokeWidth="18"
            strokeDasharray={`${dash} ${C - dash}`} strokeDashoffset={-off} transform="rotate(-90 75 75)" strokeLinecap="butt" />;
        })}
        <text x="75" y="72" textAnchor="middle" fontFamily="var(--disp)" fontWeight="800" fontSize="26" fill="var(--text)">{total}</text>
        <text x="75" y="90" textAnchor="middle" fontSize="10" fill="var(--faint)" letterSpacing="1">TOTAL</text>
      </svg>
      <div className="donut-legend">
        {data.map((d, i) => (
          <div className="li" key={i}><span className="sw" style={{ background: PAL[i % PAL.length] }} />{pretty(d.name)}<span className="cnt">{d.value}</span></div>
        ))}
        {!data.length && <div style={{ color: 'var(--faint)' }}>No data yet.</div>}
      </div>
    </div>
  );
}
function AreaChart({ points }) {
  const W = 620, H = 190, max = Math.max(1, ...points);
  const step = W / Math.max(1, points.length - 1);
  const pts = points.map((p, i) => [i * step, H - (p / max) * (H - 24) - 8]);
  const line = pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(' ');
  const area = `${line} L${W} ${H} L0 ${H} Z`;
  return (
    <svg width="100%" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" style={{ display: 'block' }}>
      <defs><linearGradient id="ag" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#2563eb" stopOpacity=".28" /><stop offset="1" stopColor="#2563eb" stopOpacity="0" /></linearGradient></defs>
      <path d={area} fill="url(#ag)" />
      <path d={line} fill="none" stroke="#2563eb" strokeWidth="3" strokeLinejoin="round" strokeLinecap="round" />
    </svg>
  );
}

/* ── shell ──────────────────────────────────────────────────────────────── */
const NAV = [
  { id: 'overview', label: 'Overview', icon: I.overview },
  { id: 'feed', label: 'Live Feed', icon: I.feed },
  { id: 'violations', label: 'Violations', icon: I.violations },
  { id: 'analytics', label: 'Analytics', icon: I.analytics },
  { id: 'video', label: 'Video Analysis', icon: I.video },
  { id: 'settings', label: 'Settings', icon: I.settings },
];
const HEAD = {
  overview: ['System Overview', 'Real-time AI-driven analysis from all active nodes.'],
  feed: ['Live Feed', 'AI-overlaid monitoring of the most recent evidence stream.'],
  violations: ['Violations', 'Review, inspect and action detected incidents.'],
  analytics: ['Analytics & Insights', 'Comprehensive AI-driven data analysis.'],
  video: ['Video Analysis', 'Upload raw footage for automated AI violation detection.'],
  settings: ['Settings', 'System configuration.'],
};

function Sidebar({ tab, setTab, pending }) {
  return (
    <aside className="sidebar">
      <div className="brand-block">
        <div className="brand-wm">vision<span>Analytics</span></div>
        <div className="brand-sub">Enforcement Operations</div>
        <div className="sys-live"><span className="dot" /> System Live</div>
      </div>
      <nav className="nav">
        {NAV.map((n) => (
          <div key={n.id} className={`navlink ${tab === n.id ? 'active' : ''}`} onClick={() => setTab(n.id)}>
            {n.icon}<span>{n.label}</span>
            {n.id === 'violations' && pending ? <span className="tag">{pending}</span> : null}
          </div>
        ))}
      </nav>
      <div className="side-foot">
        <div className="user-card">
          <div className="avatar">AR</div>
          <div><div className="un">Alex Rivera</div><div className="ur">Admin Access</div></div>
          <div className="logout" title="Sign out">{I.logout}</div>
        </div>
      </div>
    </aside>
  );
}
function TopBar({ tab, query, setQuery, toggleTheme, total }) {
  const [title, sub] = HEAD[tab];
  return (
    <div className="topbar">
      <div className="th"><h1 className="page-title">{title}</h1><p className="page-sub">{sub}</p></div>
      <div className="topbar-right">
        <div className="search">{I.search}<input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search analytics…" /></div>
        <div className="icon-btn" title="Notifications">{I.bell}<span className="dot" /></div>
        <div className="icon-btn" title="Toggle theme" onClick={toggleTheme}>{I.contrast}</div>
        <div className="live-pill"><span className="pulse" /> Live · {(total || 0).toLocaleString()} detections</div>
      </div>
    </div>
  );
}

/* ── Overview ───────────────────────────────────────────────────────────── */
function Stat({ tone, icon, label, value, delta }) {
  return (
    <div className="stat rise">
      <div className={`ico i-${tone}`}>{icon}</div>
      <div className="lbl">{label}</div>
      <div className="val">{value}</div>
      <div className="delta">{delta}</div>
    </div>
  );
}
function Overview({ stats, all, go }) {
  if (!stats) return <div className="empty"><span className="spin" /> loading…</div>;
  const total = stats.total || 0;
  const approved = stats.by_status?.COMPLAINT_RAISED || 0;
  const rejected = stats.by_status?.REJECTED || 0;
  // System-health metrics computed live from real data
  const rows = all || [];
  const denom = rows.length || 1;
  const aiPct = Math.round(rows.filter((v) => v.narration || v.vlm_type).length / denom * 100);
  const platePct = Math.round(rows.filter((v) => v.plate_text && String(v.plate_text).trim() && v.plate_text !== 'UNREADABLE').length / denom * 100);
  // trend: violations by hour-of-day from created_at
  const hours = new Array(12).fill(0);
  (all || []).forEach((v) => { const h = v.created_at ? new Date(v.created_at).getHours() : 0; hours[Math.floor(h / 2)]++; });
  const recent = (all || []).slice(0, 6);
  const types = Object.entries(stats.by_type || {}).map(([name, value]) => ({ name, value })).sort((a, b) => b.value - a.value);
  return (
    <>
      <div className="stat-row">
        <div className="stat health rise">
          <div className="hh"><h3>System Health</h3><span className="pill pill-ok"><span className="pulse" /> OPTIMAL</span></div>
          <div style={{ color: 'var(--muted)', fontSize: 13, marginTop: 4 }}>Node-04 · {total} detection{total !== 1 ? 's' : ''}</div>
          <div className="metric"><div className="mr"><span>AI Analysis</span><b>{aiPct}%</b></div><div className="track"><i style={{ width: `${aiPct}%` }} /></div></div>
          <div className="metric"><div className="mr"><span>Plate Reads</span><b>{platePct}%</b></div><div className="track"><i style={{ width: `${platePct}%` }} /></div></div>
        </div>
        <Stat tone="red" icon={I.violations} label="Violations (Total)" value={total.toLocaleString()}
          delta={<span className="up">{stats.pending} pending review</span>} />
        <Stat tone="blue" icon={I.cam} label="Challans Issued" value={approved.toLocaleString()}
          delta={<span className="flat">Approved &amp; routed</span>} />
        <Stat tone="amber" icon={I.gauge} label="Rejected (Noise)" value={rejected.toLocaleString()} delta={<span className="flat">Auto/analyst filtered</span>} />
      </div>

      <div className="grid-2 stack">
        <div className="card pad rise">
          <div className="card-h"><h3>Violation Trends</h3><span className="spacer" /><span className="chip c-blue">Live</span></div>
          <p className="card-sub">Real-time frequency tracking</p>
          <AreaChart points={hours} />
        </div>
        <div className="card pad rise">
          <div className="card-h"><h3>Detections by Type</h3></div>
          <p className="card-sub">Distribution across all incidents</p>
          <Donut data={types} />
        </div>
      </div>

      <div className="card rise" style={{ marginTop: 20 }}>
        <div className="pad" style={{ paddingBottom: 0 }}><div className="card-h"><h3>Recent Detections</h3><span className="spacer" />
          <button className="btn btn-outline" onClick={() => go('violations')}>View All {I.arrow}</button></div></div>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Preview</th><th>Type</th><th>Location</th><th>Confidence</th><th>Timestamp</th><th>Status</th></tr></thead>
            <tbody>
              {recent.map((v) => (
                <tr key={v.id} onClick={() => go('violations', v.id)}>
                  <td>{imgOf(v) ? <img className="row-thumb" src={imgOf(v)} alt="" onError={(e) => { e.target.style.display = 'none'; }} /> : <div className="row-thumb">{I.cam}</div>}</td>
                  <td><span className={`chip ${isAccident(v.violation_type) ? 'c-amber' : 'c-blue'}`}>{pretty(v.violation_type)}</span></td>
                  <td>{v.location || '—'}</td>
                  <td style={{ fontFamily: 'var(--mono)', fontWeight: 700 }}>{Math.round(conf(v) * 100)}%</td>
                  <td style={{ color: 'var(--muted)' }}>{ago(v.created_at)}</td>
                  <td><StatusChip s={v.status} /></td>
                </tr>
              ))}
              {!recent.length && <tr><td colSpan="6"><div className="empty" style={{ padding: 30 }}>No detections yet.</div></td></tr>}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
}
function StatusChip({ s }) {
  const m = { PENDING_REVIEW: ['c-amber', 'Pending'], COMPLAINT_RAISED: ['c-green', 'Resolved'], REJECTED: ['c-red', 'Rejected'] };
  const [c, l] = m[s] || ['c-gray', pretty(s)];
  return <span className={`chip ${c}`}>{l}</span>;
}
function StatusName({ s }) {
  const m = { PENDING_REVIEW: ['c-amber', 'PENDING REVIEW'], COMPLAINT_RAISED: ['c-green', 'COMPLAINT RAISED'], REJECTED: ['c-red', 'REJECTED'] };
  const [c, l] = m[s] || ['c-gray', (s || '').replace(/_/g, ' ').toUpperCase()];
  return <span className={`chip ${c}`}>{l}</span>;
}

/* ── Live Feed (4 camera feeds) ─────────────────────────────────────────── */
const CAM_NAMES = ['NORTH_082', 'EAST_083', 'SOUTH_084', 'WEST_085'];
function LiveFeed({ all }) {
  const [ov, setOv] = useState(true); const [nv, setNv] = useState(false); const [hm, setHm] = useState(false);
  const [sel, setSel] = useState(0);
  // up to 4 distinct camera feeds drawn from real evidence clips/images
  const feeds = (all || []).filter((v) => clipOf(v) || imgOf(v)).slice(0, 4);
  const events = (all || []).slice(0, 6);
  const cams = CAM_NAMES.map((name, i) => ({ name, code: name.split('_')[1], feed: feeds[i] || null }));
  const cur = cams[Math.min(sel, cams.length - 1)];
  const feed = cur.feed;
  return (
    <div className="upload-layout">
      <div className="stack">
        <div className="monitor rise">
          <div className="hud top"><b style={{ color: '#8ab6ff' }}>METROPOLITAN TRAFFIC AI — CAM_{cur.name}</b>
            <span className="live"><span className="pulse" style={{ background: feed ? '#4fd1ff' : '#ff5a5a' }} /> {feed ? '● REC · LIVE' : '● OFFLINE'}</span></div>
          {feed ? <Media key={sel} v={feed} cls="" imgOnly={!clipOf(feed)} />
            : <div className="nofeed"><div><div className="big">{I.cam}</div>No signal on CAM {cur.code} — upload footage to populate</div></div>}
          {feed && ov && <>
            <div className="vlabel" style={{ top: '20%', left: '10%' }}>⚠ {pretty(feed.violation_type)}</div>
            <div className="vbox" style={{ top: '28%', left: '8%', width: '32%', height: '46%' }} />
          </>}
          <div className="hud bot"><span>CAM_{cur.name}</span><span>{feed ? feed.source_video : '—'}</span>
            <span className="live" style={{ color: '#9fb4d0' }}>{feed ? `PLATE: ${feed.plate_text || 'READING'}` : ''}</span></div>
        </div>
        <div className="thumbs">
          {cams.map((c, i) => (
            <div key={c.code} className={`thumb-cam ${i === sel ? 'on' : ''}`} onClick={() => setSel(i)} role="button" tabIndex={0}>
              {c.feed && imgOf(c.feed)
                ? <img src={imgOf(c.feed)} alt="" style={{ width: '100%', height: '100%', objectFit: 'cover' }} onError={(e) => { e.target.style.display = 'none'; }} />
                : <span style={{ opacity: .5 }}>{I.cam}</span>}
              <span className="cam-label">CAM {c.code}</span>
              <span className={`cam-live ${c.feed ? 'on' : 'off'}`}><span className="d" /> {c.feed ? 'LIVE' : 'OFF'}</span>
            </div>
          ))}
        </div>
      </div>
      <div className="stack">
        <div className="card pad rise">
          <div className="card-h"><h3 style={{ fontSize: 15 }}>Quick Controls</h3></div>
          <div className="toggle-row"><span>AI Overlays</span><div className={`sw ${ov ? 'on' : ''}`} onClick={() => setOv(!ov)} /></div>
          <div className="toggle-row"><span>Night Vision</span><div className={`sw ${nv ? 'on' : ''}`} onClick={() => setNv(!nv)} /></div>
          <div className="toggle-row"><span>Traffic Heatmap</span><div className={`sw ${hm ? 'on' : ''}`} onClick={() => setHm(!hm)} /></div>
          <button className="btn btn-primary" style={{ width: '100%', marginTop: 16 }}>{I.download} Export Current Clip</button>
        </div>
        <div className="card pad rise">
          <div className="card-h"><h3 style={{ fontSize: 15 }}>Live Events</h3><span className="spacer" /><span className="chip c-blue">Streaming</span></div>
          <div className="events">
            {events.map((v) => {
              const k = isAccident(v.violation_type) ? 'violation' : v.status === 'PENDING_REVIEW' ? 'alert' : 'detection';
              return (
                <div className="event" key={v.id}>
                  <div className="et"><span className={`ekind ${k}`}>{k}</span><span className="etime">{timeOf(v.created_at)}</span></div>
                  <div className="en">{pretty(v.violation_type)}</div>
                  <div className="ed">{v.vehicle_class ? `Vehicle: ${pretty(v.vehicle_class)}` : ''} {v.plate_text ? `(${v.plate_text})` : ''}</div>
                </div>
              );
            })}
            {!events.length && <div className="empty" style={{ padding: 24 }}>No live events.</div>}
          </div>
        </div>
      </div>
    </div>
  );
}

/* ── Violations ─────────────────────────────────────────────────────────── */
const PAGE = 8;
function Violations({ rows, reload, query, selId, setSelId }) {
  const [page, setPage] = useState(1);
  useEffect(() => { setPage(1); }, [query]);
  if (!rows) return <div className="empty"><span className="spin" /> loading…</div>;
  const q = query.toLowerCase();
  const shown = rows.filter((r) => !q || [r.plate_text, r.violation_type, r.location, `#${r.id}`, r.vehicle_class].some((f) => (f || '').toLowerCase().includes(q)));
  const pages = Math.max(1, Math.ceil(shown.length / PAGE));
  const cur = shown.slice((page - 1) * PAGE, page * PAGE);
  const sel = rows.find((r) => r.id === selId) || cur[0] || null;
  return (
    <div className="violations-layout">
      <div className="card rise">
        <div className="pad" style={{ paddingBottom: 0 }}>
          <div className="filters">
            <div className="fbtn">{I.clock} Last 24 Hours</div>
            <div className="fbtn">{I.filter} All Types</div>
            <div className="fbtn" style={{ color: 'var(--red)' }}>! High Severity</div>
            <span style={{ flex: 1 }} />
            <button className="btn btn-primary">{I.download} Export CSV</button>
          </div>
        </div>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Incident ID</th><th>Date/Time</th><th>Type</th><th>Plate</th><th>Location</th><th>Fine</th><th>Status</th></tr></thead>
            <tbody>
              {cur.map((v) => (
                <tr key={v.id} className={sel && sel.id === v.id ? 'sel' : ''} onClick={() => setSelId(v.id)}>
                  <td><span className="id-link">#VA-{String(v.id).padStart(5, '0')}</span></td>
                  <td style={{ color: 'var(--muted)' }}>{v.created_at ? new Date(v.created_at).toLocaleString('en-GB', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' }) : '—'}</td>
                  <td><span className={`chip ${isAccident(v.violation_type) ? 'c-amber' : 'c-blue'}`}>{pretty(v.violation_type)}</span></td>
                  <td><Plate text={v.plate_text} /></td>
                  <td className="cell-loc"><div className="m">{v.location || '—'}</div><div className="s">{v.source_video}</div></td>
                  <td style={{ fontFamily: 'var(--mono)', fontWeight: 700, color: v.status === 'COMPLAINT_RAISED' ? 'var(--red)' : 'var(--muted)' }}>{rupee(v.fine_amount)}</td>
                  <td><StatusName s={v.status} /></td>
                </tr>
              ))}
              {!cur.length && <tr><td colSpan="7"><div className="empty" style={{ padding: 40 }}>No incidents match.</div></td></tr>}
            </tbody>
          </table>
        </div>
        {shown.length > 0 && (
          <div className="pager">
            <span className="c">Showing {(page - 1) * PAGE + 1}–{Math.min(page * PAGE, shown.length)} of {shown.length} incidents</span>
            <div className="pages">
              <button className="pg" disabled={page === 1} onClick={() => setPage(page - 1)}>‹</button>
              {Array.from({ length: pages }, (_, i) => i + 1).slice(0, 6).map((p) => <button key={p} className={`pg ${p === page ? 'on' : ''}`} onClick={() => setPage(p)}>{p}</button>)}
              <button className="pg" disabled={page === pages} onClick={() => setPage(page + 1)}>›</button>
            </div>
          </div>
        )}
      </div>
      <IncidentDetail v={sel} reload={reload} onClose={() => setSelId(null)} />
    </div>
  );
}
function IncidentDetail({ v, reload, onClose }) {
  const [reviewer, setReviewer] = useState('web-officer');
  const [note, setNote] = useState('');
  const [busy, setBusy] = useState(false);
  if (!v) return <div className="card pad detail rise empty">Select an incident to inspect.</div>;
  const act = async (kind) => {
    setBusy(true); ui(`${kind} #${v.id}`);
    try { await (kind === 'approve' ? api.approve : api.reject)(v.id, reviewer, note); setNote(''); await reload(); }
    finally { setBusy(false); }
  };
  const pending = v.status === 'PENDING_REVIEW';
  return (
    <div className="card pad detail rise">
      <div className="dh"><h3>Incident Details</h3><span className="dclose" onClick={onClose}>{I.x}</span></div>
      <div className="detail-media">
        <span className="tag">DETECTION: {Math.round(conf(v) * 100)}% CONFIDENCE</span>
        <div className="plate-cap">
          <span className="pcv">{pretty(v.violation_type)}</span>
          {v.plate_text && v.plate_text !== 'UNREADABLE'
            ? <span className="pcp">{v.plate_text}</span>
            : <span className="pcp unread">UNREADABLE</span>}
        </div>
        {(clipOf(v) || imgOf(v)) ? <Media v={v} cls="" /> : <div className="nofeed">{I.cam}</div>}
      </div>
      <div className="ai-note" style={{ marginTop: 16 }}>🧠 <b>AI Analysis:</b> {v.narration || `${pretty(v.violation_type)} detected for ${pretty(v.vehicle_class || 'vehicle')}. Human confirmation required.`}</div>
      <div className="kv">
        <div><div className="k">Incident</div><div className="v">#VA-{String(v.id).padStart(5, '0')}</div></div>
        <div><div className="k">Confidence</div><div className="v">{Math.round(conf(v) * 100)}%</div></div>
        <div><div className="k">Vehicle</div><div className="v">{pretty(v.vehicle_class || '—')}</div></div>
        <div><div className="k">Plate Match</div><div className="v" style={{ color: 'var(--primary)' }}>{v.plate_text || 'UNREADABLE'}</div></div>
        <div><div className="k">Location</div><div className="v" style={{ fontSize: 13 }}>{v.location || '—'}</div></div>
        <div><div className="k">Fine</div><div className="v red">{rupee(v.fine_amount)}</div></div>
      </div>
      {pending ? (
        <div className="detail-actions">
          <input className="inp" value={reviewer} onChange={(e) => setReviewer(e.target.value)} placeholder="reviewer" />
          <input className="inp" value={note} onChange={(e) => setNote(e.target.value)} placeholder="note (optional)" />
          <button className="btn btn-ok" disabled={busy} onClick={() => act('approve')}>{busy ? '…' : <>{I.check} Approve</>}</button>
          <button className="btn btn-danger" disabled={busy} onClick={() => act('reject')}>{I.x} Reject</button>
        </div>
      ) : (
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <StatusChip s={v.status} />
          {v.challan_pdf && <a className="btn btn-outline" href={`/challan/${v.id}`} target="_blank" rel="noreferrer" style={{ marginLeft: 'auto' }}>{I.download} Challan PDF</a>}
        </div>
      )}
    </div>
  );
}

/* ── Analytics ──────────────────────────────────────────────────────────── */
function Analytics({ stats, all }) {
  if (!stats) return <div className="empty"><span className="spin" /> loading…</div>;
  const types = Object.entries(stats.by_type || {}).map(([name, value]) => ({ name, value })).sort((a, b) => b.value - a.value);
  const maxT = types.length ? types[0].value : 1;
  const withNarr = (all || []).filter((v) => v.narration).slice(0, 2);
  return (
    <>
      <div className="grid-2 stack" style={{ marginBottom: 20 }}>
        <div className="card pad rise" style={{ display: 'flex', flexDirection: 'column' }}>
          <div className="card-h"><h3 style={{ display: 'flex', alignItems: 'center', gap: 8 }}><span style={{ color: 'var(--primary)' }}>{I.sparkle}</span> AI Insights</h3></div>
          <p className="card-sub">Generated from VLM analysis of flagged footage</p>
          <div className="stack" style={{ flex: 1 }}>
            {withNarr.length ? withNarr.map((v) => (
              <div className="insight" key={v.id}>
                <span className={`chip ${isAccident(v.violation_type) ? 'c-red' : 'c-blue'}`}>{isAccident(v.violation_type) ? 'SAFETY ALERT' : 'AI DETECTION'}</span>
                <h4>{pretty(v.violation_type)} at {v.location || 'monitored zone'}</h4>
                <p>{v.narration}</p>
                <div className="act">Confidence {Math.round(conf(v) * 100)}% {I.arrow}</div>
              </div>
            )) : (
              <div className="insight"><span className="chip c-blue">TRAFFIC PREDICTION</span>
                <h4>No AI narrations yet</h4><p>Process a video with the VLM enabled and Gemini's plain-English analysis of each violation will appear here.</p></div>
            )}
          </div>
        </div>
        <div className="stack">
          <div className="card pad rise">
            <div className="card-h"><h3>Violation Distribution</h3></div>
            <Donut data={types} />
          </div>
          <div className="card pad rise">
            <div className="card-h"><h3>By Type</h3></div>
            <div className="bars">
              {types.slice(0, 6).map((t, i) => (
                <div className="bcol" key={t.name}><div className="b" style={{ height: `${Math.max(6, (t.value / maxT) * 100)}%`, background: `linear-gradient(180deg, ${PAL[i % PAL.length]}, ${PAL[i % PAL.length]}bb)` }} /><span className="bl">{pretty(t.name).slice(0, 8)}</span></div>
              ))}
              {!types.length && <div className="empty" style={{ margin: 'auto' }}>No data.</div>}
            </div>
          </div>
        </div>
      </div>
      <div className="card pad rise">
        <div className="card-h"><h3>Geospatial Heatmap</h3><span className="spacer" /><span className="chip c-gray">Simulated</span></div>
        <p className="card-sub">Traffic density vs. violation clusters (map integration is a production feature — placeholder shown)</p>
        <div className="map-ph">
          <div className="blob" style={{ width: 120, height: 120, background: 'rgba(239,68,68,.4)', top: '30%', left: '25%' }} />
          <div className="blob" style={{ width: 90, height: 90, background: 'rgba(37,99,235,.4)', top: '50%', left: '55%' }} />
          <div className="blob" style={{ width: 70, height: 70, background: 'rgba(232,147,12,.4)', top: '20%', left: '65%' }} />
          <div className="label" style={{ bottom: 16, left: 16 }}><b>Active Zone:</b> Merces Junction, Goa</div>
        </div>
      </div>
    </>
  );
}

/* ── Video Analysis (upload) ────────────────────────────────────────────── */
function VideoAnalysis({ jobs, onUploaded, stats }) {
  const [drag, setDrag] = useState(false); const [flash, setFlash] = useState(null); const [busy, setBusy] = useState(false);
  const [heat, setHeat] = useState(true); const [alerts, setAlerts] = useState(true); const [arch, setArch] = useState(true);
  const send = async (file) => {
    if (!file) return; setBusy(true); setFlash(null); ui('upload', file.name);
    try { const r = await api.upload(file); setFlash({ ok: true, msg: `Uploaded "${r.video}" — analysing now (job #${r.job_id}).` }); onUploaded(); }
    catch (e) { setFlash({ ok: false, msg: 'Upload failed: ' + e.message }); } finally { setBusy(false); }
  };
  const active = (jobs || []).filter((j) => j.status === 'PROCESSING' || j.status === 'QUEUED');
  const done = (jobs || []).filter((j) => j.status === 'DONE' || j.status === 'FAILED');
  return (
    <div className="upload-layout">
      <div className="stack">
        {flash && <div className={`flash ${flash.ok ? 'ok' : 'bad'}`}>{flash.msg}</div>}
        <div className={`drop rise ${drag ? 'drag' : ''}`}
          onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
          onDrop={(e) => { e.preventDefault(); setDrag(false); send(e.dataTransfer.files[0]); }}
          onClick={() => document.getElementById('fi').click()}>
          <div className="uic">{I.cloud}</div>
          {busy ? <div className="t"><span className="spin" /> uploading…</div> : <>
            <div className="t">Drag and drop video files</div>
            <div className="s">Support for MP4, AVI, MKV. Vision AI automatically detects vehicles, reads plates and flags violations.</div>
            <button className="btn btn-primary btn-lg" onClick={(e) => { e.stopPropagation(); document.getElementById('fi').click(); }}>Select Files</button>
          </>}
          <input id="fi" type="file" accept="video/*" hidden onChange={(e) => send(e.target.files[0])} />
        </div>
        {active.map((j) => {
          const p = j.total_frames ? Math.min(100, Math.round(j.processed / j.total_frames * 100)) : 0;
          return (
            <div className="card pad" key={j.id}>
              <div className="proc"><span className="film">{I.film}</span><span className="pn">{j.video}</span><span className="pp">{j.status === 'QUEUED' ? 'Queued' : `${p}%`}</span></div>
              <div className={`bar ${j.status === 'PROCESSING' ? 'run' : ''}`}><div style={{ width: `${p}%` }} /></div>
              <div style={{ color: 'var(--muted)', fontSize: 12, marginTop: 8 }}>{j.processed}/{j.total_frames || '?'} frames · {j.violations} flagged</div>
            </div>
          );
        })}
        <div className="card rise">
          <div className="pad" style={{ paddingBottom: 0 }}><div className="card-h"><h3 style={{ fontSize: 16 }}>Recent History</h3></div></div>
          <div className="pad" style={{ paddingTop: 8 }}>
            {done.length ? done.slice(0, 6).map((j) => (
              <div className="hist-item" key={j.id}>
                <div className="hist-ic">{j.status === 'DONE' ? I.check : I.info}</div>
                <div style={{ flex: 1, minWidth: 0 }}><div className="hn">{j.video}</div><div className="hs">{j.status === 'DONE' ? `${j.violations} flagged · ${j.total_frames} frames` : 'failed'}</div></div>
                <StatusChip s={j.status === 'DONE' ? 'COMPLAINT_RAISED' : 'REJECTED'} />
              </div>
            )) : <div className="empty" style={{ padding: 26 }}>No processed videos yet.</div>}
          </div>
        </div>
      </div>
      <div className="stack">
        <div className="card pad rise">
          <div className="card-h"><h3 style={{ fontSize: 16, color: 'var(--primary)' }}>Analysis Engine</h3></div>
          <p className="card-sub">Configure AI parameters before processing.</p>
          <div style={{ fontSize: 10.5, fontWeight: 700, letterSpacing: '.6px', color: 'var(--faint)', margin: '4px 0 8px' }}>DETECTION MODEL</div>
          <select className="select"><option>YOLO26n · Edge Vehicle Suite</option><option>YOLO26s (higher accuracy)</option></select>
          <div style={{ marginTop: 16 }} />
          <div className="engine-toggle"><span className="ei">{I.flame}</span><div style={{ flex: 1 }}><div className="en">Heatmap Generation</div><div className="ed">Visual density mapping</div></div><div className={`sw ${heat ? 'on' : ''}`} onClick={() => setHeat(!heat)} /></div>
          <div className="engine-toggle"><span className="ei">{I.violations}</span><div style={{ flex: 1 }}><div className="en">Violation Alerts</div><div className="ed">VLM auto-tagging incidents</div></div><div className={`sw ${alerts ? 'on' : ''}`} onClick={() => setAlerts(!alerts)} /></div>
          <div className="engine-toggle"><span className="ei">{I.archive}</span><div style={{ flex: 1 }}><div className="en">Archive Extraction</div><div className="ed">Store evidence + metadata</div></div><div className={`sw ${arch ? 'on' : ''}`} onClick={() => setArch(!arch)} /></div>
          <div style={{ background: 'var(--primary-soft)', borderRadius: 12, padding: 12, fontSize: 12.5, color: 'var(--primary)', fontWeight: 600, marginTop: 4 }}>ⓘ Est. Processing: ~0.5 fps (CPU) · {stats?.total ?? 0} detections stored</div>
        </div>
        <div className="tip rise">
          <div className="th">{I.info} System Tip</div>
          <p>Keep demo clips short — CPU inference runs ~0.5 fps. Add a Gemini key to enable VLM narration &amp; false-alarm filtering.</p>
        </div>
      </div>
    </div>
  );
}

/* ── Settings (live backend config) ─────────────────────────────────────── */
function Row({ k, v, mono }) {
  return <div className="cfg-row"><span className="ck">{k}</span><span className="cv" style={mono ? { fontFamily: 'var(--mono)', fontSize: 12.5 } : undefined}>{v}</span></div>;
}
function Settings() {
  const [cfg, setCfg] = useState(null);
  useEffect(() => { api.config().then(setCfg).catch(() => setCfg(false)); }, []);
  if (cfg === null) return <div className="empty"><span className="spin" /> loading configuration…</div>;
  if (cfg === false) return <div className="card pad empty">Could not load configuration.</div>;
  const yes = (b) => <span className={`chip ${b ? 'c-green' : 'c-gray'}`}>{b ? 'ENABLED' : 'OFF'}</span>;
  return (
    <>
      <div className="grid-2 stack">
        <div className="card pad rise">
          <div className="card-h"><h3>Detection Engine</h3></div>
          <p className="card-sub">YOLO vehicle detector &amp; motion rules</p>
          <Row k="Model" v={<span className="chip c-blue">{cfg.detector.model}</span>} />
          <Row k="Tracker" v={<span className="chip c-green">{(cfg.detector.tracker || '').replace('.yaml', '').replace('centroid', 'Centroid')}</span>} />
          <Row k="Plate detector" v={<span className="chip c-blue">{cfg.detector.plate_detector}</span>} />
          <Row k="OCR engine" v={<span className="chip c-green">{cfg.detector.ocr_engine}</span>} />
          <Row k="Confidence threshold" v={cfg.detector.confidence} mono />
          <Row k="Vehicle classes" v={cfg.detector.vehicle_classes.map(pretty).join(', ')} />
          <Row k="Min track age (frames)" v={cfg.detector.min_track_age_frames} mono />
          <Row k="Line-crossing rule" v={yes(cfg.detector.line_crossing)} />
          <Row k="Line orientation" v={pretty(cfg.detector.line_orientation)} />
        </div>
        <div className="card pad rise">
          <div className="card-h"><h3 style={{ display: 'flex', alignItems: 'center', gap: 8 }}><span style={{ color: 'var(--primary)' }}>{I.sparkle}</span> AI Brain (VLM)</h3></div>
          <p className="card-sub">Gemini vision-language model — confirms &amp; narrates</p>
          <Row k="VLM enabled" v={yes(cfg.vlm.enabled)} />
          <Row k="Model" v={<span className="chip c-blue">{cfg.vlm.model}</span>} />
          <Row k="API key" v={cfg.vlm.key_present ? <span className="chip c-green">PRESENT</span> : <span className="chip c-red">MISSING</span>} />
          <Row k="Frames per clip" v={cfg.vlm.frames} mono />
          <Row k="Evidence clip" v={`${cfg.evidence.clip_before_s}s before · ${cfg.evidence.clip_after_s}s after`} />
        </div>
      </div>
    </>
  );
}

/* ── App ────────────────────────────────────────────────────────────────── */
function Stub({ title, body }) { return <div className="card pad rise empty"><div className="big">⚙️</div><h3 style={{ fontFamily: 'var(--disp)' }}>{title}</h3><p style={{ color: 'var(--muted)', maxWidth: 440, margin: '8px auto 0' }}>{body}</p></div>; }
const tabFromPath = () => { const p = window.location.pathname.replace(/^\//, ''); return NAV.some((n) => n.id === p) ? p : 'overview'; };

export default function App() {
  const [tab, setTabState] = useState(tabFromPath());
  const [query, setQuery] = useState('');
  const [selId, setSelId] = useState(null);
  const [theme, setTheme] = useState(() => localStorage.getItem('va-theme') || 'light');
  const setTab = (id) => { ui('nav →', id); window.history.pushState({}, '', '/' + id); setTabState(id); setQuery(''); };
  const go = (id, sel) => { if (sel) setSelId(sel); setTab(id); };
  const toggleTheme = () => setTheme((t) => (t === 'light' ? 'dark' : 'light'));
  useEffect(() => { document.documentElement.setAttribute('data-theme', theme); localStorage.setItem('va-theme', theme); }, [theme]);
  useEffect(() => { const onPop = () => setTabState(tabFromPath()); window.addEventListener('popstate', onPop); return () => window.removeEventListener('popstate', onPop); }, []);

  const [stats, setStats] = useState(null);
  const [all, setAll] = useState(null);
  const [jobs, setJobs] = useState([]);
  const [pending, setPending] = useState(0);
  const tick = useRef(0);
  const reload = useCallback(async () => {
    const t = ++tick.current;
    try {
      const [s, a, j] = await Promise.all([api.stats(), api.violations(), api.jobs()]);
      setStats(s); setAll(a); setJobs(j); setPending(s.pending || 0);
      ui(`refresh #${t} ✓ — ${s.total} total · ${s.pending} pending`);
    } catch (e) { ui(`refresh #${t} ✗`, e.message); }
  }, []);
  useEffect(() => { reload(); const t = setInterval(reload, 3000); return () => clearInterval(t); }, [reload]);

  return (
    <div className="app">
      <Sidebar tab={tab} setTab={setTab} pending={pending} />
      <main className="main">
        <TopBar tab={tab} query={query} setQuery={setQuery} toggleTheme={toggleTheme} total={stats?.total} />
        <div className="content">
          {tab === 'overview' && <Overview stats={stats} all={all} go={go} />}
          {tab === 'feed' && <LiveFeed all={all} />}
          {tab === 'violations' && <Violations rows={all} reload={reload} query={query} selId={selId} setSelId={setSelId} />}
          {tab === 'analytics' && <Analytics stats={stats} all={all} />}
          {tab === 'video' && <VideoAnalysis jobs={jobs} onUploaded={reload} stats={stats} />}
          {tab === 'settings' && <Settings />}
        </div>
      </main>
    </div>
  );
}
