'use strict';
const $ = id => document.getElementById(id);
const desk = window.desktop || null;               // null when opened in a normal browser
const LANGS = [['auto', '🌐 Auto (meeting languages)'], ['any', '🌐 Auto: any language (slower)'], ['en', 'English'], ['hi', 'Hindi'], ['ta', 'Tamil'], ['te', 'Telugu'],
  ['kn', 'Kannada'], ['ml', 'Malayalam'], ['mr', 'Marathi'], ['bn', 'Bengali'], ['gu', 'Gujarati'], ['pa', 'Punjabi'],
  ['ur', 'Urdu'], ['es', 'Spanish'], ['fr', 'French'], ['de', 'German'], ['it', 'Italian'], ['pt', 'Portuguese'],
  ['ru', 'Russian'], ['ar', 'Arabic'], ['ja', 'Japanese'], ['ko', 'Korean'], ['zh', 'Chinese']];

let S = {};                 // settings
let running = false, meeting = null, lines = [], elapsedBase = 0, elapsedAt = 0;
const partials = {};        // source -> element

// ------------------------------------------------------------ helpers
async function api(path, opts = {}) {
  const res = await fetch(path, { ...opts, headers: { 'x-lmc': '1', 'Content-Type': 'application/json', ...(opts.headers || {}) } });
  if (!res.ok) throw new Error((await res.text()) || res.statusText);
  const ct = res.headers.get('content-type') || '';
  return ct.includes('json') ? res.json() : res;
}
const post = (p, body) => api(p, { method: 'POST', body: JSON.stringify(body || {}) });
const fmt = s => [s / 3600 | 0, (s % 3600) / 60 | 0, s % 60 | 0].map(n => String(n).padStart(2, '0')).join(':');
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
function toast(msg, ms = 2400) { const t = $('toast'); t.textContent = msg; t.classList.add('show'); clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove('show'), ms); }
function setStatus(msg) { $('status').textContent = msg; $('status').title = msg; }

function transcriptText(ls) {      // every line (raw), in order of when the speech started
  return TV.sortLines(ls).map(l =>
    `[${l.ts}] ${l.bookmarked ? '★ ' : ''}${TV.whoLabel(l)}: ${l.text}` + (l.translation ? `\n    → ${l.translation}` : '')).join('\n');
}
async function copyText(text, what = 'Transcript') {
  if (!text) return toast('Nothing to copy yet');
  await navigator.clipboard.writeText(text); toast(`${what} copied`);
}
async function exportMeeting(m, fmtName) {
  if (!m) return toast('Nothing to export yet');
  const res = await api(`/api/meetings/${m.id}/export?fmt=${fmtName}`);
  const buf = await res.arrayBuffer();
  const name = `${(m.title || 'meeting').replace(/[\\/:*?"<>|·,]+/g, ' ').replace(/\s+/g, ' ').trim()}.${fmtName}`;
  if (desk) { const p = await desk.saveFile(name, buf); if (p) toast('Saved: ' + p, 3500); }
  else { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([buf])); a.download = name; a.click(); }
}

// ------------------------------------------------------------ caption rendering
function lineEl(l, opts = {}) {
  const d = document.createElement('div');
  d.className = `line ${l.source === 'mic' ? 'you' : ''} ${l.bookmarked ? 'star' : ''} ${l.alerts?.length ? 'alert' : ''} ${l.nearby ? 'nearby' : ''}`;
  d.dataset.id = l.id; d.dataset.ts = l.ts;
  const reEsc = s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const q = opts.highlight, kws = l.alerts || [];
  const hl = s => {
    let h = esc(s);
    if (q) h = h.replace(new RegExp(reEsc(esc(q)), 'gi'), m => `<mark>${m}</mark>`);
    for (const k of kws) h = h.replace(new RegExp(`(?<![\\w>])${reEsc(esc(k))}(?!\\w)`, 'gi'), m => `<mark class="kw">${m}</mark>`);
    return h;
  };
  const sid = speakerId(l);
  const dup = l.dup ? `<span class="flag dupflag" title="${esc(`${l.dup.reason || ''}. Match ${Math.round((l.dup.score || 0) * 100)}%: "${l.dup.matched || ''}". Both lines are kept.`)}">⧉ ${l.dup.kind === 'full' ? 'repeat' : 'partly repeats'} [${esc(lineTs(l.dup.of, opts.all))}]</span>` : '';
  d.innerHTML = `<div class="meta"><span>${esc(l.ts)}</span><span class="who" title="Click to rename / fix speaker" style="--spk:${spkColor(sid)}">${esc(TV.whoLabel(l))}</span>` +
    `<span class="lang">${esc(l.language_name || l.language || '')}</span>` + dup +
    (l.overlap ? `<span class="flag" title="Other voices were speaking at the same time: some words may be wrong">⚠ overlap</span>` : '') +
    (l.echo ? `<span class="flag" title="The microphone also heard the meeting audio (no headphones?)">⚠ echo</span>` : '') +
    (l.language_doubt ? `<span class="flag" title="Low confidence: this may be a language that is not in Settings > Meeting languages">⚠ language?</span>` : '') +
    `<button class="starbtn" title="Bookmark">⭐</button></div>` +
    `<div class="text"${l.first_pass ? ` title="Checked with a second model. First recognised as: ${esc(l.first_pass)}"` : ''}>${hl(l.text)}${l.first_pass ? ' <span class="fixed" aria-label="corrected">✓</span>' : ''}</div>` +
    (l.translation ? `<div class="tr">→ ${hl(l.translation)}</div>` : '');
  d.querySelector('.starbtn').onclick = () => toggleStar(opts.meetingId || meeting?.id, l, d);
  d.querySelector('.who').onclick = e => openSpeakerPop(e, opts.meetingId || meeting?.id, speakerId(l), l.id);
  return d;
}
const lineTs = (id, all) => (all || []).find(x => x.id === id)?.ts || `line ${id}`;

// ------------------------------------------------------------ transcript list (live and history)
// Lines are drawn in order of when the speech started (not when recognition finished). Clean view folds the
// microphone's copies of meeting-audio speech under the original line and groups bare acknowledgements; every
// line stays in the meeting and can be opened. Folded groups the user opened stay open while new lines arrive.
const cleanView = () => prefs().cleanView !== false;
const opened = new Set();
function renderCaps(box, ls, opts = {}) {
  const stick = nearBottom(box), top = box.scrollTop;
  const keep = [...box.querySelectorAll(':scope > .line.partial')];
  box.innerHTML = '';
  const src = opts.onlyStars ? ls.filter(l => l.bookmarked) : ls;
  const o = { ...opts, all: ls };
  for (const it of TV.buildView(src, cleanView())) box.appendChild(it.kind === 'line' ? lineWithCopies(it, o) : fillerGroup(it, o));
  keep.forEach(p => box.appendChild(p));
  box.scrollTop = stick ? box.scrollHeight : top;
}
function lineWithCopies(it, opts) {
  const el = lineEl(it.line, opts);
  if (!it.copies.length) return el;
  const key = `c${opts.meetingId || meeting?.id}:${it.line.id}`;
  const wrap = document.createElement('div'); wrap.className = 'dups';
  const btn = document.createElement('button'); btn.className = 'dupbtn';
  const names = [...new Set(it.copies.map(TV.whoLabel))].join(', ');
  btn.title = 'The same speech was also captioned from another source. Both records are kept; click to see them.';
  const box = document.createElement('div'); box.className = 'dupbox';
  const draw = () => {
    const on = opened.has(key);
    btn.textContent = `⧉ also heard by ${names} (${it.copies.length}) ${on ? '▾' : '▸'}`;
    box.innerHTML = ''; box.classList.toggle('hidden', !on);
    if (on) it.copies.forEach(c => box.appendChild(lineEl(c, opts)));
  };
  btn.onclick = () => { opened.has(key) ? opened.delete(key) : opened.add(key); draw(); };
  draw(); wrap.append(btn, box); el.appendChild(wrap);
  return el;
}
function fillerGroup(it, opts) {
  const key = `f${opts.meetingId || meeting?.id}:${it.lines[0].id}`;
  const frag = document.createElement('div'); frag.className = 'fgroup';
  const draw = () => {
    frag.innerHTML = '';
    if (opened.has(key)) {
      const hide = document.createElement('button'); hide.className = 'dupbtn'; hide.textContent = '▾ fold short acknowledgements';
      hide.onclick = () => { opened.delete(key); draw(); };
      frag.appendChild(hide);
      it.lines.forEach(l => frag.appendChild(lineEl(l, opts)));
      return;
    }
    const ls = it.lines, who = [...new Set(ls.map(TV.whoLabel))];
    const d = document.createElement('div'); d.className = 'line fillers'; d.dataset.ts = ls[0].ts; d.dataset.id = ls[0].id;
    d.title = ls.map(l => `[${l.ts}] ${TV.whoLabel(l)}: ${l.text}`).join('\n') + '\n\nClick to show these lines';
    d.innerHTML = `<div class="meta"><span>${esc(ls[0].ts)}${ls.length > 1 ? '–' + esc(ls[ls.length - 1].ts) : ''}</span>` +
      `<span>${esc(who.length > 2 ? `${who.length} sources` : who.join(', '))}</span></div>` +
      `<div class="text">⋯ ${ls.map(l => esc(l.text.replace(/[.,!?]+$/, ''))).join(' · ')}</div>`;
    d.onclick = () => { opened.add(key); draw(); };
    frag.appendChild(d);
  };
  draw();
  return frag;
}
function renderLive() { renderCaps($('caps'), lines, { meetingId: meeting?.id }); }

// ------------------------------------------------------------ speakers
// readable on both white (light theme) and black (dark theme)
const SPK_COLORS = ['#3b82f6', '#d97706', '#a855f7', '#0d9488', '#e11d48', '#65a30d', '#db2777', '#0284c7'];
const speakerId = l => l.speaker || (l.source === 'mic' ? 'you' : 'others');
function spkColor(sid) {
  if (sid === 'you' || sid === 'mic') return 'var(--ok)';
  if (sid === 'others') return 'var(--link)';
  const n = parseInt(String(sid).replace(/\D/g, ''), 10) || 0;
  return SPK_COLORS[(n - 1 + SPK_COLORS.length) % SPK_COLORS.length];
}
const dur = s => s >= 60 ? `${Math.floor(s / 60)}m ${Math.round(s % 60)}s` : `${Math.round(s)}s`;

function speakerStats(ls) {
  const out = {};
  for (const l of ls) {
    if (l.type !== 'caption') continue;
    const sid = speakerId(l);
    const s = out[sid] ||= { name: TV.whoLabel(l), lines: 0, seconds: 0 };
    s.name = TV.whoLabel(l); s.lines++; s.seconds += Math.max(0, (l.t_end || l.t) - l.t);
  }
  return out;
}
function renderSpeakerBar(box, ls, mid) {
  const stats = speakerStats(ls), total = Object.values(stats).reduce((a, s) => a + s.seconds, 0) || 1;
  const ids = Object.keys(stats);
  if (ids.length < 1 || (ids.length === 1 && ids[0] === 'others')) { box.classList.add('hidden'); return; }
  box.innerHTML = '';
  ids.sort((a, b) => stats[b].seconds - stats[a].seconds).forEach(sid => {
    const s = stats[sid], b = document.createElement('button');
    b.style.setProperty('--spk', spkColor(sid));
    b.title = `${s.lines} lines · talk time ${dur(s.seconds)}. Click to rename`;
    b.innerHTML = `<i></i>${esc(s.name)} <small>${Math.round(s.seconds / total * 100)}%</small>`;
    b.onclick = e => openSpeakerPop(e, mid, sid, null);
    box.appendChild(b);
  });
  box.classList.remove('hidden');
}
function linesFor(mid) {
  if (meeting && mid === meeting.id) return { ls: lines, caps: $('caps'), bar: $('liveSpeakers'), opts: { meetingId: mid } };
  if (detailMeeting && mid === detailMeeting.id) return { ls: detailMeeting.lines, caps: $('dCaps'), bar: $('dSpeakers'),
    opts: { meetingId: mid, onlyStars: $('dOnlyStars').checked } };
  return null;
}
function applySpeakers(ev) {
  const t = linesFor(ev.meeting_id); if (!t) return;
  const byId = new Map(ev.lines.map(x => [x.id, x]));
  for (const l of t.ls) {
    const u = byId.get(l.id); if (!u) continue;
    l.speaker = u.speaker; l.who = u.who;
  }
  renderCaps(t.caps, t.ls, t.opts);
  renderSpeakerBar(t.bar, t.ls, ev.meeting_id);
}

const pop = $('spkPop');
function closePop() { pop.classList.add('hidden'); }
document.addEventListener('mousedown', e => { if (!pop.contains(e.target) && !e.target.closest('.who,.speakers button')) closePop(); });
document.addEventListener('keydown', e => { if (e.key === 'Escape') closePop(); });

function openSpeakerPop(e, mid, sid, lineId) {
  e.stopPropagation();
  const t = linesFor(mid); if (!t) return;
  const stats = speakerStats(t.ls), me = stats[sid];
  if (!me) return;
  const others = Object.keys(stats).filter(k => k !== sid && /^S\d+$/.test(k));
  const editable = /^S\d+$/.test(sid);
  const btns = (list, attr) => list.map(k => `<button data-${attr}="${k}" style="--spk:${spkColor(k)}">${esc(stats[k].name)}</button>`).join('');
  pop.innerHTML = `<b style="color:${spkColor(sid)}">${esc(me.name)}</b>
    <span class="muted">${me.lines} lines · talk time ${dur(me.seconds)}</span>` +
    (editable ? `
    <form class="row" id="popRename"><input type="text" value="${/^Speaker \d+$/.test(me.name) ? '' : esc(me.name)}" placeholder="Real name, e.g. Ravi" maxlength="60"><button class="primary">Save</button></form>
    <label><input type="checkbox" id="popRemember" ${S.remember_voices !== false ? 'checked' : ''}> Remember this voice for future meetings</label>` +
    (others.length ? `<span class="muted">Same person as… (merge)</span><div class="opts">${btns(others, 'merge')}</div>` : '')
    : `<span class="muted">${me.name === TV.MIC_LABEL ? 'Everything your microphone picked up: you, people near you or other devices. Record “My voice” in Settings so your own lines are labelled You.'
      : sid === 'you' ? 'Your voice (recognised from “My voice”).' : 'Speaker names were off for this meeting.'}</span>`) +
    (lineId != null && editable ? `<span class="muted">Only this line was said by…</span><div class="opts">${btns(others, 'move')}<button data-move="new">+ New speaker</button></div>` : '');
  pop.classList.remove('hidden');
  const r = e.target.getBoundingClientRect();
  pop.style.left = Math.max(8, Math.min(r.left, innerWidth - pop.offsetWidth - 8)) + 'px';
  pop.style.top = (r.bottom + pop.offsetHeight + 8 < innerHeight ? r.bottom + 6 : Math.max(8, r.top - pop.offsetHeight - 6)) + 'px';
  const op = async body => {
    try { applySpeakers(await post(`/api/meetings/${mid}/speakers`, body)); closePop(); }
    catch (err) { toast('Failed: ' + err.message); }
  };
  const f = pop.querySelector('#popRename');
  if (f) {
    const inp = f.querySelector('input'); inp.focus(); inp.select();
    f.onsubmit = ev => { ev.preventDefault(); const name = inp.value.trim(); if (name) op({ op: 'rename', sid, name, remember: $('popRemember').checked }).then(() => toast(`Renamed to ${name}`)); };
  }
  pop.querySelectorAll('[data-merge]').forEach(b => b.onclick = () => {
    if (confirm(`Merge "${me.name}" into "${stats[b.dataset.merge].name}"? All their lines will be combined.`))
      op({ op: 'merge', src: sid, dst: b.dataset.merge });
  });
  pop.querySelectorAll('[data-move]').forEach(b => b.onclick = () => op({ op: 'move', line_id: lineId, sid: b.dataset.move }));
}

async function loadVoices() {
  const box = $('voicesList');
  const vs = await api('/api/voices').catch(() => []);
  box.innerHTML = vs.length ? '<span class="muted" style="border:none;padding:0">Remembered voices:</span>' : '';
  vs.forEach(v => {
    const s = document.createElement('span'); s.innerHTML = `${esc(v.name)}<button title="Forget this voice">✕</button>`;
    s.querySelector('button').onclick = async () => { await api('/api/voices/' + encodeURIComponent(v.name), { method: 'DELETE' }); loadVoices(); };
    box.appendChild(s);
  });
  if (vs.length > 1) {
    const b = document.createElement('button'); b.type = 'button'; b.className = 'small danger'; b.textContent = 'Forget all';
    b.onclick = async () => { if (confirm('Forget all remembered voices?')) { await api('/api/voices', { method: 'DELETE' }); loadVoices(); } };
    box.appendChild(b);
  }
}
async function toggleStar(mid, l, el) {
  if (!mid) return;
  const r = await post(`/api/meetings/${mid}/lines/${l.id}/star`);
  l.bookmarked = r.bookmarked; el.classList.toggle('star', r.bookmarked);
}
function renderAll() {
  const caps = $('caps'); caps.innerHTML = '';
  if (!lines.length) { caps.innerHTML = `<div class="empty"><p>Listening… captions will appear here.</p></div>`; }
  else renderLive();
  stats(); renderSpeakerBar($('liveSpeakers'), lines, meeting?.id);
}
function nearBottom(el) { return el.scrollHeight - el.scrollTop - el.clientHeight < 80; }
function addCaption(l) {
  $('caps').querySelector('.empty')?.remove();
  lines.push(l);
  renderLive();          // in start-time order: a line that finished late still goes where its speech began
  stats(); renderSpeakerBar($('liveSpeakers'), lines, meeting?.id);
}
function showPartial(m) {
  const caps = $('caps'); const stick = nearBottom(caps);
  caps.querySelector('.empty')?.remove();
  let p = partials[m.source];
  if (!p) {
    p = document.createElement('div'); p.className = `line partial ${m.source === 'mic' ? 'you' : ''}`;
    p.innerHTML = `<div class="meta"><span>…</span><span class="who"></span></div><div class="text"></div>`;
    caps.appendChild(p); partials[m.source] = p;
  }
  p.querySelector('.who').textContent = m.who; p.querySelector('.text').textContent = m.text;
  if (stick) caps.scrollTop = caps.scrollHeight;
}
function clearPartial(src) { partials[src]?.remove(); delete partials[src]; }
function stats() {
  const caps = lines.filter(l => l.type === 'caption');
  const words = caps.reduce((a, l) => a + l.text.split(/\s+/).length, 0);
  const stars = caps.filter(l => l.bookmarked).length;
  $('stats').textContent = `${caps.length} lines · ${words} words${stars ? ` · ⭐${stars}` : ''}`;
}

function renderSummary(box, s) {
  if (!s) { box.classList.add('hidden'); return; }
  const li = arr => arr.map(x => `<li>${esc(x)}</li>`).join('');
  const acts = (s.action_items || []).map(a => typeof a === 'string' ? `<li>${esc(a)}</li>` :
    `<li>${esc(a.task)} ${a.owner ? `· <span class="owner">${esc(a.owner)}</span>` : ''}${a.due ? ` · <i>${esc(a.due)}</i>` : ''}</li>`).join('');
  box.innerHTML = `<h4>Summary</h4><div>${esc(s.summary)}</div>` +
    (s.decisions?.length ? `<h4>Decisions</h4><ul>${li(s.decisions)}</ul>` : '') +
    (acts ? `<h4>Action items</h4><ul>${acts}</ul>` : '') +
    (s.unclear?.length ? `<h4>Unclear or not stated</h4><ul>${li(s.unclear)}</ul>` : '') +
    `<div class="engine">${esc(s.engine || '')} · <a href="#" class="copysum">copy summary</a> · <a href="#" class="hidesum">hide</a></div>`;
  box.querySelector('.copysum').onclick = e => { e.preventDefault(); copyText(box.innerText.replace(/copy summary · hide$/, ''), 'Summary'); };
  box.querySelector('.hidesum').onclick = e => { e.preventDefault(); box.classList.add('hidden'); };
  box.classList.remove('hidden');
}
async function makeSummary(mid, box, btn) {
  if (!mid) return toast('No meeting yet');
  btn.disabled = true; const old = btn.textContent; btn.textContent = '✨ Thinking…';
  try { renderSummary(box, await post(`/api/meetings/${mid}/summary`)); }
  catch (e) { toast('Summary failed: ' + e.message); }
  finally { btn.disabled = false; btn.textContent = old; }
}

// ------------------------------------------------------------ start / stop
function setRunning(on) {
  running = on;
  $('dot').classList.toggle('live', on);
  $('startBtn').textContent = on ? '■ Stop' : '● Start';
  $('startBtn').classList.toggle('stop', on);
  $('bookmarkBtn').disabled = !on;
  ['lang', 'source', 'translate'].forEach(id => $(id).disabled = on);
  $('meters').style.opacity = on ? 1 : .35;
}
async function startCaptions(platform) {
  $('detectBanner').classList.add('hidden');
  try {
    const r = await post('/api/start', { platform, settings: { language: $('lang').value, source: $('source').value, translate: $('translate').checked } });
    if (!r.ok) toast(r.error, 3500);
  } catch (e) { toast('Could not start: ' + e.message, 4000); }
}
async function stopCaptions() {
  $('startBtn').disabled = true; setStatus('Finishing last sentences…');
  try { await post('/api/stop'); } finally { $('startBtn').disabled = false; }
}
async function bookmark() {
  if (!running) return;
  await post('/api/bookmark'); toast('⭐ Bookmarked');
}

// ------------------------------------------------------------ websocket
function connect() {
  const ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onmessage = ev => handle(JSON.parse(ev.data));
  ws.onclose = () => { setStatus('Reconnecting to engine…'); setTimeout(connect, 1500); };
}
function handle(m) {
  switch (m.type) {
    case 'hello':
      S = m.settings; renderAi(m.ai); applySettings();
      if (m.status?.message) setStatus(m.status.message);
      if (m.running && m.meeting) {
        meeting = m.meeting; lines = m.meeting.lines || []; renderAll();
        elapsedBase = m.elapsed; elapsedAt = Date.now(); setRunning(true);
      }
      if (m.detected_platform && !m.running) showDetect(m.detected_platform);
      break;
    case 'status': setStatus(m.message); break;
    case 'started':
      meeting = { ...m.meeting, lines: [] }; lines = []; renderAll(); $('summaryBox').classList.add('hidden');
      elapsedBase = 0; elapsedAt = Date.now(); setRunning(true); setStatus('Captioning ' + (m.meeting.platform || ''));
      showDevices(m.devices);
      api('/api/settings').then(s => { S = s; applySettings(); }).catch(() => {});   // sync controls (auto-start / hotkey)
      break;
    case 'stopped':
      setRunning(false); Object.keys(partials).forEach(clearPartial);
      meeting = { ...meeting, ...m.meeting }; setStatus(`Saved · ${m.meeting.duration}`);
      $('timer').textContent = m.meeting.duration;
      if (lines.length) { toast('Meeting saved. Creating summary…'); makeSummary(meeting.id, $('summaryBox'), $('summaryBtn')); }
      break;
    case 'partial': showPartial(m); break;
    case 'partial_clear': clearPartial(m.source); break;
    case 'caption':
      addCaption(m.line);
      if (['auto', 'any'].includes($('lang').value)) $('langBadge').textContent = 'Auto · ' + (m.line.language_name || m.line.language);
      break;
    case 'line_update': {
      // a caption line grows while the same person keeps talking: re-draw it in place (text, star, alerts)
      // (also: a duplicate mark added or removed)
      const l = lines.find(x => x.id === m.line.id);
      if (l) { for (const k of Object.keys(l)) if (!(k in m.line)) delete l[k]; Object.assign(l, m.line); renderLive(); }
      stats(); renderSpeakerBar($('liveSpeakers'), lines, meeting?.id);
      break;
    }
    case 'levels':
      for (const [k, v] of Object.entries(m.levels)) { const el = $('lvl-' + k); if (el) el.style.width = Math.round(v * 100) + '%'; }
      elapsedBase = m.elapsed; elapsedAt = Date.now();
      break;
    case 'meeting_detected':
      if (!running) {
        if (m.auto_start) toast(`${m.platform} detected. Starting captions`);
        else { showDetect(m.platform); new Notification('Meeting detected', { body: `${m.platform}: start live captions?`, icon: 'icon-256.png', silent: true }); desk?.win('show'); }
      }
      break;
    case 'meeting_ended_detected':
      $('detectBanner').classList.add('hidden');
      if (running) toast('Meeting app released the mic. Press Stop when you are done.', 4000);
      break;
    case 'alert': {
      const words = m.keywords.join(', ');
      toast(`🔔 "${words}" mentioned`, 4000);
      $('caps').querySelector(`.line[data-id="${m.line.id}"]`)?.classList.add('flash');
      if (prefs().alertSound !== false) beep();
      desk?.win('flash');
      if (!document.hasFocus()) new Notification(`🔔 "${words}" was mentioned`, { body: `${TV.whoLabel(m.line)}: ${m.line.text}`, icon: 'icon-256.png', silent: true });
      break;
    }
    case 'speakers': applySpeakers(m); break;
    case 'ai_status': renderAi(m); break;
    case 'toast': toast(m.message, 4000); break;
    case 'warning': toast(m.message, 5000); break;
  }
}
function showDetect(platform) {
  $('detectText').textContent = `📞 ${platform} is using your mic. Start captions?`;
  $('detectBanner').classList.remove('hidden');
  $('detectStart').onclick = () => startCaptions(platform);
}
setInterval(() => { if (running) $('timer').textContent = fmt(elapsedBase + (Date.now() - elapsedAt) / 1000); }, 500);

// ------------------------------------------------------------ settings
function applySettings() {
  $('lang').value = S.language; $('source').value = S.source; $('translate').checked = !!S.translate;
  $('langBadge').textContent = S.language === 'auto' ? 'Auto' : (LANGS.find(l => l[0] === S.language)?.[1] || S.language);
  const f = $('settingsForm');
  for (const el of f.elements) {
    if (!el.name || !(el.name in S)) continue;
    if (el.type === 'checkbox') el.checked = !!S[el.name]; else el.value = S[el.name] ?? '';
  }
  renderLangPick();
  loadDevices();
  desk?.win('protect', S.hide_from_screen_share);
}
// ------------------------------------------------------------ device pickers (Settings) + devices in use (Live tab)
async function loadDevices() {
  try {
    const d = await api('/api/devices');
    document.querySelectorAll('.devsel').forEach(sel => {
      const kind = sel.dataset.kind, def = kind === 'mics' ? d.default_mic : d.default_speaker;
      const cur = S[sel.name] || '';
      const names = d[kind] || [];
      sel.innerHTML = `<option value="">Windows default (${esc(def || 'none')})</option>` +
        names.map(n => `<option value="${esc(n)}">${esc(n)}</option>`).join('') +
        (cur && !names.includes(cur) ? `<option value="${esc(cur)}">${esc(cur)} (not connected)</option>` : '');
      sel.value = cur;
    });
  } catch { /* backend not ready yet: pickers stay empty, the defaults are used */ }
}
function showDevices(devs) {
  const el = $('devLine'); if (!el) return;
  if (!devs || !Object.keys(devs).length) { el.classList.add('hidden'); return; }
  const fmt = d => `${esc(d.name || '?')}${d.rate ? ` · ${d.rate / 1000} kHz ${d.channels} ch` : ''}`;
  el.innerHTML = (devs.mic ? `🎤 ${fmt(devs.mic)}` : '') + (devs.mic && devs.system ? ' &nbsp;|&nbsp; ' : '') +
    (devs.system ? `🔊 ${fmt(devs.system)}` : '');
  el.classList.remove('hidden');
}

// ------------------------------------------------------------ My voice + audio check
async function refreshMyVoice() {
  try {
    const r = await api('/api/my-voice');
    $('myVoiceState').textContent = r.enrolled ? `recorded ✓ (${r.seconds} s of speech)` : 'not recorded';
  } catch { $('myVoiceState').textContent = ''; }
}
$('myVoiceRec').onclick = async () => {
  const b = $('myVoiceRec'); b.disabled = true; b.textContent = '● Recording… read aloud';
  try {
    const r = await post('/api/my-voice/record', { seconds: 15 });
    toast(r.ok ? `Voice recorded (${r.speech_seconds} s of speech)` : r.error, 5000);
  } catch (e) { toast('Could not record: ' + e.message, 5000); }
  b.disabled = false; b.textContent = '● Record my voice (15 s)'; refreshMyVoice();
};
$('myVoiceDel').onclick = async () => { await api('/api/my-voice', { method: 'DELETE' }); refreshMyVoice(); };
$('diagRun').onclick = async () => {
  const b = $('diagRun'), out = $('diagOut'); b.disabled = true; out.textContent = 'Recording 10 s…';
  try {
    const m = await post('/api/diagnostics/check', { scenario: $('diagScenario').value, seconds: 10 });
    const row = (n, x) => x ? `<div><b>${n}</b>: speech ${x.speech_pct ?? '?'}% · voice ${x.speech_level_dbfs ?? '?'} dBFS · ` +
      `background ${x.noise_floor_dbfs ?? '?'} dBFS · SNR ${x.snr_db ?? '?'} dB · clipping ${x.clipping_pct}%</div>` : '';
    out.innerHTML = row('Microphone', m.mic) + row('Meeting audio', m.system) +
      (m.echo ? `<div><b>Echo</b>: ${m.echo.mic_hears_speakers ? 'the microphone hears the speakers' : 'none'} ` +
        `(score ${m.echo.score}, ${m.echo.delay_ms} ms)</div>` : '') +
      (m.overlap_pct !== undefined ? `<div><b>Both at once</b>: ${m.overlap_pct}% of the time</div>` : '') +
      Object.entries(m.devices || {}).map(([s, d]) => `<div><b>${s === 'mic' ? 'Microphone device' : 'Meeting audio device'}</b>: ` +
        `${esc(d.name)}${d.rate ? ` (${d.rate / 1000} kHz, ${d.channels} ch)` : ''} · audio lost: ${d.dropouts || 0}×</div>`).join('') +
      Object.entries(m.recognised || {}).map(([s, t]) => `<div><b>Recognised (${s === 'mic' ? 'microphone' : 'meeting audio'})</b>: “${esc(t)}”</div>`).join('') +
      `<div>➜ ${m.advice.map(esc).join('<br>➜ ')}</div><div>Saved: ${esc(m.files.join(', '))}</div>` +
      (m.errors?.length ? `<div>⚠ ${esc(m.errors.join('; '))}</div>` : '');
  } catch (e) { out.textContent = 'Check failed: ' + e.message; }
  b.disabled = false;
};
refreshMyVoice();

async function compareMics(scenario, btn) {
  const out = $('cmpOut'), label = btn.textContent; btn.disabled = true;
  btn.textContent = scenario === 'me' ? 'Recording… speak now' : 'Recording… stay quiet';
  try {
    const r = await post('/api/diagnostics/compare-mics', { scenario, seconds: 10 });
    const iso = r.isolation_db || {};
    out.innerHTML = `<table><tr><th>Microphone</th><th>speech</th><th>voice dBFS</th><th>background</th><th>SNR</th>` +
      `<th>clip</th>${r.isolation_db ? '<th>you vs nearby</th>' : ''}${scenario === 'me' ? '<th>recognised</th>' : ''}</tr>` +
      Object.entries(r.mics).map(([n, m]) => m.no_signal ? `<tr><td>${esc(n)}</td><td colspan="7">⚠ ${esc(m.no_signal)}</td></tr>` :
        `<tr><td>${esc(n)}${m.windows_default ? ' (default)' : ''}${n === r.recommended ? ' ⭐' : ''}</td>` +
        `<td>${m.speech_pct ?? '?'}%</td><td>${m.speech_level_dbfs ?? '-'}</td><td>${m.noise_floor_dbfs ?? '-'}</td>` +
        `<td>${m.snr_db ?? '-'}</td><td>${m.clipping_pct}%</td>` +
        (r.isolation_db ? `<td>${n in iso ? (iso[n] === null ? 'room not heard' : iso[n] + ' dB') : '-'}</td>` : '') +
        (scenario === 'me' ? `<td>${esc(m.recognised || '')}</td>` : '') + '</tr>').join('') + '</table>' +
      (r.recommended ? `<div>⭐ Recommended: <b>${esc(r.recommended)}</b> ` +
        `<button type="button" class="small" id="cmpUse">Use this microphone</button></div>` : '') +
      (r.isolation_db ? '' : scenario === 'me' ? '<div>Now press "2. Someone near me speaks" to measure room voices.</div>' : '') +
      (r.errors?.length ? `<div>⚠ ${esc(r.errors.join('; '))}</div>` : '');
    if (r.recommended) $('cmpUse').onclick = async () => {
      S = await api('/api/settings', { method: 'PUT', body: JSON.stringify({ mic_device: r.recommended }) });
      applySettings(); toast('Microphone set: ' + r.recommended, 3500);
    };
  } catch (e) { out.textContent = 'Comparison failed: ' + e.message; }
  btn.disabled = false; btn.textContent = label;
}
$('cmpMe').onclick = () => compareMics('me', $('cmpMe'));
$('cmpNear').onclick = () => compareMics('nearby', $('cmpNear'));

// "Meeting languages" checkboxes <-> hidden settings field "languages" (comma separated, English first)
const MEETING_LANGS = [['en', 'English'], ['ta', 'Tamil'], ['hi', 'Hindi'], ['te', 'Telugu'], ['kn', 'Kannada'],
  ['ml', 'Malayalam'], ['bn', 'Bengali'], ['mr', 'Marathi'], ['gu', 'Gujarati'], ['pa', 'Punjabi']];
function renderLangPick() {
  const box = $('langPick'), hidden = $('settingsForm').elements.languages; if (!box || !hidden) return;
  const on = new Set((S.languages || 'en,ta').split(',').map(x => x.trim()));
  box.innerHTML = MEETING_LANGS.map(([c, n]) =>
    `<label class="check"><input type="checkbox" data-lang="${c}" ${on.has(c) ? 'checked' : ''}> ${n}</label>`).join('');
  const sync = () => {
    const picked = MEETING_LANGS.map(([c]) => c).filter(c => box.querySelector(`[data-lang="${c}"]`).checked);
    hidden.value = (picked.length ? picked : ['en']).join(',');
  };
  box.querySelectorAll('input').forEach(i => i.onchange = sync);
  sync();
}
$('settingsForm').onsubmit = async e => {
  e.preventDefault();
  const body = {};
  for (const el of e.target.elements) if (el.name) body[el.name] = el.type === 'checkbox' ? el.checked : el.value.trim();
  S = await api('/api/settings', { method: 'PUT', body: JSON.stringify(body) });
  applySettings(); $('savedMsg').textContent = 'Saved ✓'; setTimeout(() => $('savedMsg').textContent = '', 2000);
};
function prefs() { try { return JSON.parse(localStorage.getItem('lmc-prefs') || '{}'); } catch { return {}; } }
function beep() {
  try {
    const ctx = new AudioContext(), o = ctx.createOscillator(), g = ctx.createGain();
    o.connect(g); g.connect(ctx.destination); o.frequency.value = 880;
    g.gain.setValueAtTime(0.0001, ctx.currentTime);
    g.gain.exponentialRampToValueAtTime(0.15, ctx.currentTime + 0.02);
    g.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + 0.35);
    o.start(); o.stop(ctx.currentTime + 0.4); o.onended = () => ctx.close();
  } catch {}
}
// Theme: auto (follows Windows light/dark), light, dark, hc (high contrast)
const darkQuery = window.matchMedia('(prefers-color-scheme: dark)');
function themeChoice(p = prefs()) { return p.theme || (p.light === true ? 'light' : 'auto'); }   // "light" = old setting
function applyTheme(choice = themeChoice()) {
  const t = choice === 'auto' ? (darkQuery.matches ? 'dark' : 'light') : choice;
  document.documentElement.dataset.theme = t;
  desk?.win('theme', t);
}
darkQuery.addEventListener('change', () => { if (themeChoice() === 'auto') applyTheme('auto'); });
function loadLocalPrefs() {
  const p = prefs();
  const fs = p.fontSize || 18, op = p.opacity || 100;
  $('fontSize').value = fs; $('opacity').value = op; $('themeSel').value = themeChoice(p);
  $('alertSound').checked = p.alertSound !== false;
  $('cleanView').checked = $('dClean').checked = p.cleanView !== false;
  document.documentElement.style.setProperty('--fs', fs + 'px');
  applyTheme(themeChoice(p));
  desk?.win('opacity', op / 100);
}
function saveLocalPrefs() {
  const p = { ...prefs(), fontSize: +$('fontSize').value, opacity: +$('opacity').value, theme: $('themeSel').value, alertSound: $('alertSound').checked };
  try { localStorage.setItem('lmc-prefs', JSON.stringify(p)); } catch {}
  loadLocalPrefs();
}
['fontSize', 'opacity', 'themeSel', 'alertSound'].forEach(id => $(id).addEventListener('input', saveLocalPrefs));
['cleanView', 'dClean'].forEach(id => $(id).addEventListener('change', e => {
  try { localStorage.setItem('lmc-prefs', JSON.stringify({ ...prefs(), cleanView: e.target.checked })); } catch {}
  loadLocalPrefs();
  if (lines.length) renderLive();
  if (detailMeeting) renderDetail();
}));

// ------------------------------------------------------------ built-in AI engine status (Settings)
let aiPrev = null, aiPrevModel = null;
function renderAi(st) {
  if (!st) return;
  renderModelCards(st);
  $('aiDot').className = 'aidot ' + st.state;
  $('aiMsg').textContent = st.message || '';
  const downloading = st.state === 'downloading' && st.progress != null;
  $('aiBar').classList.toggle('hidden', !downloading);
  $('aiBarFill').style.width = (st.progress || 0) + '%';
  const btn = $('aiDownload');
  btn.classList.toggle('hidden', !['needs_download', 'error'].includes(st.state));
  btn.textContent = st.state === 'error' ? 'Retry' : 'Download now';
  if (aiPrev === 'downloading' && st.state === 'ready') toast('✨ AI summaries are ready', 4000);
  else if (st.state === 'ready' && aiPrevModel && st.model !== aiPrevModel && st.models?.[st.model])
    toast(`✨ Switched to ${st.models[st.model].tier}: ${st.models[st.model].name}`, 4000);
  aiPrev = st.state;
  if (st.state === 'ready') aiPrevModel = st.model;
}
// Model cards: Fast (in use) / Better / Best, each with "Download & switch"
let aiLast = null;
function renderModelCards(update) {
  // live updates carry only what changed (no model list / RAM): merge into the last full status
  const st = aiLast = { ...(aiLast || {}), ...update,
                        models: update.models || aiLast?.models, ram_gb: update.ram_gb ?? aiLast?.ram_gb,
                        upgrade: 'upgrade' in update ? update.upgrade : aiLast?.upgrade };
  const box = $('aiModels'); if (!st.models) return;
  const active = st.state === 'ready' ? st.model : (st.model || S.ai_model);
  const up = st.upgrade && st.upgrade.model ? st.upgrade : null;
  $('aiRam').textContent = st.ram_gb ? `This PC: ${st.ram_gb} GB RAM` : '';
  box.innerHTML = Object.entries(st.models).map(([id, m]) => {
    const isActive = id === active, isUp = up && up.model === id;
    const tooSmall = st.ram_gb && st.ram_gb + 1 < m.ram_gb;          // 15.7 GB counts as 16
    const stars = '★'.repeat(m.quality) + '☆'.repeat(4 - m.quality);
    let action;
    if (isActive) action = `<span class="badge-on">${st.state === 'ready' ? '✓ In use' : '● ' + esc(st.state === 'downloading' ? 'Downloading' : 'Starting')}</span>`;
    else if (isUp && up.state === 'downloading') action = `<button type="button" data-cancel>Cancel</button>`;
    else action = `<button type="button" class="${m.quality > ((st.models[active] || {}).quality || 0) ? 'primary' : ''}" data-up="${esc(id)}" ${up && up.state === 'downloading' ? 'disabled' : ''}>`
                + `${m.quality > ((st.models[active] || {}).quality || 0) ? '⬇ Download & switch' : 'Switch back'}</button>`;
    return `<div class="aim ${isActive ? 'active' : ''} ${isUp ? 'busy' : ''}">
      <div class="t">${esc(m.tier)} <small>· ${esc(m.name)}</small></div>${action}
      <div class="d">${esc(m.about)}</div>
      <div class="meta"><span class="stars" title="Summary quality">${stars}</span><span>${esc(m.size)} download</span><span>${esc(m.speed)}</span><span>needs ${m.ram_gb} GB RAM</span></div>
      ${tooSmall && !isActive ? `<div class="warn">⚠ This PC has ${st.ram_gb} GB RAM. This model needs about ${m.ram_gb} GB, so it may be very slow while captioning.</div>` : ''}
      ${isUp ? `<div class="aibar"><i style="width:${up.progress || 0}%"></i></div><div class="pmsg">${esc(up.message || '')} · the current model keeps working meanwhile</div>` : ''}
    </div>`;
  }).join('');
  box.querySelectorAll('[data-up]').forEach(b => b.onclick = async () => {
    const m = st.models[b.dataset.up];
    const warn = st.ram_gb && st.ram_gb + 1 < m.ram_gb ? `\n\n⚠ This PC has only ${st.ram_gb} GB RAM. It may be very slow.` : '';
    if (!confirm(`Download "${m.tier}: ${m.name}" (${m.size})?\n\nThe current model keeps working while it downloads. When it's ready, the app switches to it and removes the old model to free space.${warn}`)) return;
    try { renderAi(await post('/api/ai/upgrade', { model: b.dataset.up })); } catch (e) { toast('Could not start the download: ' + e.message, 4000); }
  });
  box.querySelector('[data-cancel]')?.addEventListener('click', async () => { renderAi(await post('/api/ai/cancel')); });
}

$('aiDownload').onclick = async () => { $('aiDownload').disabled = true; try { renderAi(await post('/api/ai/download')); } finally { $('aiDownload').disabled = false; } };

// ------------------------------------------------------------ assistant: Ask the meeting + Catch me up
function createAssistant(root, getMid, capsEl) {
  root.innerHTML = `
    <div class="chips">
      <button data-min="5">⏪ Catch me up: 5 min</button><button data-min="10">10 min</button>
      <button data-q="What questions or requests were directed at me?">❓ Asked of me?</button>
      <button class="x" title="Close">✕</button>
    </div>
    <div class="msgs"><div class="msg a">Ask anything about this meeting, e.g. <i>"What did the client say about the deadline?"</i></div></div>
    <form><input placeholder="Ask about the meeting…" autocomplete="off" maxlength="500"><button class="primary">Ask</button></form>`;
  const msgs = root.querySelector('.msgs'), input = root.querySelector('input'), sendBtn = root.querySelector('form button');
  let history = [], busy = false;

  function linkify(text) {   // [00:12:30] -> clickable, scrolls the transcript to that moment
    return esc(text).replace(/\[(\d{1,2}:\d{2}:\d{2})\]/g, (_, ts) => `<button class="ts" data-ts="${ts}">${ts}</button>`);
  }
  function jump(ts) {
    const toSec = t => t.split(':').reduce((a, b) => a * 60 + +b, 0), target = toSec(ts);
    let best = null;
    capsEl.querySelectorAll('.line[data-ts]').forEach(el => { if (toSec(el.dataset.ts) <= target + 1) best = el; });
    if (!best) return toast('Line not shown (filter on?)');
    best.scrollIntoView({ block: 'center', behavior: 'smooth' });
    best.classList.add('jump'); setTimeout(() => best.classList.remove('jump'), 2000);
  }
  msgs.addEventListener('click', e => { if (e.target.classList.contains('ts')) jump(e.target.dataset.ts); });

  function bubble(cls, html) {
    const d = document.createElement('div'); d.className = 'msg ' + cls; d.innerHTML = html;
    msgs.appendChild(d); msgs.scrollTop = msgs.scrollHeight; return d;
  }
  async function run(label, path, body, saveQ) {
    const mid = getMid();
    if (!mid) return toast('Start captions or open a meeting first');
    if (busy) return;
    busy = true; sendBtn.disabled = true;
    bubble('q', esc(label));
    const wait = bubble('a wait', 'Thinking…');
    try {
      const r = await post(`/api/meetings/${mid}/${path}`, body);
      wait.className = 'msg a';
      wait.innerHTML = linkify(r.answer) + `<small>${esc(r.engine || '')}</small>`;
      if (saveQ) history.push({ q: saveQ, a: r.answer });
    } catch (e) { wait.className = 'msg a'; wait.textContent = 'Failed: ' + e.message; }
    finally { busy = false; sendBtn.disabled = false; msgs.scrollTop = msgs.scrollHeight; }
  }
  root.querySelector('form').onsubmit = e => {
    e.preventDefault(); const q = input.value.trim(); if (!q) return;
    input.value = ''; run(q, 'ask', { question: q, history }, q);
  };
  root.querySelectorAll('[data-min]').forEach(b => b.onclick = () =>
    run(`What did I miss in the last ${b.dataset.min} minutes?`, 'catchup', { minutes: +b.dataset.min }));
  root.querySelectorAll('[data-q]').forEach(b => b.onclick = () => run(b.dataset.q, 'ask', { question: b.dataset.q, history }, b.dataset.q));
  root.querySelector('.x').onclick = () => root.classList.add('hidden');
  return {
    toggle() { root.classList.toggle('hidden'); if (!root.classList.contains('hidden')) input.focus(); },
    reset() { history = []; msgs.innerHTML = '<div class="msg a">Ask anything about this meeting.</div>'; },
  };
}
const liveAssist = createAssistant($('liveAssist'), () => meeting?.id, $('caps'));
const historyAssist = createAssistant($('historyAssist'), () => detailMeeting?.id, $('dCaps'));
$('assistBtn').onclick = () => liveAssist.toggle();
$('dAssistBtn').onclick = () => historyAssist.toggle();

// ------------------------------------------------------------ history
let detailMeeting = null;
async function loadHistory() {
  const list = $('historyList'); const q = $('searchBox').value.trim();
  if (q.length >= 2) {
    const hits = await api('/api/search?q=' + encodeURIComponent(q));
    list.innerHTML = hits.length ? '' : '<div class="empty">No matches</div>';
    hits.forEach(h => {
      const d = document.createElement('div'); d.className = 'item';
      d.innerHTML = `<small>${esc(h.title)} · ${esc(h.ts)} · ${esc(h.who)}</small><div class="hit">${lineEl({ ...h, id: -1 }, { highlight: q }).querySelector('.text').innerHTML}</div>`;
      d.onclick = () => openMeeting(h.meeting_id, q); list.appendChild(d);
    });
    return;
  }
  const ms = await api('/api/meetings');
  list.innerHTML = ms.length ? '' : '<div class="empty">No meetings yet</div>';
  ms.forEach(m => {
    const d = document.createElement('div'); d.className = 'item';
    d.innerHTML = `<b>${esc(m.title)}</b><small>${esc(m.duration)} · ${m.lines} lines${m.bookmarks ? ` · ⭐${m.bookmarks}` : ''}` +
      `${m.languages.length ? ' · ' + esc(m.languages.join(', ')) : ''}${m.has_summary ? ' · ✨' : ''}</small>`;
    d.onclick = () => openMeeting(m.id); list.appendChild(d);
  });
}
async function openMeeting(id, highlight) {
  detailMeeting = await api('/api/meetings/' + id);
  $('historyList').classList.add('hidden'); $('detail').classList.remove('hidden');
  $('searchBox').parentElement.classList.add('hidden');
  $('detailTitle').value = detailMeeting.title; $('dOnlyStars').checked = false;
  historyAssist.reset(); $('historyAssist').classList.add('hidden');
  renderSummary($('dSummaryBox'), detailMeeting.summary);
  renderDetail(highlight);
}
function renderDetail(highlight) {
  const box = $('dCaps'); box.innerHTML = '';
  renderCaps(box, detailMeeting.lines, { meetingId: detailMeeting.id, highlight, onlyStars: $('dOnlyStars').checked });
  if (!highlight) box.scrollTop = 0;
  renderSpeakerBar($('dSpeakers'), detailMeeting.lines, detailMeeting.id);
  if (highlight) box.querySelector('mark')?.scrollIntoView({ block: 'center' });
}
$('dOnlyStars').onchange = () => renderDetail();
$('backBtn').onclick = () => { $('detail').classList.add('hidden'); $('historyList').classList.remove('hidden'); $('searchBox').parentElement.classList.remove('hidden'); loadHistory(); };
$('detailTitle').onchange = async () => { await api('/api/meetings/' + detailMeeting.id, { method: 'PATCH', body: JSON.stringify({ title: $('detailTitle').value }) }); toast('Renamed'); };
$('deleteBtn').onclick = async () => {
  if (!confirm('Delete this meeting transcript permanently?')) return;
  await api('/api/meetings/' + detailMeeting.id, { method: 'DELETE' }); $('backBtn').click(); toast('Deleted');
};
$('dCopy').onclick = () => copyText(transcriptText(detailMeeting.lines));
$('dExport').onclick = () => exportMeeting(detailMeeting, $('dFmt').value);
$('dSummary').onclick = () => makeSummary(detailMeeting.id, $('dSummaryBox'), $('dSummary'));
let searchT; $('searchBox').oninput = () => { clearTimeout(searchT); searchT = setTimeout(loadHistory, 250); };
$('folderBtn').onclick = () => desk ? desk.openFolder() : toast('Transcripts are in the project "transcripts" folder');

// ------------------------------------------------------------ wiring
$('lang').innerHTML = LANGS.map(([v, n]) => `<option value="${v}">${n}</option>`).join('');
document.querySelectorAll('.tab').forEach(t => t.onclick = () => {
  document.querySelectorAll('.tab').forEach(x => x.classList.toggle('active', x === t));
  document.querySelectorAll('.panel').forEach(p => p.classList.toggle('active', p.id === 'tab-' + t.dataset.tab));
  if (t.dataset.tab === 'history') loadHistory();
  if (t.dataset.tab === 'settings') loadVoices();
});
$('startBtn').onclick = () => running ? stopCaptions() : startCaptions();
$('bookmarkBtn').onclick = bookmark;
$('detectDismiss').onclick = () => $('detectBanner').classList.add('hidden');
$('copyBtn').onclick = () => copyText(transcriptText(lines));
$('exportBtn').onclick = () => exportMeeting(meeting, $('exportFmt').value);
$('summaryBtn').onclick = () => makeSummary(meeting?.id, $('summaryBox'), $('summaryBtn'));
$('lang').onchange = () => { $('langBadge').textContent = $('lang').selectedOptions[0].text.replace('🌐 ', ''); };
$('minBtn').onclick = () => desk?.win('minimize');
desk?.version?.().then(v => { $('appVersion').textContent = `Live Captions version ${v}`; });
$('maxBtn').onclick = () => desk?.win('maximize');                // toggles maximize / restore
desk?.onMaximized?.(on => {
  document.body.classList.toggle('maximized', on);
  $('maxBtn').title = on ? 'Restore down' : 'Maximize';
});
$('closeBtn').onclick = () => { if (running && !confirm('Captions are running. Stop and quit?')) return; desk ? desk.win('close') : window.close(); };
$('pinBtn').onclick = () => { const on = !$('pinBtn').classList.contains('on'); $('pinBtn').classList.toggle('on', on); desk?.win('pin', on); };
if (!desk) document.querySelector('.winbtns').classList.add('hidden');
desk?.onShortcut(name => {
  if (name === 'bookmark') bookmark();
  if (name === 'toggle') $('startBtn').click();
  if (name === 'assist') { document.querySelector('.tab[data-tab=live]').click(); liveAssist.toggle(); }
});
$('barBtn').onclick = () => desk?.win('mode', 'bar');
desk?.onHotkeysFailed(keys => toast('These shortcuts are used by another app: ' + keys.join(', '), 6000));
desk?.onBackendExit(code => setStatus('Engine stopped (code ' + code + '). Restart the app.'));
if ('Notification' in window && Notification.permission === 'default') Notification.requestPermission();

loadLocalPrefs();
connect();
