'use strict';
// Subtitle bar: movie-style live captions at the bottom of the screen.
const $ = id => document.getElementById(id);
const desk = window.desktop || null;
const bar = $('bar'), linesEl = $('lines');
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const SPK_COLORS = ['#60a5fa', '#f59e0b', '#c084fc', '#2dd4bf', '#fb7185', '#a3e635', '#f472b6', '#38bdf8'];
function spkColor(l) {
  const sid = l.speaker || (l.source === 'mic' ? 'you' : 'others');
  if (sid === 'you' || sid === 'mic') return '#4ade80';
  if (sid === 'others') return '#38bdf8';
  const n = parseInt(String(sid).replace(/\D/g, ''), 10) || 0;
  return SPK_COLORS[(n - 1 + SPK_COLORS.length) % SPK_COLORS.length];
}

// ------------------------------------------------------------ prefs (shared origin with the main window)
const DEF = { fs: 28, lines: 2, width: 0.7, bg: 0.72, show: 'both', locked: false };
let P = { ...DEF };
try { P = { ...DEF, ...JSON.parse(localStorage.getItem('lmc-bar') || '{}') }; } catch {}
const saveP = () => { try { localStorage.setItem('lmc-bar', JSON.stringify(P)); } catch {} };
const SHOW_LABEL = { both: 'Both', en: 'EN only', orig: 'Original' };

function applyP() {
  document.documentElement.style.setProperty('--fs', P.fs + 'px');
  document.documentElement.style.setProperty('--bg', P.bg);
  $('linesBtn').textContent = `≡ ${P.lines}`;
  $('widthBtn').textContent = `⟷ ${Math.round(P.width * 100)}%`;
  $('showBtn').textContent = SHOW_LABEL[P.show];
  document.body.classList.toggle('locked', P.locked);
  $('lockBtn').classList.toggle('on', P.locked);
  desk?.bar('ignore', P.locked);
  render();
}
const cycle = (arr, v) => arr[(arr.indexOf(v) + 1) % arr.length];
$('fMinus').onclick = () => { P.fs = Math.max(14, P.fs - 3); saveP(); applyP(); };
$('fPlus').onclick = () => { P.fs = Math.min(64, P.fs + 3); saveP(); applyP(); };
$('linesBtn').onclick = () => { P.lines = cycle([1, 2, 3], P.lines); saveP(); applyP(); };
$('widthBtn').onclick = () => { P.width = cycle([0.5, 0.7, 0.9, 1], P.width); saveP(); applyP(); desk?.bar('width', P.width); };
$('bgBtn').onclick = () => { P.bg = cycle([0.45, 0.72, 0.9], P.bg); saveP(); applyP(); };
$('showBtn').onclick = () => { P.show = cycle(['both', 'en', 'orig'], P.show); saveP(); applyP(); };
$('lockBtn').onclick = () => { P.locked = true; saveP(); applyP(); bar.classList.remove('hover'); };
$('panelBtn').onclick = () => desk?.bar('panel');

// Locked = click-through. Mouse moves are still forwarded, so hovering shows a small unlock button.
$('unlock').onmouseenter = () => desk?.bar('ignore', false);
$('unlock').onmouseleave = () => { if (P.locked) desk?.bar('ignore', true); };
$('unlock').onclick = () => { P.locked = false; saveP(); applyP(); };
// Hover = the mouse is anywhere over the subtitle window (captions OR the toolbar above them).
// Two sources: the page itself, and the main process (which also sees the mouse over the drag grip and
// while the bar is click-through). Hiding waits a moment, so moving from the captions up to the
// toolbar never makes the toolbar disappear.
let domIn = false, mainIn = false, hideTimer = null;
function setHover(on) {
  bar.classList.toggle('hover', on); updateIdle(); reportUnlock();
}
function syncHover() {
  const on = domIn || mainIn;
  clearTimeout(hideTimer);
  if (on) setHover(true);
  else hideTimer = setTimeout(() => setHover(false), 700);
}
document.documentElement.addEventListener('mouseenter', () => { domIn = true; syncHover(); });
document.documentElement.addEventListener('mouseleave', () => { domIn = false; syncHover(); });
document.addEventListener('mousemove', () => { if (!domIn) { domIn = true; syncHover(); } });
desk?.onBarHover(on => { mainIn = on; syncHover(); });
function reportUnlock() {
  if (!P.locked) return;
  const r = $('unlock').getBoundingClientRect();
  desk?.bar('unlock-rect', { x: r.left, y: r.top, w: r.width, h: r.height });
}

// ------------------------------------------------------------ captions
let running = false, finals = [], partial = null, lastAt = 0;

function lineHTML(l, cls = '') {
  const kws = l.alerts || [];
  const hl = s => {
    let h = esc(s);
    for (const k of kws) h = h.replace(new RegExp(`(?<![\\w>])${k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}(?!\\w)`, 'gi'), m => `<mark>${m}</mark>`);
    return h;
  };
  let main = l.text, sub = '';
  if (l.translation && P.show === 'en') main = l.translation;
  if (l.translation && P.show === 'both') sub = `<span class="tr">${hl(l.translation)}</span>`;
  return `<div class="ln ${cls} ${kws.length ? 'alert' : ''}"><span class="who" style="color:${spkColor(l)}">${esc(TV.whoLabel(l))}</span>` +
    `<span class="txt">${hl(main)}</span>${sub}</div>`;
}

function render() {
  let html = '';
  if (!running && !finals.length) {
    html = `<div class="msg">Captions are off · <kbd>Ctrl+Alt+S</kbd> start · <kbd>Ctrl+Alt+T</kbd> full window</div>`;
  } else {
    // start-time order; with the main window's clean view on, the microphone's copy of meeting-audio speech is hidden
    let clean = true;
    try { clean = JSON.parse(localStorage.getItem('lmc-prefs') || '{}').cleanView !== false; } catch {}
    const ids = new Set(finals.map(l => l.id));
    const list = TV.sortLines(finals).filter(l => !(clean && l.dup?.kind === 'full' && ids.has(l.dup.of)));
    const show = list.slice(-(partial ? Math.max(1, P.lines - 1) : P.lines));
    html = show.map((l, i) => lineHTML(l, i < show.length - 1 || partial ? 'old' : '')).join('');
    if (partial) html += lineHTML(partial, 'partial');
    if (!html) html = `<div class="msg">Listening…</div>`;
  }
  linesEl.innerHTML = html;
  updateIdle();
  requestAnimationFrame(() => { desk?.bar('height', bar.offsetTop + bar.offsetHeight + 4); reportUnlock(); });
}

// fade out after a quiet spell so the bar doesn't cover the meeting
function updateIdle() {
  const quiet = running && !partial && Date.now() - lastAt > 12000;
  bar.classList.toggle('idle', quiet);
  bar.style.opacity = quiet && !bar.classList.contains('hover') ? (P.locked ? '0' : '0.3') : '';
}
setInterval(updateIdle, 1000);

function handle(m) {
  switch (m.type) {
    case 'hello':
      running = !!m.running;
      finals = (m.meeting?.lines || []).filter(l => l.type === 'caption').slice(-10);
      lastAt = Date.now(); render(); break;
    case 'started': running = true; finals = []; partial = null; lastAt = Date.now(); render(); break;
    case 'stopped': running = false; partial = null; render(); break;
    case 'caption':
      finals.push(m.line); finals = finals.slice(-10);
      if (partial && partial.source === m.line.source) partial = null;
      lastAt = Date.now(); render(); break;
    case 'line_update': {                       // the sentence grew: replace it in place
      const i = finals.findIndex(l => l.id === m.line.id);
      if (i >= 0) { finals[i] = m.line; lastAt = Date.now(); render(); }
      break;
    }
    case 'partial': partial = m; lastAt = Date.now(); render(); break;
    case 'partial_clear': if (partial && partial.source === m.source) { partial = null; render(); } break;
    case 'speakers': {
      const byId = new Map(m.lines.map(x => [x.id, x]));
      finals.forEach(l => { const u = byId.get(l.id); if (u) { l.who = u.who; l.speaker = u.speaker; } });
      render(); break;
    }
  }
}

function connect() {
  const ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onmessage = ev => handle(JSON.parse(ev.data));
  ws.onclose = () => setTimeout(connect, 1500);
}
applyP();
connect();
