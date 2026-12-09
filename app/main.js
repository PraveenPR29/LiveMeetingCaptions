// Live Meeting Captions: Electron shell (floating always-on-top window + Python backend)
const { app, BrowserWindow, ipcMain, globalShortcut, dialog, screen, Menu } = require('electron');
const { spawn } = require('child_process');
const path = require('path');
const fs = require('fs');

const API = 'http://127.0.0.1:8765';
// Installed: bundled Python + backend live in resources/, user data in %LOCALAPPDATA%\LiveMeetingCaptions.
// Development: the project's .venv, and data stays in the project folder.
const PACKAGED = app.isPackaged;
const ROOT = PACKAGED ? path.join(process.env.LOCALAPPDATA || app.getPath('userData'), 'LiveMeetingCaptions')
                      : path.resolve(__dirname, '..');
const PY = PACKAGED ? path.join(process.resourcesPath, 'python', 'python.exe')
                    : path.join(ROOT, 'backend', '.venv', 'Scripts', 'python.exe');
const BACKEND_DIR = PACKAGED ? path.join(process.resourcesPath, 'backend') : path.join(ROOT, 'backend');
// Built-in AI engine (bundled Ollama runtime). Dev: use an installed Ollama if there is one.
const AI_EXE = PACKAGED ? path.join(process.resourcesPath, 'ollama', 'ollama.exe')
                        : path.join(process.env.LOCALAPPDATA || '', 'Programs', 'Ollama', 'ollama.exe');
const AI_URL = 'http://127.0.0.1:11435';                      // private port: never clashes with a user's own Ollama
let aiEngine = null;
// Offline edition: speech, speaker and AI models are bundled in resources\offline-models (no downloads)
const OFFLINE_MODELS = PACKAGED ? path.join(process.resourcesPath, 'offline-models') : null;
const IS_OFFLINE = !!OFFLINE_MODELS && fs.existsSync(path.join(OFFLINE_MODELS, 'ai-models'));
const ICON = path.join(__dirname, 'build', 'icon.ico');
try { fs.mkdirSync(ROOT, { recursive: true }); } catch {}
let win = null, backend = null;
// own taskbar identity, so Windows shows our icon (not Electron's) and groups our windows together
app.setAppUserModelId('LiveMeetingCaptions');

async function backendUp() {
  try { return (await fetch(API + '/api/health')).ok; } catch { return false; }
}

async function aiUp() {
  try { return (await fetch(AI_URL + '/api/version')).ok; } catch { return false; }
}

// Start the private AI engine (headless `ollama serve`: no tray icon, own model folder, own port).
async function startAiEngine() {
  if (await aiUp()) return true;                          // e.g. left running by a previous crash
  if (!fs.existsSync(AI_EXE)) return false;
  const models = IS_OFFLINE ? path.join(OFFLINE_MODELS, 'ai-models') : path.join(ROOT, 'ai-models');
  try { fs.mkdirSync(models, { recursive: true }); } catch {}
  const log = fs.openSync(path.join(ROOT, 'ai-engine.log'), 'a');
  aiEngine = spawn(AI_EXE, ['serve'], {
    windowsHide: true, stdio: ['ignore', log, log],
    env: { ...process.env, OLLAMA_HOST: AI_URL.replace('http://', ''), OLLAMA_MODELS: models,
           OLLAMA_KEEP_ALIVE: '10m', OLLAMA_NUM_PARALLEL: '1', OLLAMA_MAX_LOADED_MODELS: '1' },
  });
  aiEngine.on('exit', () => { aiEngine = null; });
  return true;
}

async function startBackend() {
  const aiAvailable = await startAiEngine();
  if (await backendUp()) return;
  if (!fs.existsSync(PY)) {
    dialog.showErrorBox('Backend missing', (PACKAGED ? 'Please reinstall Live Captions.' : 'Run setup.bat first.') +
      '\nPython not found at:\n' + PY);
    app.quit(); return;
  }
  const log = fs.openSync(path.join(ROOT, 'backend.log'), 'a');
  const env = { ...process.env, LMC_UI_DIR: path.join(__dirname, 'ui'), PYTHONUTF8: '1' };
  if (PACKAGED) env.LMC_DATA_DIR = ROOT;
  if (aiAvailable) {
    env.LMC_LLM_URL = AI_URL;
    env.LMC_AI_MODELS_DIR = IS_OFFLINE ? path.join(OFFLINE_MODELS, 'ai-models') : path.join(ROOT, 'ai-models');
  }
  if (IS_OFFLINE) env.LMC_MODELS_DIR = path.join(OFFLINE_MODELS, 'models');
  backend = spawn(PY, ['main.py'], { cwd: BACKEND_DIR, env, windowsHide: true, stdio: ['ignore', log, log] });
  backend.on('exit', code => { backend = null; if (win && !app.isQuitting) win.webContents.send('backend-exit', code); });
  for (let i = 0; i < 90; i++) { if (await backendUp()) return; await new Promise(r => setTimeout(r, 500)); }
  dialog.showErrorBox('Backend did not start', 'See backend.log in:\n' + ROOT);
}

// After an update the UI files change: drop the window's cached copies once, so nobody sees an old screen.
async function clearCacheAfterUpdate() {
  try {
    const ui = path.join(__dirname, 'ui');
    const stamp = `${app.getVersion()}|` + fs.readdirSync(ui).map(f => `${f}:${fs.statSync(path.join(ui, f)).mtimeMs}`).join(',');
    const file = path.join(ROOT, '.ui-stamp');
    const old = fs.existsSync(file) ? fs.readFileSync(file, 'utf8') : '';
    if (old !== stamp) {
      await require('electron').session.defaultSession.clearCache();
      fs.writeFileSync(file, stamp);
    }
  } catch {}
}

// window colour before the page loads (Onyx: white in Windows light mode, near-black in dark mode)
const startBg = () => (require('electron').nativeTheme.shouldUseDarkColors ? '#0a0a0a' : '#ffffff');

function createWindow() {
  const { width, height } = screen.getPrimaryDisplay().workAreaSize;
  win = new BrowserWindow({
    width: 530, height: 640, minWidth: 340, minHeight: 220,
    x: width - 550, y: Math.max(20, height - 680),
    frame: false, alwaysOnTop: true, backgroundColor: startBg(), title: 'Live Meeting Captions', icon: ICON,
    webPreferences: { preload: path.join(__dirname, 'preload.js'), contextIsolation: true, nodeIntegration: false },
  });
  win.setAlwaysOnTop(true, 'floating');
  win.setContentProtection(true);          // hidden from screen sharing by default (setting can turn it off)
  const dark = require('electron').nativeTheme.shouldUseDarkColors;
  win.loadURL('data:text/html,' + encodeURIComponent(`<body style="margin:0;background:${startBg()};color:${dark ? '#a3a3a3' : '#737373'};` +
    `font:500 14px 'Segoe UI Variable Text','Segoe UI',sans-serif;display:grid;place-items:center;height:96vh">Starting caption engine…</body>`));
  startBackend().then(async () => {
    await clearCacheAfterUpdate();
    if (win) win.loadURL(API + '/ui/index.html');
  });
  win.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
  win.webContents.on('will-navigate', (e, url) => { if (!url.startsWith(API)) e.preventDefault(); });
  // keep the maximize / restore icon in sync (also when maximized by double-clicking the title bar or Win+Up)
  const sendMax = () => win && win.webContents.send('maximized', win.isMaximized());
  win.on('maximize', sendMax); win.on('unmaximize', sendMax);
  win.webContents.on('did-finish-load', sendMax);
}

// ---------------------------------------------------------------- subtitle bar (movie-style captions)
let barWin = null, mode = 'panel', protect = true;
const BAR_FILE = () => path.join(app.getPath('userData'), 'bar.json');
function loadBarBounds() {
  try { return JSON.parse(fs.readFileSync(BAR_FILE(), 'utf8')); } catch { return null; }
}
function saveBarBounds() {
  if (!barWin) return;
  const b = barWin.getBounds();
  try { fs.writeFileSync(BAR_FILE(), JSON.stringify({ x: b.x, bottom: b.y + b.height, width: b.width })); } catch {}
}
function createBar() {
  const wa = screen.getPrimaryDisplay().workArea;
  const saved = loadBarBounds();
  const width = saved?.width || Math.round(wa.width * 0.7), height = 120;
  const bottom = saved?.bottom || wa.y + wa.height - 40;
  barWin = new BrowserWindow({
    width, height, x: saved?.x ?? Math.round(wa.x + (wa.width - width) / 2), y: bottom - height,
    frame: false, transparent: true, resizable: false, skipTaskbar: true, focusable: false,
    hasShadow: false, alwaysOnTop: true, show: false, title: 'Live Captions — subtitles', icon: ICON,
    webPreferences: { preload: path.join(__dirname, 'preload.js'), contextIsolation: true, nodeIntegration: false },
  });
  barWin.setAlwaysOnTop(true, 'screen-saver');          // above full-screen meeting windows
  barWin.setVisibleOnAllWorkspaces(true);
  barWin.setContentProtection(protect);
  barWin.loadURL(API + '/ui/bar.html');
  barWin.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
  barWin.webContents.on('will-navigate', e => e.preventDefault());
  barWin.on('moved', saveBarBounds);
  barWin.on('closed', () => { barWin = null; });
}
function setMode(m) {
  mode = m;
  if (m === 'bar') {
    if (!barWin) {
      createBar();
      barWin.once('ready-to-show', () => mode === 'bar' && barWin.showInactive());
    } else {
      barWin.showInactive();
    }
    win?.hide();
  } else {
    barWin?.hide();
    barWin?.webContents.send('bar-hover', false);
    if (win) { win.show(); win.focus(); }
  }
  win?.webContents.send('mode', m);
}
// Mouse forwarding to click-through windows is unreliable on Windows, so watch the cursor here:
// tell the bar when it is hovered, and make only the 🔓 button clickable while locked.
let barLocked = false, barIgnore = false, unlockRect = null, barHover = false;
setInterval(() => {
  if (!barWin || !barWin.isVisible()) { barHover = false; return; }   // re-sync hover after hide/show
  const p = screen.getCursorScreenPoint(), b = barWin.getBounds();
  const inside = p.x >= b.x && p.x < b.x + b.width && p.y >= b.y && p.y < b.y + b.height;
  if (inside !== barHover) { barHover = inside; barWin.webContents.send('bar-hover', inside); }
  if (barLocked) {
    const r = unlockRect;
    const over = inside && r && p.x >= b.x + r.x - 4 && p.x < b.x + r.x + r.w + 4 && p.y >= b.y + r.y - 4 && p.y < b.y + r.y + r.h + 4;
    if (barIgnore !== !over) { barIgnore = !over; barWin.setIgnoreMouseEvents(barIgnore, { forward: true }); }
  }
}, 120);

function toggleVisible() {
  const w = mode === 'bar' ? barWin : win;
  if (!w) return;
  if (w.isVisible()) w.hide(); else w.showInactive();
}

// Portable/installed copy: on first run create Desktop + Start Menu shortcuts with our icon
// (the .exe keeps Electron's icon because editing it would break Smart App Control trust).
function ensureShortcuts() {
  if (!PACKAGED) return;
  const flag = path.join(ROOT, '.shortcuts-created');
  if (fs.existsSync(flag)) return;
  const { shell } = require('electron');
  const links = [
    path.join(app.getPath('desktop'), 'Live Captions.lnk'),
    path.join(app.getPath('appData'), 'Microsoft', 'Windows', 'Start Menu', 'Programs', 'Live Captions.lnk'),
  ];
  const opts = { target: process.execPath, cwd: path.dirname(process.execPath), icon: ICON, iconIndex: 0,
                 appUserModelId: 'LiveMeetingCaptions', description: 'Live captions for any meeting' };
  for (const l of links) {
    try {
      let op = 'create';
      if (fs.existsSync(l)) {
        if (shell.readShortcutLink(l).target === process.execPath) continue;
        op = 'replace';                                    // e.g. an old shortcut to the development copy
      }
      shell.writeShortcutLink(l, op, opts);
    } catch {}
  }
  try { fs.writeFileSync(flag, new Date().toISOString()); } catch {}
}

app.whenReady().then(() => {
  Menu.setApplicationMenu(null);
  ensureShortcuts();
  createWindow();
  // Ctrl+Alt combos: Ctrl+Shift+A/S/C/K are Teams call shortcuts and Ctrl+Shift+B/C/A are Chrome's
  const send = ch => win && win.webContents.send('shortcut', ch);
  const keys = {
    'CommandOrControl+Alt+S': () => send('toggle'),
    'CommandOrControl+Alt+B': () => send('bookmark'),
    'CommandOrControl+Alt+A': () => { setMode('panel'); send('assist'); },
    'CommandOrControl+Alt+T': () => setMode(mode === 'bar' ? 'panel' : 'bar'),
    'CommandOrControl+Alt+C': toggleVisible,
  };
  const logLine = m => { try { fs.appendFileSync(path.join(ROOT, 'app.log'), `${new Date().toISOString()} ${m}\n`); } catch {} };
  // note: while a Remote Desktop window has focus it captures Ctrl+Alt combos, so these won't fire
  const failed = Object.entries(keys).filter(([k, fn]) => !globalShortcut.register(k, () => {
    try { fn(); } catch (e) { logLine('hotkey error ' + e.stack); }
  })).map(([k]) => k);
  logLine(`hotkeys registered: ${Object.keys(keys).filter(k => !failed.includes(k)).join(', ') || 'none'}; failed: ${failed.join(', ') || 'none'}`);
  if (failed.length) win.webContents.on('did-finish-load', () => {
    if (win.webContents.getURL().startsWith(API)) win.webContents.send('hotkeys-failed', failed);
  });
});

ipcMain.handle('win', (_e, action, arg) => {
  if (!win) return;
  switch (action) {
    case 'minimize': win.minimize(); break;
    case 'maximize': if (win.isMaximized()) win.unmaximize(); else win.maximize(); break;
    case 'close': app.quit(); break;
    case 'pin': win.setAlwaysOnTop(!!arg, 'floating'); break;
    case 'opacity': win.setOpacity(Math.min(1, Math.max(0.3, Number(arg) || 1))); break;
    case 'protect': protect = !!arg; win.setContentProtection(protect); barWin?.setContentProtection(protect); break;
    case 'show': if (mode === 'panel') win.showInactive(); break;
    case 'flash': win.flashFrame(true); break;
    case 'theme': win.setBackgroundColor(arg === 'light' ? '#ffffff' : arg === 'hc' ? '#000000' : '#0a0a0a'); break;
    case 'mode': setMode(arg === 'bar' ? 'bar' : 'panel'); break;
  }
});

ipcMain.handle('bar', (_e, action, arg) => {
  if (!barWin) return;
  switch (action) {
    case 'height': {                                      // grow upwards, keep the bottom edge fixed
      const b = barWin.getBounds(), h = Math.max(36, Math.min(600, Math.round(arg)));
      if (h !== b.height) barWin.setBounds({ x: b.x, y: b.y + b.height - h, width: b.width, height: h });
      break;
    }
    case 'width': {                                       // arg = fraction of screen width
      const wa = screen.getDisplayMatching(barWin.getBounds()).workArea, b = barWin.getBounds();
      const w = Math.round(wa.width * Math.max(0.3, Math.min(1, arg)));
      barWin.setBounds({ x: Math.round(wa.x + (wa.width - w) / 2), y: b.y, width: w, height: b.height });
      saveBarBounds();
      break;
    }
    case 'ignore':                                        // locked = click-through
      barLocked = !!arg; barIgnore = barLocked; barWin.setIgnoreMouseEvents(barLocked, { forward: true }); break;
    case 'unlock-rect': unlockRect = arg; break;
    case 'panel': setMode('panel'); break;
    case 'drag-end': saveBarBounds(); break;
  }
});

ipcMain.handle('app-version', () => app.getVersion());

ipcMain.handle('save-file', async (_e, name, bytes) => {
  const ext = path.extname(name).slice(1);
  const { canceled, filePath } = await dialog.showSaveDialog(win, {
    defaultPath: path.join(app.getPath('documents'), name),
    filters: [{ name: ext.toUpperCase(), extensions: [ext] }],
  });
  if (canceled || !filePath) return null;
  fs.writeFileSync(filePath, Buffer.from(bytes));
  return filePath;
});

ipcMain.handle('open-folder', () => require('electron').shell.openPath(path.join(ROOT, 'transcripts')));

app.on('before-quit', () => { app.isQuitting = true; });
// End a process and its children (Ollama starts a model runner process that holds the model in RAM)
function killTree(child) {
  if (!child || child.exitCode !== null) return;
  try { require('child_process').spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true }); }
  catch { try { child.kill(); } catch {} }
}
let quitting = false;
app.on('will-quit', e => {
  globalShortcut.unregisterAll();
  if (quitting) return;
  quitting = true;
  e.preventDefault();                                       // finish saving the meeting first
  const stop = backend ? fetch(API + '/api/stop', { method: 'POST', headers: { 'x-lmc': '1' } }).catch(() => {})
                       : Promise.resolve();
  Promise.race([stop, new Promise(r => setTimeout(r, 8000))]).finally(() => {
    killTree(backend); killTree(aiEngine);
    app.quit();
  });
});
app.on('window-all-closed', () => app.quit());

