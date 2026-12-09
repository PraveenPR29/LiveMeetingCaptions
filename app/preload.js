const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('desktop', {
  win: (action, arg) => ipcRenderer.invoke('win', action, arg),
  bar: (action, arg) => ipcRenderer.invoke('bar', action, arg),
  saveFile: (name, bytes) => ipcRenderer.invoke('save-file', name, bytes),
  openFolder: () => ipcRenderer.invoke('open-folder'),
  onShortcut: cb => ipcRenderer.on('shortcut', (_e, name) => cb(name)),
  onBarHover: cb => ipcRenderer.on('bar-hover', (_e, on) => cb(on)),
  version: () => ipcRenderer.invoke('app-version'),
  onMaximized: cb => ipcRenderer.on('maximized', (_e, on) => cb(on)),
  onMode: cb => ipcRenderer.on('mode', (_e, m) => cb(m)),
  onHotkeysFailed: cb => ipcRenderer.on('hotkeys-failed', (_e, keys) => cb(keys)),
  onBackendExit: cb => ipcRenderer.on('backend-exit', (_e, code) => cb(code)),
});
