; Live Captions: Windows installer (Inno Setup 6)
; Build with build.ps1 (it packages the app first). Per-user install, no admin rights needed.

#define AppName "Live Captions"
#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif
#define AppExe "Live Captions.exe"
#define Src "..\dist\win-unpacked"
; Offline edition (ISCC /DOffline): the speech, speaker and AI models are inside dist\win-unpacked\resources\offline-models
#ifdef Offline
  #define Edition " (Offline)"
  #define OutName "LiveCaptions-Offline-Setup-"
#else
  #define Edition ""
  #define OutName "LiveCaptions-Setup-"
#endif

[Setup]
AppId={{7E3C9B1A-4F2D-4C8E-9B6A-2D5E8F1C3A71}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}{#Edition}
AppPublisher=Live Captions
AppComments=Live captions, speaker names, summaries and searchable transcripts for any meeting
DefaultDirName={localappdata}\Programs\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir=..\dist
OutputBaseFilename={#OutName}{#AppVersion}
SetupIconFile=..\app\build\icon.ico
UninstallDisplayIcon={app}\resources\app\build\icon.ico
UninstallDisplayName={#AppName}
WizardStyle=modern
#ifdef Offline
; AI model files are already compressed, so a lighter setting builds much faster at almost the same size
Compression=lzma2/normal
#else
Compression=lzma2/ultra64
#endif
SolidCompression=yes
LZMAUseSeparateProcess=yes
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &Desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "{#Src}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{userprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"; IconFilename: "{app}\resources\app\build\icon.ico"; AppUserModelID: "LiveMeetingCaptions"; Comment: "Live captions for any meeting"
Name: "{userdesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; IconFilename: "{app}\resources\app\build\icon.ico"; AppUserModelID: "LiveMeetingCaptions"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "Start {#AppName} now"; Flags: nowait postinstall skipifsilent

[UninstallRun]
; stop the app and its bundled Python (only processes running from the install folder)
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -Command ""Get-Process | Where-Object {{ $_.Path -like '{app}\*' }} | Stop-Process -Force"""; Flags: runhidden; RunOnceId: "StopApp"

[UninstallDelete]
; app files only. Transcripts, settings, voices and models stay in %LOCALAPPDATA%\LiveMeetingCaptions
Type: filesandordirs; Name: "{app}\resources\backend\__pycache__"
; offline edition: bundled models (plus any extra AI model the user downloaded into them)
Type: filesandordirs; Name: "{app}\resources\offline-models"

[Messages]
#ifdef Offline
FinishedLabel=Live Captions (Offline) is installed.%n%nEverything is included: speech recognition, speaker names and the AI for summaries. No internet connection or downloads are needed.
#else
FinishedLabel=Live Captions is installed.%n%nOn first start it downloads the speech model (about 260 MB) and the built-in AI model for summaries (about 1 GB) once, in the background. Captions work right away; AI summaries switch on when the download finishes.
#endif

