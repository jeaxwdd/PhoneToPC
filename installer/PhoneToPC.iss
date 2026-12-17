; Builds installer\out\PhoneToPC-Setup.exe from installer\dist (see build_exe.bat).
[Setup]
AppId={{6B0B6E1E-5B7C-4C1B-9B0E-2F3B7D1C9A41}
AppName=PhoneToPC
AppVersion=1.0
AppPublisher=JeaxTech
DefaultDirName={autopf}\PhoneToPC
DisableProgramGroupPage=yes
DisableDirPage=yes
DisableReadyPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
WizardStyle=modern
WizardImageFile=wizard.bmp
WizardSmallImageFile=wizard_small.bmp
SetupIconFile=..\server\art\icon.ico
UninstallDisplayIcon={app}\PhoneToPC.exe
Compression=lzma2/max
SolidCompression=yes
OutputDir=out
OutputBaseFilename=PhoneToPC-Setup

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "tr"; MessagesFile: "compiler:Languages\Turkish.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"

[InstallDelete]
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\LICENSE"; DestDir: "{app}"; DestName: "LICENSE.txt"; Flags: ignoreversion
Source: "..\THIRD_PARTY.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "dist\PhoneToPC\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\PhoneToPC"; Filename: "{app}\PhoneToPC.exe"
Name: "{autodesktop}\PhoneToPC"; Filename: "{app}\PhoneToPC.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\PhoneToPC.exe"; Description: "{cm:LaunchProgram,PhoneToPC}"; Flags: nowait postinstall skipifsilent
