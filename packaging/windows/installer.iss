; Inno Setup script for FinCatch-Portfolio-Builder-Setup.exe (the build workflow passes /DAppVer=X.Y.Z).
; Installs for the current user only (no admin prompt) into %LOCALAPPDATA%\Programs\FinCatch Portfolio Builder (or the folder
; an earlier version used), adds a
; Start menu shortcut, installs Microsoft's WebView2 runtime if this PC lacks it (the app window needs it),
; and opens the app. The user's portfolios and keys live in %LOCALAPPDATA%\FinCatch Index and survive
; upgrades and uninstalls.
#ifndef AppVer
  #define AppVer "0.0.0"
#endif

[Setup]
AppId={{6F3E2A41-9C0B-4D7E-8A52-1B9F0C7D3E64}
AppName=FinCatch Portfolio Builder
AppVersion={#AppVer}
AppPublisher=FinCatch
AppPublisherURL=https://www.fincatch.io/findex
; upgrades keep the folder an earlier version used (Inno: UsePreviousAppDir), so 0.15 installs stay where they are
DefaultDirName={localappdata}\Programs\FinCatch Portfolio Builder
DisableProgramGroupPage=yes
DisableDirPage=yes
PrivilegesRequired=lowest
OutputDir=Output
OutputBaseFilename=FinCatch-Portfolio-Builder-Setup
SetupIconFile=..\..\fcsl\app\static\AppIcon.ico
UninstallDisplayIcon={app}\FinCatch Portfolio Builder.exe
UninstallDisplayName=FinCatch Portfolio Builder
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=yes

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked

[InstallDelete]
; libraries from the previous version, so an upgrade never mixes two versions' files
Type: filesandordirs; Name: "{app}\_internal"
; the app before its rename (0.15 and earlier): its window program and shortcuts
Type: files; Name: "{app}\FinCatch Index.exe"
Type: files; Name: "{autoprograms}\FinCatch Index.lnk"
Type: files; Name: "{autodesktop}\FinCatch Index.lnk"

[Files]
Source: "..\..\dist\FinCatch Portfolio Builder\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
Source: "MicrosoftEdgeWebview2Setup.exe"; DestDir: "{tmp}"; Flags: deleteafterinstall; Check: NeedsWebView2

[Icons]
Name: "{autoprograms}\FinCatch Portfolio Builder"; Filename: "{app}\FinCatch Portfolio Builder.exe"
Name: "{autodesktop}\FinCatch Portfolio Builder"; Filename: "{app}\FinCatch Portfolio Builder.exe"; Tasks: desktopicon

[Run]
Filename: "{tmp}\MicrosoftEdgeWebview2Setup.exe"; Parameters: "/silent /install"; StatusMsg: "Installing Microsoft Edge WebView2..."; Check: NeedsWebView2; Flags: waituntilterminated
Filename: "{app}\FinCatch Portfolio Builder.exe"; Description: "Open FinCatch Portfolio Builder"; Flags: nowait postinstall skipifsilent
; the app's updater runs this installer with /VERYSILENT /RELAUNCH and closes: reopen the app when it's done
Filename: "{app}\FinCatch Portfolio Builder.exe"; Flags: nowait; Check: Relaunch

[Code]
const WV2 = '{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}';

function Relaunch: Boolean;
begin
  Result := WizardSilent and (Pos('/RELAUNCH', Uppercase(GetCmdTail)) > 0);
end;

function HasVersion(Root: Integer; Key: String): Boolean;
var V: String;
begin
  Result := RegQueryStringValue(Root, Key, 'pv', V) and (V <> '') and (V <> '0.0.0.0');
end;

function NeedsWebView2: Boolean;
begin
  Result := not (HasVersion(HKLM, 'SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\' + WV2)
              or HasVersion(HKLM, 'SOFTWARE\Microsoft\EdgeUpdate\Clients\' + WV2)
              or HasVersion(HKCU, 'Software\Microsoft\EdgeUpdate\Clients\' + WV2));
end;
