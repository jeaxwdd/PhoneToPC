@echo off
rem Makes installer\out\PhoneToPC-Setup.exe. Needs Python 3.12 with requirements.txt, PyInstaller and Inno Setup 6.
cd /d "%~dp0installer"
py -3.12 -m PyInstaller PhoneToPC.spec --noconfirm --distpath dist --workpath build || exit /b 1
set ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe
if not exist "%ISCC%" set ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe
"%ISCC%" /Qp PhoneToPC.iss
