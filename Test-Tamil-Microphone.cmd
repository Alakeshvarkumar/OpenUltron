@echo off
setlocal
cd /d "%~dp0"
title Ultron - Local microphone check
echo Pause Ultron listening in the tray and stop the mic in the voice window first.
echo You can resume listening when this test is finished.
".venv\Scripts\python.exe" -X utf8 -m ultron.conversation_stt --check-mic
pause
