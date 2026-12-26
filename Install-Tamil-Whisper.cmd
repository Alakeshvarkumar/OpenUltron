@echo off
setlocal
cd /d "%~dp0"
title Ultron - Tamil and Tanglish speech recognition
echo Downloading the multilingual Whisper Medium model from Hugging Face.
echo This is a one-time download. Keep this window open until it finishes.
".venv\Scripts\python.exe" -m ultron.conversation_stt --install medium
if errorlevel 1 (
  echo Download failed. Your current Whisper model is unchanged.
  pause
  exit /b 1
)
echo Quit Ultron from the tray and run Start Ultron.cmd.
pause
