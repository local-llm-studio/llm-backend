@echo off
rem Development: the backend and the Vite dev server (hot reload), each in its own window.
rem DEV_ORIGIN is set only for this backend, so start.bat keeps accepting its own page only.
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Python environment not found. See README.md, section "Install".
  pause
  exit /b 1
)
if not exist "..\llm-frontend\node_modules" (
  echo Frontend packages not installed. Run: cd ..\llm-frontend ^&^& pnpm install
  pause
  exit /b 1
)
rem the quotes keep a trailing space out of the value
start "Local LLM Studio - backend (dev)" cmd /k "set "DEV_ORIGIN=http://localhost:5173"&& .venv\Scripts\python.exe -m app.main"
start "Local LLM Studio - frontend (dev)" /d "..\llm-frontend" cmd /k "pnpm dev"
rem give both a moment to start, then open the app
timeout /t 6 /nobreak >nul
start "" http://localhost:5173
