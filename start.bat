@echo off
rem Starts Local LLM Studio (production mode: FastAPI serves the built frontend).
rem Build the frontend once first: cd ..\llm-frontend ^&^& npm run build
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Python environment not found. See README.md, section "Install".
  pause
  exit /b 1
)
if not exist "..\llm-frontend\dist\index.html" (
  echo Frontend is not built yet. Run: cd ..\llm-frontend ^&^& npm install ^&^& npm run build
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m app.main
