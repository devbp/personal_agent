@echo off
rem Local shortcuts. In PowerShell, run them with .\ in front:
rem   .\make build-index   build the document snapshot from the PDFs in documents\
rem   .\make api           chat API on http://127.0.0.1:8001
rem   .\make dev           React dev server on http://localhost:5173
rem   .\make test          backend and frontend tests
rem   .\make deploy        deploy to Vercel (production)
rem Uses the project's .venv (create it once with: uv sync --extra local).

setlocal
set "ROOT=%~dp0"
set "PY=%ROOT%.venv\Scripts\python.exe"

if "%~1"=="dev" (cd /d "%ROOT%frontend" && npm.cmd run dev & goto :eof)
if "%~1"=="deploy" (cd /d "%ROOT%" && vercel deploy --prod & goto :eof)

if not exist "%PY%" (
  echo The .venv is missing. Create it once with: uv sync --extra local
  exit /b 1
)

if "%~1"=="build-index" ("%PY%" -m llmragap.build_index & goto :eof)
if "%~1"=="api" ("%PY%" -m uvicorn llmragap.chat_api:app --port 8001 & goto :eof)
if "%~1"=="test" ("%PY%" -m pytest -q "%ROOT%tests" && cd /d "%ROOT%frontend" && npm.cmd test & goto :eof)

echo Usage: .\make build-index ^| api ^| dev ^| test ^| deploy
exit /b 1
