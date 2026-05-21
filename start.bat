@echo off
setlocal

set "PROJECT_ROOT=%~dp0"
set "FOOD_MAGNIFIER_ROOT=%PROJECT_ROOT:~0,-1%"

if "%OLLAMA_URL%"=="" set "OLLAMA_URL=http://localhost:11434"
if "%OLLAMA_MODEL%"=="" set "OLLAMA_MODEL=gemma4:e4b"

echo Starting Food Magnifier Plus API...
echo Project root: %FOOD_MAGNIFIER_ROOT%
echo Ollama: %OLLAMA_URL% / %OLLAMA_MODEL%

cd /d "%FOOD_MAGNIFIER_ROOT%"
uvicorn backend.main:app --host 0.0.0.0 --port 8000
