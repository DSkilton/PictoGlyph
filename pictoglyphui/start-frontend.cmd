@echo off
cd /d "%~dp0"
where node >nul 2>&1 || (echo Install Node.js LTS first. & pause & exit /b 1)
if not exist node_modules\.bin\vite.cmd (call npm install || exit /b 1)
call npm run dev
