@echo off
setlocal

REM Manual launch helper for the interim Tailscale peer-to-peer student access.
REM Computer must be on, Tailscale connected, students invited via admin console.
REM See IQS_HOSTING.md for the rationale; this file is the convenience wrapper.

cd /d "%~dp0\.."

REM Bind to this machine's Tailscale interface IP (peer-to-peer; not 0.0.0.0).
set "LECTURE_PROCESSOR_BIND=100.109.237.109"

REM Allowlist: instructor + two students (joanamariac, sofiayecoraa).
set "ALLOWED_EMAILS=mbruynshaylett@gmail.com,joanamariac@iqs.url.edu,sofiayecoraa@iqs.url.edu"

REM Do NOT set IQS_MODE here -- that mode forces loopback bind and blocks this path.

"F:\conda_envs\catalan-lecture\python.exe" run_desktop.py
