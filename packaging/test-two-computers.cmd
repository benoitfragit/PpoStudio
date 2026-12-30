@echo off
rem SPDX-FileCopyrightText: 2026 benoitfragit
rem SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
rem Double-click: tries this computer with the one that runs ppokit-worker, and writes two-computers-report.txt here.
rem Drop the folder of a project on this file to try with that project instead of Pong.
cd /d "%~dp0"
set project=
if not "%~1"=="" set project=--project "%~1"
bin\ppokit-run computers check %project%
pause
