@echo off
chcp 65001 >nul
cd /d "%~dp0"

py main.py
if errorlevel 1 (
    echo.
    echo [LOI] Ung dung ket thuc voi ma loi %errorlevel%.
    pause
)
