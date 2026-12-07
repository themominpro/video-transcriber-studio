@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ==================================================
echo   Video Transcriber Studio - 1-Click Setup
echo ==================================================
echo.

:: 1. Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.10+ is not installed or not in PATH.
    echo Download Python from https://www.python.org/downloads/ and check "Add Python to PATH".
    pause
    exit /b 1
)

:: 2. Install core Python packages
echo [1/4] Installing core packages (faster-whisper + numpy)...
python -m pip install --upgrade pip >nul 2>&1
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install Python packages.
    pause
    exit /b 1
)

:: 3. Auto-detect NVIDIA GPU and install CUDA 12 libs
echo.
echo [2/4] Checking for NVIDIA GPU...
nvidia-smi >nul 2>&1
if not errorlevel 1 (
    echo       NVIDIA GPU detected! Installing CUDA 12 acceleration libraries...
    python -m pip install nvidia-cublas-cu12 nvidia-cudnn-cu12 nvidia-cuda-nvrtc-cu12
) else (
    echo       No NVIDIA GPU detected - app will run cleanly on CPU mode.
)

:: 4. Check FFmpeg
echo.
echo [3/4] Checking FFmpeg...
where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo       FFmpeg not found. Attempting auto-install via winget...
    winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
    if errorlevel 1 (
        echo [WARN] Could not auto-install FFmpeg. Please install FFmpeg manually and add it to PATH.
    )
) else (
    echo       FFmpeg is already installed.
)

:: 5. Create Desktop shortcut with custom icon
echo.
echo [4/4] Creating Desktop shortcut...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ws = New-Object -ComObject WScript.Shell; $sc = $ws.CreateShortcut([Environment]::GetFolderPath('Desktop') + '\Video Transcriber Studio.lnk'); $sc.TargetPath = 'wscript.exe'; $sc.Arguments = '\"' + (Resolve-Path 'Video Transcriber Studio.vbs').Path + '\"'; $sc.WorkingDirectory = (Get-Location).Path; $sc.IconLocation = (Resolve-Path 'app.ico').Path; $sc.Description = 'Video Transcriber Studio - Offline GPU/CPU Transcriber'; $sc.Save()"

echo.
echo ==================================================
echo   Setup Complete!
echo   Double-click "Video Transcriber Studio" on your
echo   Desktop (or run Launch-Video-Transcriber.bat).
echo ==================================================
pause
