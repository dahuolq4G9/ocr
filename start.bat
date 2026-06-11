@echo off
:: ============================================================
:: 快递单号 OCR 识别 — 一键启动脚本 (Windows)
:: 用法:
::   start.bat          REM CPU 版（默认）
::   start.bat --gpu    REM GPU 版
::   start.bat --setup-only  REM 仅安装环境
:: ============================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"

set VENV_DIR=.venv
set USE_GPU=0
set SETUP_ONLY=0

:: ── 解析参数 ──
for %%a in (%*) do (
    if /i "%%a"=="--gpu" set USE_GPU=1
    if /i "%%a"=="-g" set USE_GPU=1
    if /i "%%a"=="--setup-only" set SETUP_ONLY=1
    if /i "%%a"=="--help" goto :help
    if /i "%%a"=="-h" goto :help
)

:: ── 1. 创建虚拟环境 ──
if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo [1/4] 创建 Python 虚拟环境...
    python -m venv "%VENV_DIR%"
) else (
    echo [1/4] 虚拟环境已存在，跳过创建。
)

call "%VENV_DIR%\Scripts\activate.bat"
echo      Python:
python --version

:: ── 2. 升级 pip ──
echo [2/4] 升级 pip...
python -m pip install --upgrade pip -q

:: ── 3. 安装 PaddlePaddle ──
echo [3/4] 安装 PaddlePaddle...
if %USE_GPU%==1 (
    echo     安装 GPU 版本...
    python -m pip install paddlepaddle-gpu==3.0.0 -q
) else (
    echo     安装 CPU 版本...
    python -m pip install paddlepaddle==3.0.0 -q
)

:: ── 4. 安装项目依赖 ──
echo [4/4] 安装项目依赖...
python -m pip install -r requirements.txt -q

echo.
echo ============================================
echo   环境准备完成！
echo ============================================

:: ── 确保目录存在 ──
if not exist images mkdir images
if not exist saved mkdir saved

dir /b images 2>nul | findstr /r "." >nul
if errorlevel 1 (
    echo.
    echo 提示: images\ 目录为空，请放入待识别的图片文件。
    echo 支持的格式: .jpg .jpeg .png .bmp
)

if %SETUP_ONLY%==1 (
    echo 已指定 --setup-only，不运行程序。
    goto :eof
)

echo.
echo 启动 OCR 识别程序...
echo.

python app.py
goto :eof

:help
echo 用法: %~nx0 [--gpu] [--setup-only]
echo   --gpu       安装 GPU 版 PaddlePaddle
echo   --setup-only 仅创建环境并安装依赖，不运行程序
goto :eof
