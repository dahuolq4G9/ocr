#!/usr/bin/env bash
# ============================================================
# 快递单号 OCR 识别 — 一键启动脚本 (Linux / macOS / WSL)
# 用法:
#   ./start.sh          # CPU 版（默认）
#   ./start.sh --gpu    # GPU 版
#   ./start.sh --setup-only  # 仅安装环境，不运行
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR=".venv"
USE_GPU=false
SETUP_ONLY=false

# ── 解析参数 ──
for arg in "$@"; do
    case "$arg" in
        --gpu|-g)   USE_GPU=true ;;
        --setup-only) SETUP_ONLY=true ;;
        --help|-h)
            echo "用法: $0 [--gpu] [--setup-only]"
            echo "  --gpu       安装 GPU 版 PaddlePaddle"
            echo "  --setup-only 仅创建环境并安装依赖，不运行程序"
            exit 0
            ;;
    esac
done

# ── 检测可用的 Python 版本 ──
PYTHON_BIN=""
for py in python3.11 python3.10 python3.12 python3; do
    if command -v "$py" &>/dev/null && "$py" -m venv --help &>/dev/null; then
        PYTHON_BIN="$py"
        break
    fi
done
if [ -z "$PYTHON_BIN" ]; then
    echo "错误: 未找到可用的 Python (需要 python3.10+ 且支持 venv 模块)"
    exit 1
fi
echo "     使用 Python: $($PYTHON_BIN --version)"

# ── 1. 创建虚拟环境 ──
if [ ! -d "$VENV_DIR" ]; then
    echo "[1/4] 创建 Python 虚拟环境..."
    $PYTHON_BIN -m venv "$VENV_DIR"
else
    echo "[1/4] 虚拟环境已存在，跳过创建。"
fi

# 激活虚拟环境
source "$VENV_DIR/bin/activate"
echo "     Python: $(python3 --version)"

# ── 2. 升级 pip ──
echo "[2/4] 升级 pip..."
pip install --upgrade pip -q

# ── 3. 安装 PaddlePaddle ──
echo "[3/4] 安装 PaddlePaddle..."
if $USE_GPU; then
    echo "     安装 GPU 版本..."
    pip install paddlepaddle-gpu==3.0.0 -q
else
    echo "     安装 CPU 版本..."
    pip install paddlepaddle==3.0.0 -q
fi

# ── 4. 安装项目依赖 ──
echo "[4/4] 安装项目依赖..."
pip install -r requirements.txt -q

echo ""
echo "============================================"
echo "  环境准备完成！"
echo "============================================"

# ── 确保工作目录存在 ──
mkdir -p images saved

if [ ! "$(ls -A images 2>/dev/null)" ]; then
    echo ""
    echo "提示: images/ 目录为空，请放入待识别的图片文件。"
    echo "支持的格式: .jpg .jpeg .png .bmp"
fi

if $SETUP_ONLY; then
    echo "已指定 --setup-only，不运行程序。"
    exit 0
fi

echo ""
echo "启动 OCR 识别程序..."
echo ""

python app.py
