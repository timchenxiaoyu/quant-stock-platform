#!/bin/bash
# Celery Worker 启动脚本
# 自动清理旧的 worker 进程后再启动新的，避免多实例竞争

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
BACKEND_DIR="$PROJECT_DIR/backend"

echo "==> 检查并清理旧的 Celery worker 进程..."

OLD_PIDS=$(pgrep -f 'celery.*worker.*app.celery_app' 2>/dev/null)
if [ -n "$OLD_PIDS" ]; then
    echo "    发现旧进程: $OLD_PIDS"
    echo "    正在终止..."
    echo "$OLD_PIDS" | xargs kill 2>/dev/null
    sleep 2
    REMAINING=$(pgrep -f 'celery.*worker.*app.celery_app' 2>/dev/null)
    if [ -n "$REMAINING" ]; then
        echo "    强制终止残留进程: $REMAINING"
        echo "$REMAINING" | xargs kill -9 2>/dev/null
        sleep 1
    fi
    echo "    旧进程已清理"
else
    echo "    无旧进程"
fi

echo "==> 激活 conda 环境 (quant)..."
CONDA_BASE="${CONDA_PREFIX:-$HOME/miniconda3}"
if [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
fi
conda activate quant 2>/dev/null || { echo "    [ERROR] 无法激活 conda quant 环境，请确认已创建"; exit 1; }

echo "==> 启动 Celery Worker..."
cd "$BACKEND_DIR"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES

exec celery -A app.celery_app:celery_app worker -l info -Q data,model,backtest,trading --pool=solo
