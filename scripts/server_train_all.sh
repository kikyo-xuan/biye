#!/usr/bin/env bash
# 在服务器上一次性：解压 → venv → 安装依赖 → 训练
# 用法（已登录 Linux，且 ~/agri_train 里已有 agri_crop_train_minimal.tgz）：
#   chmod +x server_train_all.sh && ./server_train_all.sh
# 默认会自动判断 GPU（见下方 TORCH_INDEX）。若要强行指定轮子：
#   TORCH_INDEX=https://download.pytorch.org/whl/cpu ./server_train_all.sh
#   TORCH_INDEX=https://download.pytorch.org/whl/cu118 ./server_train_all.sh

set -euo pipefail

WORKDIR="${WORKDIR:-$HOME/agri_train}"
TGZ="${TGZ:-agri_crop_train_minimal.tgz}"

# 未手动指定 TORCH_INDEX 时：有 nvidia-smi 且能列出 GPU → cu124，否则 → cpu
if [[ -z "${TORCH_INDEX:-}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    TORCH_INDEX="https://download.pytorch.org/whl/cu124"
    echo "[auto] 检测到 GPU（nvidia-smi）→ 安装 CUDA 12.4 版 PyTorch 轮子"
  else
    TORCH_INDEX="https://download.pytorch.org/whl/cpu"
    echo "[auto] 未检测到 GPU → 安装 CPU 版 PyTorch（较慢）"
  fi
else
  echo "[auto] 使用已设置的 TORCH_INDEX=$TORCH_INDEX"
fi

mkdir -p "$WORKDIR"
cd "$WORKDIR"

if [[ ! -f "$TGZ" ]]; then
  echo "ERROR: 未找到 $WORKDIR/$TGZ — 请先用 scp 上传该文件。" >&2
  exit 1
fi

echo "[1/5] 解压..."
tar -xzf "$TGZ"

if [[ ! -f scripts/youyi_crop_train_high_accuracy.py ]]; then
  echo "ERROR: 解压后缺少 scripts/youyi_crop_train_high_accuracy.py" >&2
  exit 1
fi

echo "[2/5] 虚拟环境..."
if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
# shellcheck source=/dev/null
source .venv/bin/activate

echo "[3/5] pip 依赖（PyTorch: $TORCH_INDEX）..."
pip install -U pip setuptools wheel
pip install torch torchvision --index-url "$TORCH_INDEX"
pip install -r requirements_crop_train.txt

echo "[4/5] 检查 GPU..."
python -c "import torch; print('cuda_available=', torch.cuda.is_available())"

echo "[5/5] 开始训练（时间较长）..."
python3 scripts/youyi_crop_train_high_accuracy.py

echo "完成。结果目录: $WORKDIR/backend/results/cropclassification/youyi_high_accuracy/"
echo "关键文件: high_accuracy_report.json  training/best_crop_unet.pt"
