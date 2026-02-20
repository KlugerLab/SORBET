#!/usr/bin/env bash
# Quick GPU visibility check for container environments.
# Run this inside the container.

echo "=== NVIDIA driver / device check ==="
which nvidia-smi 2>/dev/null && nvidia-smi || echo "nvidia-smi: not in PATH or failed"

echo ""
echo "=== NVIDIA libraries (container) ==="
ldconfig -p 2>/dev/null | grep -i nvidia || true
ls -la /usr/lib/x86_64-linux-gnu/libnvidia-ml* 2>/dev/null || true

echo ""
echo "=== Dev nodes (GPU devices) ==="
ls -la /dev/nvidia* 2>/dev/null || echo "No /dev/nvidia* devices (GPUs not passed into container)"

echo ""
echo "=== Python / PyTorch ==="
python3 -c "
import torch
print('CUDA available:', torch.cuda.is_available())
print('Device count:', torch.cuda.device_count())
"
