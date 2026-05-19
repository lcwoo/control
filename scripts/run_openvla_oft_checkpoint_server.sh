#!/usr/bin/env bash
set -euo pipefail

# Launch the OpenVLA-OFT /act server for one checkpoint from the custom
# single-image abs7d sweep.
#
# Usage:
#   scripts/run_openvla_oft_checkpoint_server.sh 80000
#   CHECKPOINT_ROOT=/path/to/runs scripts/run_openvla_oft_checkpoint_server.sh 100000

ROOT_DIR="/home/lcw/ur5_lerobot"
OPENVLA_DIR="${ROOT_DIR}/openvla-oft"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-/home/jhkim/openvla-oft/runs}"
RUN_PREFIX="openvla-7b+custom_single_image_abs7d_eef_pos_gripper0+b4+lr-0.0005+lora-r32+dropout-0.0--image_aug--custom_single_image_abs7d_4gpu_buf10k"
STEP="${1:-}"

if [[ -z "${STEP}" ]]; then
  echo "Usage: $0 <checkpoint_step>" >&2
  echo "Known steps: 10000 15000 20000 25000 30000 35000 40000 45000 50000 55000 60000 65000 70000 75000 80000 85000 90000 95000 100000" >&2
  exit 2
fi

CHECKPOINT_DIR="${CHECKPOINT_ROOT}/${RUN_PREFIX}--${STEP}_chkpt"

if [[ ! -d "${CHECKPOINT_DIR}" ]]; then
  echo "Checkpoint directory not found:" >&2
  echo "  ${CHECKPOINT_DIR}" >&2
  echo >&2
  echo "If the checkpoints are mounted somewhere else, set CHECKPOINT_ROOT, for example:" >&2
  echo "  CHECKPOINT_ROOT=/actual/path/to/runs $0 ${STEP}" >&2
  exit 1
fi

cd "${OPENVLA_DIR}"

python vla-scripts/deploy.py \
  --pretrained_checkpoint "${CHECKPOINT_DIR}" \
  --use_l1_regression True \
  --use_film False \
  --num_images_in_input 1 \
  --use_proprio True \
  --center_crop True \
  --lora_rank 32 \
  --unnorm_key custom_single_image_abs7d \
  --use_relative_actions False \
  --host 0.0.0.0 \
  --port 8777
