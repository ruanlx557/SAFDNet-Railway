#!/usr/bin/env bash
# Run from any directory. Use "check" for a one-step test or "train" for the full baseline.
set -euo pipefail
root=/data1/rlx
repo="$root/programs/SAFDNet"
base="$root/results/SAFDNet/vel/6350"
export HOME="$root/envs" TMPDIR="$root/envs/tmp" XDG_CACHE_HOME="$root/envs/.cache"
export CUDA_HOME=/usr/local/cuda-11.7 CUDA_CACHE_PATH="$root/envs/.nv/ComputeCache"
export PATH="$root/envs/conda-envs/safdnet/bin:$CUDA_HOME/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MPLCONFIGDIR="$TMPDIR/mpl_safdnet"
# Preserve tqdm's elapsed timers when the console is redirected.
if [[ ! -t 2 ]]; then export TQDM_DELAY=inf; fi
cd "$repo/tools"
data_path="$root/processed/vel/6350/SAFDNet"
[[ ../data/vel_6350 -ef "$data_path" ]] || { echo "[ERROR] Check data/vel_6350" >&2; exit 1; }
cfg=cfgs/safdnet_models/safdnet_1f_vel_6350.yaml
args=(--cfg_file "$cfg" --root_dir .. --dataset vel_6350 --workers 2 --fix_random_seed --wo_gpu_stat)
case "${1:-check}" in
    check)
        if (( $# > 1 )); then echo "[ERROR] Usage: $0 check" >&2; exit 2; fi
        program=smoke_vel.py
        mkdir -p "$base/data_check"
        out=$(mktemp -d "$base/data_check/run_$(date +%Y%m%d_%H%M%S)_XXXX")
        ;;
    train)
        program=train.py
        shift
        args+=("$@")
        # Resolve the same inherited defaults as train.py. Reserve a fresh
        # directory atomically so concurrent runs never reuse a checkpoint.
        out=$(python - "$base/training" "$cfg" "$@" <<'PY'
import argparse
import sys
from itertools import count
from pathlib import Path

import _init_path
from pcdet.config import cfg, cfg_from_yaml_file

parent = Path(sys.argv[1])
cfg_from_yaml_file(sys.argv[2], cfg)
parser = argparse.ArgumentParser(prog="run_vel_6350.bash train", allow_abbrev=False, add_help=False)
parser.add_argument("--batch_size", type=int, default=cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU)
parser.add_argument("--epochs", type=int, default=cfg.OPTIMIZATION.NUM_EPOCHS)
opts = parser.parse_args(sys.argv[3:])
if opts.batch_size < 1 or opts.epochs < 1:
    parser.error("Batch size and epochs must be positive.")

name = f"baseline_bs{opts.batch_size}_ep{opts.epochs}"
parent.mkdir(parents=True, exist_ok=True)
for version in count(1):
    path = parent / (name if version == 1 else f"{name}_v{version}")
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        continue
    print(path)
    break
PY
)
        ;;
    *) echo "[ERROR] Usage: $0 train [--batch_size N] [--epochs N] or $0 check" >&2; exit 2 ;;
esac
echo "[INFO] Output $out"
command=(python -u "$program" "${args[@]}" --output_dir "$out")
{
    printf 'cd %q\n' "$PWD"
    printf 'CUDA_VISIBLE_DEVICES=%q ' "$CUDA_VISIBLE_DEVICES"
    printf '%q ' "${command[@]}"
    printf '\n'
} > "$out/command.txt"
mkdir "$out/source"
cp --parents "$cfg" cfgs/safdnet_models/safdnet_1f_1x_waymo.yaml cfgs/dataset_configs/vel_6350.yaml \
   train.py train_utils/{train_utils,vel_validation}.py eval_utils/eval_utils.py \
   prepare_vel.py verify_vel.py smoke_vel.py run_vel_6350.bash "$out/source/"
cp ../pcdet/datasets/custom/vel_{dataset,eval}.py ../pcdet/datasets/__init__.py "$out/source/"
cp ../pcdet/ops/iou3d_nms/iou3d_nms_utils.py "$out/source/"
cp ../pcdet/models/{backbones_3d/hednet,dense_heads/sparse_center_head,model_utils/{model_nms_utils,centernet_utils}}.py "$out/source/"
# Record only the two splits used by this run.
cp "$data_path"/ImageSets/{train,val}.txt "$out/"
(cd "$out" && sha256sum train.txt val.txt > split_sha256.txt)
{
    python --version
    python -m pip freeze
    nvidia-smi --query-gpu=index,name,driver_version --format=csv
    echo "Seed 666"
    git rev-parse HEAD
} > "$out/environment.txt"
"${command[@]}" 2>&1 | tee "$out/console.log"
