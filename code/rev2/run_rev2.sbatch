#!/bin/bash
#SBATCH --job-name=mtap_rev2
#SBATCH --account=dosentif
#SBATCH --partition=l40s
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=64
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/virtiofs/work/bambang/mtap/logs/rev2_%j.out
set -euo pipefail
BASE=/virtiofs/work/bambang/mtap; OUT=$BASE/mtap_out; CODE=$BASE/code
SIF=/share/software/containers/cuda/NVIDIA_NGC_PyTorch_R25.08.sif
export PYTHONUSERBASE=$BASE/pyuser HF_HOME=$BASE/hf_cache PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN="apptainer exec --nv --bind /virtiofs $SIF"
NEW=B_webp,B_avif,C2_webp,C2_avif,D_webp,D_avif,E_webp,E_avif
TGT=B,B_c,B_jpg,B_rs,C2,C2_c,D,D_c,E,E_c
echo "==== MULAI $(date)"
mkdir -p $OUT/backup_rev2; cp -n $OUT/per_image_*.csv $OUT/summary.json $OUT/manifest.csv $OUT/backup_rev2/
$RUN python -u $CODE/make_codecs.py --out $OUT --workers 60
$RUN python -u $CODE/extract_rev2.py --out $OUT --model dinov2 --sets A_train,A_val,A_cal,A_test,$TGT,$NEW
$RUN python -u $CODE/extract_rev2.py --out $OUT --model clip --sets $NEW
$RUN python -u $CODE/extract_rev2.py --out $OUT --model resnet50 --weights $BASE/models/model.pt --sets $NEW
$RUN python -u $CODE/extract_rev2.py --out $OUT --model efficientnet_b0 --weights $BASE/models/model_effnet.pt --sets $NEW
$RUN python -u $CODE/append_per_image.py --out $OUT --sets $NEW
$RUN python -u $CODE/train_probe_dino.py --out $OUT
PAIRS="dinov2:$TGT,$NEW;clip:$NEW;resnet50:$NEW;efficientnet_b0:$NEW"
$RUN python -u $CODE/rev2_analysis.py --out $OUT --pairs "$PAIRS" --splits 20 --draws 100 --workers 60 --tag rev2
echo "==== SELESAI $(date)"
