#!/usr/bin/env bash
set -e

python -m src.training.train_teacher \
  --config configs/teacher_base.yaml \
  data.vqa_csv=data/vqa.csv \
  data.image_root=data/images \
  training.output_dir=checkpoints/teacher_base
