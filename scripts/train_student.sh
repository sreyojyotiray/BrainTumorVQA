#!/usr/bin/env bash
set -e

python -m src.training.train_student \
  --config configs/student_tiny.yaml \
  data.vqa_csv=data/vqa.csv \
  data.image_root=data/images \
  distill.teacher_ckpt=checkpoints/teacher_base/best.ckpt \
  training.output_dir=checkpoints/student_tiny
