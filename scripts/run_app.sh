#!/usr/bin/env bash
set -e

streamlit run src/app/streamlit_app.py -- \
  --ckpt checkpoints/student_tiny/best.ckpt
