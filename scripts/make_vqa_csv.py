#!/usr/bin/env python
import argparse
from pathlib import Path
from src.data.prepare_vqa_csv import main as build

if __name__ == "__main__":
    # Wrapper so you can just call this script directly
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_root", required=True, type=Path)
    parser.add_argument("--out_csv", required=True, type=Path)
    parser.add_argument("--max_per_class", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Call the actual function
    build()
