# -*- coding: utf-8 -*-
"""
strip_checkpoint.py
Chuyển đổi checkpoint đầy đủ (full) sang bản triển khai nhẹ (deploy) bằng cách
xóa training_state_dict, optimizer/scheduler/scaler/uncertainty state và history,
chỉ giữ lại `state_dict` sạch + metadata cần thiết cho inference.
"""
import argparse
import os
import sys
import numpy as np
import torch

MODELS_DIR = os.path.dirname(os.path.abspath(__file__))
if MODELS_DIR not in sys.path:
    sys.path.insert(0, MODELS_DIR)

from checkpoint_utils import (
    atomic_torch_save,
    build_deploy_checkpoint,
    derive_deploy_path,
    load_checkpoint_safe,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Strip training states from checkpoint for deployment")
    parser.add_argument('--input', '-i', required=True, help="Đường dẫn checkpoint đầy đủ (.pth)")
    parser.add_argument('--output', '-o', default=None, help="Đường dẫn output bản deploy (.pth)")
    parser.add_argument('--thresholds-npy', '-t', default=None, help="File .npy optimal_thresholds từ tập Val")
    return parser.parse_args()


def main():
    args = parse_args()
    out_path = args.output or derive_deploy_path(args.input)
    full_ckpt = load_checkpoint_safe(args.input, device=torch.device('cpu'))
    thresholds = np.load(args.thresholds_npy).tolist() if args.thresholds_npy else None
    deploy_ckpt = build_deploy_checkpoint(full_ckpt, optimal_thresholds=thresholds)
    atomic_torch_save(deploy_ckpt, out_path)

    old_mb = os.path.getsize(args.input) / (1024 ** 2)
    new_mb = os.path.getsize(out_path) / (1024 ** 2)
    reduction = (1.0 - (new_mb / old_mb)) * 100.0 if old_mb > 0 else 0.0
    print(f"Stripped checkpoint saved: {out_path}")
    print(f"Size: {old_mb:.1f} MB -> {new_mb:.1f} MB (-{reduction:.1f}%)")


if __name__ == '__main__':
    main()
