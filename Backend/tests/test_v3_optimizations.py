import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / 'Models'
for p in (str(ROOT), str(MODELS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from Models.Model import HybridCNNViTModel
from Models.checkpoint_utils import (
    build_deploy_checkpoint,
    extract_state_dict,
    save_full_and_deploy_checkpoints,
)
from Models.read_data import DatasetGenerator, VINDR_SOURCE_NAME
from Models.TrainModel import ModelEMA, mixup_batch_with_masks


class V3OptimizationsTests(unittest.TestCase):
    def test_swinv2_native_384_window_and_shapes(self):
        for size, expected_dim in (('base', 1024), ('large', 1536)):
            with self.subTest(model_size=size):
                model = HybridCNNViTModel(
                    num_classes=15,
                    model_size=size,
                    img_size=384,
                    pretrained=False,
                    grad_checkpointing=False,
                ).eval()
                win_size = model.vit_blocks.blocks[0].window_size
                self.assertEqual(tuple(win_size), (12, 12))
                x = torch.randn(2, 3, 384, 384)
                with torch.no_grad():
                    logits, attn, emb = model(x, return_embedding=True)
                self.assertEqual(tuple(logits.shape), (2, 15))
                self.assertEqual(tuple(attn.shape), (2, 15, 24, 24))
                self.assertEqual(tuple(emb.shape), (2, expected_dim))

    def test_dual_checkpoints_strip_size_weights_only_and_parity(self):
        model = HybridCNNViTModel(
            num_classes=15,
            model_size='base',
            img_size=384,
            pretrained=False,
        ).eval()
        # Simulate optimizer AdamW buffers + training_state_dict as saved in full checkpoint
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        x = torch.randn(1, 3, 384, 384)
        logits_ref, _ = model(x)
        loss = logits_ref.sum()
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            expected_logits, _ = model(x)

        sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        full_ckpt = {
            'epoch': 12,
            'stage': 2,
            'best_auroc': 0.875,
            'best_auroc_14': 0.881,
            'best_prauc': 0.450,
            'model_size': 'base',
            'img_size': 384,
            'class_names': DatasetGenerator.DISEASE_COLUMNS,
            'optimal_thresholds': np.linspace(0.2, 0.8, 15).tolist(),
            'state_dict': sd,
            'training_state_dict': {k: v.clone() for k, v in sd.items()},
            'optimizer_state_dict': opt.state_dict(),
            'history': [{'epoch': 1, 'val_auroc_15': 0.85}],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            full_path = os.path.join(tmpdir, 'hybrid_base_full.pth')
            deploy_path = os.path.join(tmpdir, 'hybrid_base_deploy.pth')
            save_full_and_deploy_checkpoints(
                full_ckpt,
                full_path=full_path,
                deploy_path=deploy_path,
                optimal_thresholds=np.linspace(0.2, 0.8, 15),
            )
            full_bytes = os.path.getsize(full_path)
            deploy_bytes = os.path.getsize(deploy_path)
            self.assertLess(deploy_bytes, full_bytes * 0.5)

            loaded_deploy = torch.load(deploy_path, map_location='cpu', weights_only=True)
            self.assertNotIn('training_state_dict', loaded_deploy)
            self.assertNotIn('optimizer_state_dict', loaded_deploy)
            self.assertEqual(loaded_deploy['model_size'], 'base')
            self.assertEqual(loaded_deploy['img_size'], 384)
            self.assertEqual(len(loaded_deploy['optimal_thresholds']), 15)

            model_reloaded = HybridCNNViTModel(
                num_classes=15, model_size='base', img_size=384, pretrained=False
            ).eval()
            model_reloaded.load_state_dict(extract_state_dict(loaded_deploy), strict=True)
            with torch.no_grad():
                reloaded_logits, _ = model_reloaded(x)
            max_diff = float((expected_logits - reloaded_logits).abs().max().item())
            self.assertEqual(max_diff, 0.0)

    def test_dataset_generator_zero_box_fast_path_and_bbox_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            img_dir = Path(tmpdir)
            Image.new('L', (100, 100), color=128).save(img_dir / 'nih_01.png')
            Image.new('L', (100, 100), color=128).save(img_dir / 'vin_01.png')

            cols = ['Image Index', 'Source', 'x_min', 'y_min', 'x_max', 'y_max'] + DatasetGenerator.DISEASE_COLUMNS
            nih_row = ['nih_01.png', 'NIH', '', '', '', ''] + [1 if c == 'Pneumonia' else 0 for c in DatasetGenerator.DISEASE_COLUMNS]
            vin_row = ['vin_01.png', VINDR_SOURCE_NAME, '10', '20', '60', '70'] + [
                1 if c == 'Cardiomegaly' else 0 for c in DatasetGenerator.DISEASE_COLUMNS
            ]
            csv_path = img_dir / 'mini.csv'
            csv_path.write_text(
                ','.join(cols) + '\n' + ','.join(map(str, nih_row)) + '\n' + ','.join(map(str, vin_row)) + '\n',
                encoding='utf-8',
            )

            tf = transforms.Compose([transforms.Resize((384, 384), antialias=True)])
            ds = DatasetGenerator(str(img_dir), str(csv_path), transform=tf)

            img0, lbl0, mask0, src0 = ds[0]
            self.assertEqual(tuple(img0.shape), (3, 384, 384))
            self.assertEqual(tuple(lbl0.shape), (15,))
            self.assertEqual(tuple(mask0.shape), (15, 384, 384))
            self.assertEqual(int(src0.item()), 0)
            self.assertEqual(float(mask0.sum().item()), 0.0)

            img1, lbl1, mask1, src1 = ds[1]
            self.assertEqual(tuple(img1.shape), (3, 384, 384))
            self.assertEqual(tuple(mask1.shape), (15, 384, 384))
            self.assertEqual(int(src1.item()), 1)
            cardio_idx = DatasetGenerator.DISEASE_COLUMNS.index('Cardiomegaly')
            self.assertGreater(float(mask1[cardio_idx].sum().item()), 0.0)
            # Non-Cardiomegaly channels remain empty
            self.assertEqual(float(mask1[0].sum().item()), 0.0)

    def test_ema_dynamic_warmup_and_mixup(self):
        lin = torch.nn.Sequential(torch.nn.Linear(8, 4), torch.nn.BatchNorm1d(4))
        ema = ModelEMA(lin, decay=0.9997, warmup=True)
        with torch.no_grad():
            for p in lin.parameters():
                p.add_(1.0)
        ema.update(lin)
        # Step 1 dynamic decay is (1+1)/(10+1) = 2/11 (~0.1818), NOT 0.9997
        self.assertEqual(ema.num_updates, 1)
        ema.apply_shadow(lin)
        self.assertTrue(all(torch.isfinite(p).all() for p in lin.parameters()))
        ema.restore(lin)

        ema.set_weights_from_state_dict(lin.state_dict(), reset_updates=True)
        self.assertEqual(ema.num_updates, 0)

        x = torch.randn(4, 3, 32, 32)
        y = torch.zeros(4, 15)
        y[:, 1] = 1.0
        m = torch.ones(4, 15, 32, 32)
        mx, my, mm = mixup_batch_with_masks(x, y, m, alpha=0.15)
        self.assertEqual(tuple(mx.shape), (4, 3, 32, 32))
        self.assertEqual(tuple(my.shape), (4, 15))
        self.assertEqual(tuple(mm.shape), (4, 15, 32, 32))

    def test_notebook_json_valid_and_sync_with_dev_clone(self):
        nb_text = (ROOT / 'Notebooks/trainhybrid.ipynb').read_text(encoding='utf-8')
        nb = json.loads(nb_text)
        joined = '\n'.join(''.join(cell.get('source', [])) for cell in nb.get('cells', []))
        self.assertIn('git clone -b dev https://github.com/lecuong2512/CheXNet', joined)
        self.assertIn('--deploy-path', joined)
        self.assertIn('/content/drive/MyDrive/CheXNet/v3_retrain', joined)


if __name__ == '__main__':
    unittest.main()
