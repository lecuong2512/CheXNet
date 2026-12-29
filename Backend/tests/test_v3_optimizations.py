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
    extract_optimal_thresholds,
    extract_state_dict,
    load_checkpoint_safe,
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
        self.assertIn('--nih-test-txt', joined)

    def test_txt_dataset_loader_and_extended_metrics(self):
        import importlib.util
        import numpy as np
        from PIL import Image
        import torchvision.transforms as transforms

        spec = importlib.util.spec_from_file_location('root_main_under_test', ROOT / 'main.py')
        root_main = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(root_main)

        with tempfile.TemporaryDirectory() as tmpdir:
            img_dir = Path(tmpdir)
            for fname in ['nih_neg.png', 'nih_pos.png']:
                Image.new('RGB', (64, 64), color=(110, 110, 110)).save(img_dir / fname)

            # 14 disease columns (Atelectasis..Hernia); row 0 all zeros -> No Finding=1
            row0 = 'nih_neg.png ' + ' '.join(['0'] * 14)
            # Cardiomegaly (idx 1 of 14, idx 2 of 15) = 1 -> No Finding=0
            d14 = ['0'] * 14
            d14[1] = '1'
            row1 = 'nih_pos.png ' + ' '.join(d14)
            txt_path = img_dir / 'nih_mini.txt'
            txt_path.write_text(row0 + '\n' + row1 + '\n', encoding='utf-8')

            ds = DatasetGenerator(str(img_dir), str(txt_path), transform=transforms.Resize((384, 384), antialias=True))
            self.assertEqual(len(ds), 2)
            self.assertEqual(ds.sources, ['NIH', 'NIH'])
            _, lbl0, m0, s0 = ds[0]
            _, lbl1, m1, s1 = ds[1]
            self.assertEqual(int(lbl0[0].item()), 1)
            self.assertEqual(float(lbl0[1:].sum().item()), 0.0)
            self.assertEqual(int(lbl1[0].item()), 0)
            self.assertEqual(int(lbl1[2].item()), 1)
            self.assertEqual(int(s0.item()), 0)
            self.assertEqual(float(m0.sum().item()), 0.0)
            self.assertEqual(float(m1.sum().item()), 0.0)

        rng = np.random.RandomState(7)
        y_syn = (rng.rand(40, 15) > 0.7).astype(np.float32)
        p_syn = np.clip(y_syn * 0.65 + rng.rand(40, 15) * 0.35, 0.01, 0.99).astype(np.float32)
        thrs = np.full(15, 0.5, dtype=np.float32)
        pc_rows, overall, sum_rows = root_main.compute_extended_split_metrics(
            y_syn, p_syn, thrs, DatasetGenerator.DISEASE_COLUMNS,
            pt_hits=8, pt_tot=10, sdice_sum=4.2, sdice_cnt=10, n_bootstraps=30,
        )
        self.assertEqual(len(pc_rows), 15)
        self.assertEqual(len(sum_rows), 4)
        for key in ('Macro_AUROC_15', 'Macro_Sens_at_ValThr', 'Macro_Spec_at_ValThr', 'Macro_PPV_at_ValThr',
                    'Macro_NPV_at_ValThr', 'Macro_MCC', 'Mean_ECE_10bin', 'Macro_Spec_at_Sens90', 'LRAP'):
            self.assertTrue(np.isfinite(overall[key]), f"Non-finite metric {key}: {overall[key]}")

    def test_load_checkpoint_safe_meta_and_extract_optimal_thresholds(self):
        thrs = np.linspace(0.25, 0.75, 15, dtype=np.float32)
        payload = {
            'model_size': 'large',
            'img_size': 384,
            'optimal_thresholds': thrs.tolist(),
            'state_dict': {'w': torch.zeros(2, 2)},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            p = os.path.join(tmpdir, 'clean_deploy.pth')
            torch.save(payload, p)
            loaded, meta = load_checkpoint_safe(p, device=torch.device('cpu'), return_meta=True)
            self.assertTrue(meta['weights_only_loaded'])
            extracted = extract_optimal_thresholds(loaded, expected_len=15)
            self.assertIsNotNone(extracted)
            self.assertEqual(len(extracted), 15)
            self.assertAlmostEqual(extracted[0], 0.25, places=5)
        self.assertIsNone(extract_optimal_thresholds({'optimal_thresholds': [0.5, 1.5]}, expected_len=2))
        self.assertIsNone(extract_optimal_thresholds({'optimal_thresholds': [0.5]}, expected_len=15))


if __name__ == '__main__':
    unittest.main()
