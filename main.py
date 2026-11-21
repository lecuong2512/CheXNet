# main.py
import os
import sys
import argparse
import torch
try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

# Fix lỗi thanh tiến trình tqdm bị nhảy nhiều dòng trong Colab khi chạy bằng !python
# Bằng cách giả lập môi trường terminal (TTY), tqdm sẽ dùng \r để đè dòng thay vì \n
if not sys.stderr.isatty():
    class DummyTTY(object):
        def __init__(self, stream):
            self.stream = stream
        def __getattr__(self, attr):
            return getattr(self.stream, attr)
        def isatty(self):
            return True
    sys.stderr = DummyTTY(sys.stderr)
    
    # Ép tất cả các thanh tiến trình (kể cả tải song song của HF) ghi đè lên cùng 1 dòng
    try:
        from tqdm import tqdm
        from functools import partialmethod
        tqdm.__init__ = partialmethod(tqdm.__init__, position=0)
    except ImportError:
        pass

# Đảm bảo bật lại thanh tiến trình nếu trước đó đã tắt
if "HF_HUB_DISABLE_PROGRESS_BARS" in os.environ:
    del os.environ["HF_HUB_DISABLE_PROGRESS_BARS"]

# =========================================================================
# Thêm thư mục Models vào sys.path để import đúng trên Colab
# =========================================================================
current_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
models_dir = os.path.join(current_dir, 'Models')
if models_dir not in sys.path:
    sys.path.insert(0, models_dir)
# =========================================================================

from TrainModel import HybridTrainer
from config import TensorCoreConfig
from checkpoint_utils import load_checkpoint_safe, extract_state_dict


class TeeLogger:
    """Ghi đồng thời stdout/stderr ra console và file log (flush từng lần ghi)."""

    def __init__(self, stream, log_file):
        self._stream = stream
        self._log_file = log_file

    def write(self, data):
        self._stream.write(data)
        self._log_file.write(data)
        self._log_file.flush()

    def flush(self):
        self._stream.flush()
        self._log_file.flush()

    def isatty(self):
        return getattr(self._stream, 'isatty', lambda: False)()

    def __getattr__(self, attr):
        return getattr(self._stream, attr)


def setup_tee_logging(log_file_path: str):
    """Mở file log UTF-8 và gắn TeeLogger vào sys.stdout / sys.stderr."""
    os.makedirs(os.path.dirname(os.path.abspath(log_file_path)), exist_ok=True)
    fh = open(log_file_path, 'a', encoding='utf-8', errors='replace', buffering=1)
    sys.stdout = TeeLogger(sys.stdout, fh)
    sys.stderr = TeeLogger(sys.stderr, fh)
    print(f"📝 Logging active -> {log_file_path}")
    return fh


def parse_args():
    parser = argparse.ArgumentParser(description="Hybrid CNN-ViT Multi-Label Chest X-ray Training & Evaluation")
    parser.add_argument('--mode', type=str, choices=['train', 'resume', 'test', '1', '2', '3'], default=None,
                        help="Chế độ chạy: train (1), resume (2), hoặc test (3). Để trống để chạy menu tương tác.")
    parser.add_argument('--model-size', type=str, choices=['base', 'large'], default=None,
                        help="Kích thước cặp backbone: 'base' (125.3M) hoặc 'large' (279.1M)")
    parser.add_argument('--img-size', type=int, choices=[256, 384], default=384,
                        help="Kích thước ảnh đầu vào (256 hoặc 384, mặc định 384)")
    parser.add_argument('--batch-size', type=int, default=0,
                        help="Batch size (0 = tự động chọn cấu hình tối ưu theo phần cứng)")
    parser.add_argument('--grad-accum', type=int, default=1,
                        help="Số bước tích lũy gradient (effective batch size = batch_size * grad_accum)")
    parser.add_argument('--grad-checkpoint', type=str, choices=['auto', 'true', 'false'], default='auto',
                        help="Bật/tắt Gradient Checkpointing ('auto' bật cho Large trên GPU <65GB)")
    parser.add_argument('--epochs', type=int, default=15,
                        help="Số epoch tối đa (mặc định 15 — đủ cho Stage 1 + Stage 2 + Cooldown)")
    parser.add_argument('--stage1-epochs', type=int, default=0,
                        help="Ép chuyển sang Stage 2 sau N epochs (0 = tự động theo ngưỡng Dice/AUROC)")
    parser.add_argument('--data-dir', type=str, default='Database', help="Thư mục chứa ảnh")
    parser.add_argument('--train-csv', type=str, default='Dataset/train_list.csv', help="File CSV Train")
    parser.add_argument('--val-csv', type=str, default='Dataset/val_list.csv', help="File CSV Val")
    parser.add_argument('--test-csv', type=str, default='Dataset/test_list.csv', help="File CSV Test")
    parser.add_argument('--nih-test-txt', type=str, default=None,
                        help="Đường dẫn tùy chọn tới NIH test_list.txt (vd Dataset/nih_test_list.txt) để đánh giá đối chiếu song song")
    parser.add_argument('--model-path', type=str, default=None,
                        help="Đường dẫn lưu/đọc file model đầy đủ (_full.pth)")
    parser.add_argument('--deploy-path', type=str, default=None,
                        help="Đường dẫn lưu/đọc bản model tối giản triển khai (_deploy.pth)")
    parser.add_argument('--resume-path', type=str, default=None,
                        help="Đường dẫn checkpoint để resume (.pth)")
    parser.add_argument('--save-dir', type=str, default='Results',
                        help="Thư mục lưu kết quả đánh giá (Test mode)")
    parser.add_argument('--log-dir', type=str, default=None,
                        help="Thư mục lưu CSV/JSONL/biểu đồ và log quá trình train/test")
    parser.add_argument('--log-file', type=str, default=None,
                        help="Đường dẫn file .log chi tiết (mặc định tự sinh trong --log-dir nếu có)")
    parser.add_argument('--preload', action='store_true',
                        help="Đọc trước toàn bộ ảnh vào RAM dưới dạng bytes thô")
    parser.add_argument('--num-workers-preload', type=int, default=8,
                        help="Số luồng đọc song song khi preload vào RAM")
    parser.add_argument('--num-workers', type=int, default=8,
                        help="Số luồng DataLoader khi train/test")
    parser.add_argument('--compile', action='store_true',
                        help="Bật torch.compile (PyTorch 2.0+)")
    parser.add_argument('--tta-views', type=int, choices=[1, 2, 4], default=4,
                        help="Số góc nhìn TTA khi Test: 1 (không TTA), 2 (Crop+Flip), 4 (Crop+Flip + FullResize+Flip)")
    return parser.parse_args()


def main():
    args = parse_args()

    resolved_log_file = args.log_file
    if not resolved_log_file and args.log_dir and args.mode is not None:
        m_low = args.mode.lower()
        prefix = 'eval' if m_low in ('test', '3') else 'train'
        tag = args.model_size or 'hybrid'
        resolved_log_file = os.path.join(args.log_dir, f"{prefix}_{tag}.log")
    if resolved_log_file:
        setup_tee_logging(resolved_log_file)

    print("\n" + "=" * 80)
    print("Group Project: Hybrid CNN-ViT Multi-Label Chest X-ray Classification")
    print("Architecture: ConvNeXtV2 & SwinV2 | Residual Masking (v3 Optimized)")
    print("=" * 80 + "\n")

    if args.mode is not None:
        m = args.mode.lower()
        if m in ('train', '1'):
            runTrain(resume=False, args=args)
        elif m in ('resume', '2'):
            runTrain(resume=True, args=args)
        elif m in ('test', '3'):
            runTest(args=args)
        return

    print("Chọn chế độ:")
    print("  1. Train mới từ đầu")
    print("  2. Train tiếp từ checkpoint cũ (Resume)")
    print("  3. Test / Đánh giá")
    mode_choice = input("Lựa chọn [1/2/3]: ").strip()

    if mode_choice == '1':
        runTrain(resume=False)
    elif mode_choice == '2':
        runTrain(resume=True)
    elif mode_choice == '3':
        runTest()
    else:
        print("❌ Lựa chọn không hợp lệ.")


# ─────────────────────────────────────────────────────────────────────────────
def runTrain(resume: bool = False, args=None):
    print("\n[MODE] Khởi tạo huấn luyện Mô hình Lai")
    cli_mode = (args is not None and args.mode is not None)

    resume_path = None
    ckpt_model_size = None
    ckpt_img_size = None

    # ── A. Nếu resume: load checkpoint trước để tự động điền model_size / img_size
    if resume:
        if cli_mode:
            resume_path = args.resume_path or args.model_path or 'Trainedmodel/hybrid_model.pth'
        else:
            resume_path = input(
                "\n📂 Đường dẫn checkpoint cũ (.pth) [Trainedmodel/hybrid_model.pth]: "
            ).strip() or 'Trainedmodel/hybrid_model.pth'

        if os.path.isfile(resume_path):
            device_tmp = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            ckpt_tmp = load_checkpoint_safe(resume_path, device_tmp)
            ckpt_model_size = ckpt_tmp.get('model_size', None)
            ckpt_img_size   = ckpt_tmp.get('img_size',   None)
            ckpt_epoch      = ckpt_tmp.get('epoch',      '?')
            ckpt_stage      = ckpt_tmp.get('stage',      '?')
            ckpt_auroc      = ckpt_tmp.get('best_auroc', 0.0)
            print(f"\n✅ Checkpoint tìm thấy:")
            print(f"   Đã train đến epoch {ckpt_epoch}, stage {ckpt_stage}, "
                  f"best AUROC = {ckpt_auroc:.4f}")
            if ckpt_model_size:
                print(f"   model_size={ckpt_model_size}, img_size={ckpt_img_size}")
            del ckpt_tmp
        else:
            print(f"⚠️  Không tìm thấy '{resume_path}' — sẽ bắt đầu như train mới.")
            resume_path = None

    if cli_mode:
        model_size = args.model_size or ckpt_model_size or 'base'
        img_size = args.img_size or ckpt_img_size or 384
        grad_ckpt_flag = None if args.grad_checkpoint == 'auto' else (args.grad_checkpoint == 'true')
        config = TensorCoreConfig.get_optimal_hybrid_config(model_size, img_size, grad_checkpointing=grad_ckpt_flag)
        TensorCoreConfig.print_config(config)
        trBatchSize = args.batch_size if args.batch_size > 0 else config['batch_size']
        pathDirData = args.data_dir
        pathFileTrain = args.train_csv
        pathFileVal = args.val_csv
        default_model_path = f"Trainedmodel/hybrid_{model_size}_full.pth"
        pathModel = args.model_path or default_model_path
        pathModelDeploy = args.deploy_path
        logDir = args.log_dir
        preload_images = args.preload
        num_workers_preload = args.num_workers_preload
        trMaxEpoch = args.epochs
        num_workers_train = args.num_workers
        use_torch_compile = args.compile
        grad_accum_steps = args.grad_accum
        stage1_max_epochs = args.stage1_epochs if args.stage1_epochs > 0 else None
    else:
        grad_ckpt_flag = None
        pathModelDeploy = None
        logDir = None
        grad_accum_steps = 1
        stage1_max_epochs = None
        # ── B. Chọn Backbone
        print("\n🏗️ Chọn cặp Backbone:")
        print("  1. Base-Base (ConvNeXtV2-Base + SwinV2-Base)  — 125.3M params | VRAM 12–16 GB")
        print("  2. Large-Large (ConvNeXtV2-Large + SwinV2-Large) — 279.1M params | VRAM > 24 GB")
        if resume and ckpt_model_size:
            default_bb = '2' if ckpt_model_size == 'large' else '1'
            bb_choice = input(f"Lựa chọn [1/2] (mặc định {default_bb} từ checkpoint): ").strip() or default_bb
        else:
            bb_choice = input("Lựa chọn [1/2]: ").strip() or "1"
        model_size = 'large' if bb_choice == '2' else 'base'

        # ── C. Chọn Kích thước ảnh
        print("\n📐 Chọn kích thước ảnh đầu vào:")
        print("  1. 256×256 (Tốc độ nhanh, tiết kiệm VRAM)")
        print("  2. 384×384 (Độ phân giải cao, khuyến nghị cho VinDr)")
        if resume and ckpt_img_size:
            default_sz = '2' if ckpt_img_size == 384 else '1'
            sz_choice = input(f"Lựa chọn [1/2] (mặc định {default_sz} từ checkpoint): ").strip() or default_sz
        else:
            sz_choice = input("Lựa chọn [1/2]: ").strip() or "2"
        img_size = 384 if sz_choice == '2' else 256

        # ── D. Phân tích phần cứng & Batch Size
        config = TensorCoreConfig.get_optimal_hybrid_config(model_size, img_size)
        TensorCoreConfig.print_config(config)

        use_optimal = input("\nSử dụng Batch Size đề xuất? [y/n]: ").strip().lower()
        if use_optimal == 'y':
            trBatchSize = config['batch_size']
        else:
            trBatchSize = int(input("Nhập Batch Size thủ công (VD: 8, 16, 32): ").strip())

        # ── E. Đường dẫn dữ liệu
        print("\n📂 Cấu hình đường dẫn dữ liệu:")
        pathDirData   = input("Thư mục chứa ảnh [Database/]: ").strip() or 'Database'
        pathFileTrain = input("File CSV Train [Dataset/train_list.csv]: ").strip() or 'Dataset/train_list.csv'
        pathFileVal   = input("File CSV Val   [Dataset/val_list.csv]: ").strip() or 'Dataset/val_list.csv'
        default_model_path = 'Trainedmodel/hybrid_base.pth' if model_size == 'base' else 'Trainedmodel/hybrid_model.pth'
        pathModel     = input(f"Đường dẫn lưu model [{default_model_path}]: ").strip() or default_model_path

        # ── F. Preload vào RAM
        print("\n💾 Preload dữ liệu vào RAM:")
        print("  1. Không — đọc ảnh từ đĩa mỗi epoch (an toàn, ít RAM)")
        print("  2. Có    — đọc toàn bộ vào RAM 1 lần (train nhanh hơn, cần nhiều RAM)")
        preload_choice = input("Lựa chọn [1/2]: ").strip() or "1"
        preload_images = (preload_choice == '2')
        num_workers_preload = 8
        if preload_images:
            nw = input("Số threads đọc song song [8]: ").strip()
            num_workers_preload = int(nw) if nw else 8

        # ── G. Số epoch (khuyến nghị 14-15 epoch thay vì 50 để tránh overfit ở Stage 2)
        trMaxEpoch = int(input("\nSố Epoch tối đa cho lần chạy này [15]: ").strip() or "15")

        # ── H. Số lượng tiến trình tải ảnh
        print("\n⚙️ Cấu hình luồng tải dữ liệu:")
        print("  Trên Windows, num_workers cao có thể gây lỗi 1455 (hết bộ nhớ ảo/pagefile).")
        print("  Nếu bị lỗi 1455, hãy giảm xuống 2 hoặc 4.")
        nw_input = input("  Số luồng đọc ảnh (num_workers) [12]: ").strip()
        num_workers_train = int(nw_input) if nw_input else 12

        # ── I. torch.compile (công tắc cứng)
        print("\n⚡ torch.compile:")
        print("  Tăng tốc 10-20% nhưng có thể gây lỗi khi dùng multi-GPU.")
        use_compile_input = input("  Bật torch.compile? [y/n, mặc định n]: ").strip().lower()
        use_torch_compile = (use_compile_input == 'y')

    print("\n" + "=" * 80)
    if resume and resume_path:
        print(f"🔄 TIẾP TỤC HUẤN LUYỆN ({model_size.upper()}, {img_size}px) TỪ CHECKPOINT")
    else:
        print(f"🚀 BẮT ĐẦU HUẤN LUYỆN MỚI ({model_size.upper()}, {img_size}px) — 2 GIAI ĐOẠN")
    print("=" * 80)

    HybridTrainer.train(
        pathDirData=pathDirData,
        pathFileTrain=pathFileTrain,
        pathFileVal=pathFileVal,
        model_size=model_size,
        img_size=img_size,
        trBatchSize=trBatchSize,
        trMaxEpoch=trMaxEpoch,
        pathModel=pathModel,
        preload_images=preload_images,
        num_workers_preload=num_workers_preload,
        resume_path=resume_path,
        use_torch_compile=use_torch_compile,
        num_workers_train=num_workers_train,
        pathModelDeploy=pathModelDeploy,
        log_dir=logDir,
        grad_accum_steps=grad_accum_steps,
        grad_checkpointing=grad_ckpt_flag,
        stage1_max_epochs=stage1_max_epochs,
    )


# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# Các hàm tính chỉ số lâm sàng & đánh giá đa tập (dùng chung với compare_models)
# ─────────────────────────────────────────────────────────────────────────────

def load_seen_image_names(csv_paths):
    """Đọc tập tên ảnh ('Image Index') đã thấy trong train/val CSV để kiểm tra overlap."""
    import pandas as pd

    seen = set()
    for path in (csv_paths or []):
        if not path or not os.path.isfile(path):
            continue
        try:
            df = pd.read_csv(path, usecols=['Image Index'])
            seen.update(df['Image Index'].dropna().astype(str).str.strip().tolist())
        except Exception:
            try:
                with open(path, 'r', encoding='utf-8', errors='replace') as f:
                    for line in f:
                        parts = line.strip().split()
                        if parts and not line.lower().startswith('image'):
                            seen.add(parts[0].split(',')[0].strip())
            except Exception:
                pass
    return seen


def fast_auroc_matrix(y, p):
    """Vectorized Mann-Whitney U AUROC cho toàn bộ C cột cùng lúc (nhanh gấp 50-100x)."""
    import numpy as np
    from scipy.stats import rankdata

    ranks = rankdata(p, axis=0)
    n_pos = y.sum(axis=0).astype(np.float64)
    n_neg = float(y.shape[0]) - n_pos
    sum_pos_ranks = (ranks * y).sum(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        auc_c = (sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)
    auc_c[(n_pos <= 0) | (n_neg <= 0)] = np.nan
    return auc_c


def fast_prauc_matrix(y, p):
    """Vectorized Average Precision (PR-AUC) từng cột để tính bootstrap nhanh."""
    import numpy as np

    order = np.argsort(-p, axis=0, kind='mergesort')
    y_sorted = np.take_along_axis(y, order, axis=0).astype(np.float64)
    tp = np.cumsum(y_sorted, axis=0)
    ranks = np.arange(1, y.shape[0] + 1, dtype=np.float64)[:, None]
    n_pos = y_sorted.sum(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        ap = ((tp / ranks) * y_sorted).sum(axis=0) / n_pos
    ap[n_pos <= 0] = np.nan
    return ap


def compute_ece_10bin(y_true, y_prob, n_bins: int = 10) -> float:
    """Tính Expected Calibration Error (ECE, 10 bin đều nhau trên [0, 1])."""
    import numpy as np

    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if y_true.size == 0:
        return float('nan')
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = float(y_true.size)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if b == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc_bin = float(y_true[mask].mean())
            conf_bin = float(y_prob[mask].mean())
            ece += (cnt / n_total) * abs(acc_bin - conf_bin)
    return float(ece)


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def _spec_at_sens_and_sens_at_spec(y_col, p_col, target: float = 0.90):
    import numpy as np
    from sklearn.metrics import roc_curve

    if len(np.unique(y_col)) < 2:
        return float('nan'), float('nan')
    fpr, tpr, _ = roc_curve(y_col, p_col)
    spec = 1.0 - fpr
    idx_sens = np.where(tpr >= target)[0]
    spec_at_sens = float(np.max(spec[idx_sens])) if len(idx_sens) > 0 else float('nan')
    idx_spec = np.where(spec >= target)[0]
    sens_at_spec = float(np.max(tpr[idx_spec])) if len(idx_spec) > 0 else float('nan')
    return spec_at_sens, sens_at_spec


def compute_extended_split_metrics(
    allTargets,
    allPreds,
    optimal_thresholds,
    class_names,
    pt_hits: int = 0,
    pt_tot: int = 0,
    sdice_sum: float = 0.0,
    sdice_cnt: int = 0,
    n_bootstraps: int = 500,
):
    """
    Tính bộ chỉ số lâm sàng & calibration mở rộng cho từng lớp và toàn cục.
    Trả về `(per_class_rows, overall_summary_dict, summary_rows)`.
    """
    import math
    import numpy as np
    from sklearn.metrics import (
        roc_auc_score, average_precision_score, f1_score,
        hamming_loss, accuracy_score,
        label_ranking_average_precision_score, label_ranking_loss, coverage_error,
    )

    y = np.asarray(allTargets, dtype=np.float32)
    p = np.asarray(allPreds, dtype=np.float32)
    thrs = np.asarray(optimal_thresholds, dtype=np.float32)
    n, num_classes = y.shape

    bin_fixed = (p >= 0.5).astype(int)
    bin_opt = (p >= thrs[None, :]).astype(int)

    # Bootstrap per-class 95% CI cho AUROC & PR-AUC
    auc_ci_low = np.full(num_classes, np.nan)
    auc_ci_high = np.full(num_classes, np.nan)
    pr_ci_low = np.full(num_classes, np.nan)
    pr_ci_high = np.full(num_classes, np.nan)
    if n > 1 and n_bootstraps > 0:
        rng = np.random.RandomState(42)
        boot_auc = np.full((n_bootstraps, num_classes), np.nan)
        boot_pr = np.full((n_bootstraps, num_classes), np.nan)
        for b in range(n_bootstraps):
            idx = rng.randint(0, n, size=n)
            yb, pb = y[idx], p[idx]
            boot_auc[b] = fast_auroc_matrix(yb, pb)
            boot_pr[b] = fast_prauc_matrix(yb, pb)
        for c in range(num_classes):
            va = boot_auc[:, c][~np.isnan(boot_auc[:, c])]
            vp = boot_pr[:, c][~np.isnan(boot_pr[:, c])]
            if len(va) > 0:
                auc_ci_low[c], auc_ci_high[c] = np.percentile(va, [2.5, 97.5])
            if len(vp) > 0:
                pr_ci_low[c], pr_ci_high[c] = np.percentile(vp, [2.5, 97.5])

    per_class_rows = []
    for c, name in enumerate(class_names):
        yc = y[:, c]
        pc = p[:, c]
        has_both = len(np.unique(yc)) > 1
        try:
            auc = float(roc_auc_score(yc, pc)) if has_both else float('nan')
        except Exception:
            auc = float('nan')
        try:
            pr_auc = float(average_precision_score(yc, pc)) if yc.sum() > 0 else float('nan')
        except Exception:
            pr_auc = float('nan')

        pred_c = bin_opt[:, c]
        gt_c = yc.astype(int)
        tp = int(((pred_c == 1) & (gt_c == 1)).sum())
        fp = int(((pred_c == 1) & (gt_c == 0)).sum())
        tn = int(((pred_c == 0) & (gt_c == 0)).sum())
        fn = int(((pred_c == 0) & (gt_c == 1)).sum())
        support_pos = int(gt_c.sum())
        prevalence_pct = _safe_div(100.0 * support_pos, float(n))

        sens = _safe_div(tp, tp + fn)
        spec = _safe_div(tn, tn + fp)
        ppv = _safe_div(tp, tp + fp)
        npv = _safe_div(tn, tn + fn)
        f1_fixed = float(f1_score(gt_c, bin_fixed[:, c], zero_division=0))
        f1_opt = float(f1_score(gt_c, pred_c, zero_division=0))
        bal_acc = 0.5 * (sens + spec)
        youden_j = sens + spec - 1.0
        mcc_den = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        mcc = float((tp * tn - fp * fn) / mcc_den) if mcc_den > 0 else 0.0

        spec_s90, sens_sp90 = _spec_at_sens_and_sens_at_spec(gt_c, pc, target=0.90)
        brier = float(np.mean((pc - yc) ** 2)) if n > 0 else float('nan')
        ece = compute_ece_10bin(yc, pc, n_bins=10)

        per_class_rows.append({
            'Disease': name,
            'AUROC': round(auc, 5) if not np.isnan(auc) else np.nan,
            'AUROC_CI95_Low': round(float(auc_ci_low[c]), 5) if not np.isnan(auc_ci_low[c]) else np.nan,
            'AUROC_CI95_High': round(float(auc_ci_high[c]), 5) if not np.isnan(auc_ci_high[c]) else np.nan,
            'PR_AUC': round(pr_auc, 5) if not np.isnan(pr_auc) else np.nan,
            'PRAUC_CI95_Low': round(float(pr_ci_low[c]), 5) if not np.isnan(pr_ci_low[c]) else np.nan,
            'PRAUC_CI95_High': round(float(pr_ci_high[c]), 5) if not np.isnan(pr_ci_high[c]) else np.nan,
            'Val_Thr': round(float(thrs[c]), 5),
            'Sens_at_ValThr': round(sens, 5),
            'Spec_at_ValThr': round(spec, 5),
            'PPV_at_ValThr': round(ppv, 5),
            'NPV_at_ValThr': round(npv, 5),
            'F1_at_0.5': round(f1_fixed, 5),
            'F1_at_ValThr': round(f1_opt, 5),
            'Balanced_Acc_at_ValThr': round(bal_acc, 5),
            'Youden_J_at_ValThr': round(youden_j, 5),
            'MCC_at_ValThr': round(mcc, 5),
            'Spec_at_Sens90': round(spec_s90, 5) if not np.isnan(spec_s90) else np.nan,
            'Sens_at_Spec90': round(sens_sp90, 5) if not np.isnan(sens_sp90) else np.nan,
            'Brier_Score': round(brier, 5),
            'ECE_10bin': round(ece, 5),
            'TP': tp,
            'FP': fp,
            'TN': tn,
            'FN': fn,
            'Support_Pos': support_pos,
            'Prevalence_Pct': round(prevalence_pct, 3),
        })

    def _agg(rows_subset, label, is_weighted=False):
        weights = np.array([max(0, r['Support_Pos']) for r in rows_subset], dtype=np.float64)
        def _mean_col(col):
            vals = np.array([r[col] for r in rows_subset], dtype=np.float64)
            valid = ~np.isnan(vals)
            if not valid.any():
                return np.nan
            if is_weighted and weights[valid].sum() > 0:
                return float(np.average(vals[valid], weights=weights[valid]))
            return float(np.mean(vals[valid]))

        tp_s = sum(r['TP'] for r in rows_subset)
        fp_s = sum(r['FP'] for r in rows_subset)
        tn_s = sum(r['TN'] for r in rows_subset)
        fn_s = sum(r['FN'] for r in rows_subset)
        return {
            'Disease': label,
            'AUROC': round(_mean_col('AUROC'), 5),
            'AUROC_CI95_Low': round(_mean_col('AUROC_CI95_Low'), 5),
            'AUROC_CI95_High': round(_mean_col('AUROC_CI95_High'), 5),
            'PR_AUC': round(_mean_col('PR_AUC'), 5),
            'PRAUC_CI95_Low': round(_mean_col('PRAUC_CI95_Low'), 5),
            'PRAUC_CI95_High': round(_mean_col('PRAUC_CI95_High'), 5),
            'Val_Thr': round(_mean_col('Val_Thr'), 5),
            'Sens_at_ValThr': round(_mean_col('Sens_at_ValThr'), 5),
            'Spec_at_ValThr': round(_mean_col('Spec_at_ValThr'), 5),
            'PPV_at_ValThr': round(_mean_col('PPV_at_ValThr'), 5),
            'NPV_at_ValThr': round(_mean_col('NPV_at_ValThr'), 5),
            'F1_at_0.5': round(_mean_col('F1_at_0.5'), 5),
            'F1_at_ValThr': round(_mean_col('F1_at_ValThr'), 5),
            'Balanced_Acc_at_ValThr': round(_mean_col('Balanced_Acc_at_ValThr'), 5),
            'Youden_J_at_ValThr': round(_mean_col('Youden_J_at_ValThr'), 5),
            'MCC_at_ValThr': round(_mean_col('MCC_at_ValThr'), 5),
            'Spec_at_Sens90': round(_mean_col('Spec_at_Sens90'), 5),
            'Sens_at_Spec90': round(_mean_col('Sens_at_Spec90'), 5),
            'Brier_Score': round(_mean_col('Brier_Score'), 5),
            'ECE_10bin': round(_mean_col('ECE_10bin'), 5),
            'TP': tp_s,
            'FP': fp_s,
            'TN': tn_s,
            'FN': fn_s,
            'Support_Pos': int(sum(r['Support_Pos'] for r in rows_subset)),
            'Prevalence_Pct': round(_mean_col('Prevalence_Pct'), 3),
        }

    macro15 = _agg(per_class_rows, 'Macro_15_Classes', is_weighted=False)
    macro14 = _agg(per_class_rows[1:], 'Macro_14_Diseases', is_weighted=False)
    weighted15 = _agg(per_class_rows, 'Weighted_15_Classes', is_weighted=True)

    # Micro metrics trên toàn bộ ma trận [N, 15]
    y_int = y.astype(int)
    tp_all = int(((bin_opt == 1) & (y_int == 1)).sum())
    fp_all = int(((bin_opt == 1) & (y_int == 0)).sum())
    tn_all = int(((bin_opt == 0) & (y_int == 0)).sum())
    fn_all = int(((bin_opt == 0) & (y_int == 1)).sum())
    try:
        micro_auc = float(roc_auc_score(y_int.ravel(), p.ravel())) if len(np.unique(y_int)) > 1 else float('nan')
    except Exception:
        micro_auc = float('nan')
    try:
        micro_pr = float(average_precision_score(y_int.ravel(), p.ravel())) if y_int.sum() > 0 else float('nan')
    except Exception:
        micro_pr = float('nan')
    micro_f1_05 = float(f1_score(y_int, bin_fixed, average='micro', zero_division=0))
    micro_f1_opt = float(f1_score(y_int, bin_opt, average='micro', zero_division=0))
    samples_f1_opt = float(f1_score(y_int, bin_opt, average='samples', zero_division=0)) if n > 0 else 0.0
    micro_sens = _safe_div(tp_all, tp_all + fn_all)
    micro_spec = _safe_div(tn_all, tn_all + fp_all)
    micro_ppv = _safe_div(tp_all, tp_all + fp_all)
    micro_npv = _safe_div(tn_all, tn_all + fn_all)
    micro_mcc_d = math.sqrt(float((tp_all + fp_all) * (tp_all + fn_all) * (tn_all + fp_all) * (tn_all + fn_all)))
    micro_mcc = float((tp_all * tn_all - fp_all * fn_all) / micro_mcc_d) if micro_mcc_d > 0 else 0.0
    micro_row = {
        'Disease': 'Micro_All',
        'AUROC': round(micro_auc, 5) if not np.isnan(micro_auc) else np.nan,
        'AUROC_CI95_Low': np.nan,
        'AUROC_CI95_High': np.nan,
        'PR_AUC': round(micro_pr, 5) if not np.isnan(micro_pr) else np.nan,
        'PRAUC_CI95_Low': np.nan,
        'PRAUC_CI95_High': np.nan,
        'Val_Thr': np.nan,
        'Sens_at_ValThr': round(micro_sens, 5),
        'Spec_at_ValThr': round(micro_spec, 5),
        'PPV_at_ValThr': round(micro_ppv, 5),
        'NPV_at_ValThr': round(micro_npv, 5),
        'F1_at_0.5': round(micro_f1_05, 5),
        'F1_at_ValThr': round(micro_f1_opt, 5),
        'Balanced_Acc_at_ValThr': round(0.5 * (micro_sens + micro_spec), 5),
        'Youden_J_at_ValThr': round(micro_sens + micro_spec - 1.0, 5),
        'MCC_at_ValThr': round(micro_mcc, 5),
        'Spec_at_Sens90': np.nan,
        'Sens_at_Spec90': np.nan,
        'Brier_Score': round(float(np.mean((p - y) ** 2)), 5) if n > 0 else np.nan,
        'ECE_10bin': round(compute_ece_10bin(y.ravel(), p.ravel(), 10), 5),
        'TP': tp_all,
        'FP': fp_all,
        'TN': tn_all,
        'FN': fn_all,
        'Support_Pos': int(y_int.sum()),
        'Prevalence_Pct': round(_safe_div(100.0 * int(y_int.sum()), float(y_int.size)), 3),
    }

    # Global multi-label ranking & accuracy metrics
    h_loss = float(hamming_loss(y_int, bin_opt)) if n > 0 else float('nan')
    exact_match = float(accuracy_score(y_int, bin_opt)) if n > 0 else float('nan')
    try:
        lrap = float(label_ranking_average_precision_score(y_int, p)) if n > 0 else float('nan')
    except Exception:
        lrap = float('nan')
    try:
        rank_loss = float(label_ranking_loss(y_int, p)) if n > 0 else float('nan')
    except Exception:
        rank_loss = float('nan')
    try:
        cov_err = float(coverage_error(y_int, p)) if n > 0 else float('nan')
    except Exception:
        cov_err = float('nan')

    overall = {
        'Num_Images': int(n),
        'Macro_AUROC_15': macro15['AUROC'],
        'Macro_AUROC_14': macro14['AUROC'],
        'Weighted_AUROC_15': weighted15['AUROC'],
        'Micro_AUROC_15': micro_row['AUROC'],
        'Macro_PRAUC_15': macro15['PR_AUC'],
        'Macro_PRAUC_14': macro14['PR_AUC'],
        'Weighted_PRAUC_15': weighted15['PR_AUC'],
        'Micro_PRAUC_15': micro_row['PR_AUC'],
        'Macro_F1_at_0.5': macro15['F1_at_0.5'],
        'Macro_F1_at_ValThr': macro15['F1_at_ValThr'],
        'Micro_F1_at_ValThr': round(micro_f1_opt, 5),
        'Samples_F1_at_ValThr': round(samples_f1_opt, 5),
        'Macro_Sens_at_ValThr': macro15['Sens_at_ValThr'],
        'Macro_Spec_at_ValThr': macro15['Spec_at_ValThr'],
        'Macro_PPV_at_ValThr': macro15['PPV_at_ValThr'],
        'Macro_NPV_at_ValThr': macro15['NPV_at_ValThr'],
        'Macro_Balanced_Acc': macro15['Balanced_Acc_at_ValThr'],
        'Macro_Youden_J': macro15['Youden_J_at_ValThr'],
        'Macro_MCC': macro15['MCC_at_ValThr'],
        'Macro_Spec_at_Sens90': macro15['Spec_at_Sens90'],
        'Macro_Sens_at_Spec90': macro15['Sens_at_Spec90'],
        'Mean_Brier_Score': macro15['Brier_Score'],
        'Mean_ECE_10bin': macro15['ECE_10bin'],
        'Hamming_Loss': round(h_loss, 5) if not np.isnan(h_loss) else np.nan,
        'Exact_Match_Acc': round(exact_match, 5) if not np.isnan(exact_match) else np.nan,
        'LRAP': round(lrap, 5) if not np.isnan(lrap) else np.nan,
        'Label_Ranking_Loss': round(rank_loss, 5) if not np.isnan(rank_loss) else np.nan,
        'Coverage_Error': round(cov_err, 5) if not np.isnan(cov_err) else np.nan,
        'Pointing_Game_Acc': round(float(pt_hits / pt_tot), 5) if pt_tot > 0 else np.nan,
        'Soft_Mask_Dice': round(float(sdice_sum / sdice_cnt), 5) if sdice_cnt > 0 else np.nan,
    }
    summary_rows = [macro15, macro14, weighted15, micro_row]
    return per_class_rows, overall, summary_rows


def _save_evaluation_plots(allTargets, allPreds, optimal_thresholds, class_names, per_class_rows, mean_auroc, save_dir, model_size, split_title):
    import numpy as np
    from sklearn.metrics import roc_curve, precision_recall_curve, f1_score, confusion_matrix
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns

    aurocs = [r['AUROC'] for r in per_class_rows]
    pr_aucs = [r['PR_AUC'] for r in per_class_rows]
    allBinary_fixed = (allPreds >= 0.5).astype(int)
    allBinary_optimal = (allPreds >= optimal_thresholds[None, :]).astype(int)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(class_names, [0.0 if np.isnan(v) else v for v in aurocs], color='steelblue', edgecolor='white', linewidth=0.5)
    ax.axhline(y=mean_auroc, color='tomato', linestyle='--', linewidth=1.5, label=f'Mean AUROC = {mean_auroc:.4f}')
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('AUROC')
    ax.set_title(f'Per-class AUROC — {split_title} ({model_size.upper()})')
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=35, ha='right', fontsize=9)
    ax.legend(); ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    auroc_path = os.path.join(save_dir, 'test_auroc.png')
    plt.savefig(auroc_path, dpi=150, bbox_inches='tight')
    plt.close()

    cm = confusion_matrix(allTargets.flatten(), allBinary_fixed.flatten())
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap='Blues')
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(['Pred 0', 'Pred 1'])
    ax.set_yticklabels(['True 0', 'True 1'])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=12,
                    color='white' if cm[i, j] > cm.max() / 2 else 'black')
    ax.set_title(f'Confusion Matrix ({split_title})')
    plt.tight_layout()
    cm_path = os.path.join(save_dir, 'test_confusion_matrix.png')
    plt.savefig(cm_path, dpi=150, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(10, 8))
    for i, name in enumerate(class_names):
        try:
            fpr, tpr, _ = roc_curve(allTargets[:, i], allPreds[:, i])
            plt.plot(fpr, tpr, lw=1.5, label=f'{name} (AUC = {aurocs[i]:.3f})')
        except Exception:
            pass
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
    plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curves — {split_title} ({model_size.upper()})')
    plt.legend(loc="lower right", fontsize=8, ncol=2)
    roc_path = os.path.join(save_dir, 'test_roc_curves.png')
    plt.savefig(roc_path, dpi=150, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(10, 8))
    for i, name in enumerate(class_names):
        try:
            precision, recall, _ = precision_recall_curve(allTargets[:, i], allPreds[:, i])
            plt.plot(recall, precision, lw=1.5, label=f'{name} (PR-AUC = {pr_aucs[i]:.3f})')
        except Exception:
            pass
    plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
    plt.xlabel('Recall'); plt.ylabel('Precision')
    plt.title(f'PR Curves — {split_title} ({model_size.upper()})')
    plt.legend(loc="upper right", fontsize=8, ncol=2)
    pr_path = os.path.join(save_dir, 'test_pr_curves.png')
    plt.savefig(pr_path, dpi=150, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(10, 5))
    preds_flat = allPreds.flatten()
    targets_flat = allTargets.flatten()
    if (targets_flat == 0).any():
        plt.hist(preds_flat[targets_flat == 0], bins=50, alpha=0.5, color='blue', label='Negative (GT=0)', density=True)
    if (targets_flat == 1).any():
        plt.hist(preds_flat[targets_flat == 1], bins=50, alpha=0.5, color='red', label='Positive (GT=1)', density=True)
    plt.xlabel('Predicted Probability'); plt.ylabel('Density')
    plt.title(f'Probability Distribution ({split_title})')
    plt.legend(loc='upper center')
    prob_path = os.path.join(save_dir, 'test_prob_distribution.png')
    plt.savefig(prob_path, dpi=150, bbox_inches='tight')
    plt.close()

    num_classes = len(class_names)
    rows = int(np.ceil(num_classes / 5))
    cols = min(num_classes, 5)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = axes.flatten()
    for i, name in enumerate(class_names):
        cm_i = confusion_matrix(allTargets[:, i], allBinary_optimal[:, i], labels=[0, 1])
        sns.heatmap(cm_i, annot=True, fmt='d', cmap='Blues', ax=axes[i], cbar=False)
        axes[i].set_title(name, fontsize=10)
        axes[i].set_xticks([]); axes[i].set_yticks([])
    for j in range(num_classes, len(axes)):
        axes[j].axis('off')
    plt.tight_layout()
    per_class_cm_path = os.path.join(save_dir, 'test_per_class_cm.png')
    plt.savefig(per_class_cm_path, dpi=150, bbox_inches='tight')
    plt.close()

    thresholds_test = np.linspace(0.01, 0.99, 50)
    f1_scores_mean = []
    for th in thresholds_test:
        binary_preds = (allPreds >= th).astype(int)
        f1_mean_th = np.nanmean([f1_score(allTargets[:, c], binary_preds[:, c], zero_division=0) for c in range(num_classes)])
        f1_scores_mean.append(f1_mean_th)
    plt.figure(figsize=(8, 5))
    plt.plot(thresholds_test, f1_scores_mean, color='purple', lw=2)
    best_th_idx = int(np.argmax(f1_scores_mean))
    plt.axvline(thresholds_test[best_th_idx], color='red', linestyle='--', label=f'Best Thresh = {thresholds_test[best_th_idx]:.2f}')
    plt.xlabel('Threshold'); plt.ylabel('Macro-Average F1-Score')
    plt.title(f'Macro-Average F1 vs Decision Threshold ({split_title})')
    plt.legend(); plt.grid(True, alpha=0.3)
    f1_th_path = os.path.join(save_dir, 'test_threshold_f1.png')
    plt.savefig(f1_th_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Biểu đồ đánh giá đã lưu tại: {save_dir}/ (AUROC, CM, ROC, PR, ProbDist, PerClassCM, ThrF1)")


def _evaluate_and_export_split(
    allTargets,
    allPreds,
    allSources,
    optimal_thresholds,
    class_names,
    save_dir: str,
    model_size: str,
    img_size: int,
    tta_views: int,
    split_title: str,
    pt_hits: int = 0,
    pt_tot: int = 0,
    sdice_sum: float = 0.0,
    sdice_cnt: int = 0,
    n_bootstraps_class: int = 500,
    save_plots: bool = True,
):
    """Đánh giá đầy đủ, in báo cáo chi tiết và xuất CSV/NPY/PNG cho 1 tập test."""
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score, average_precision_score, classification_report

    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, f'preds_{model_size}.npy'), allPreds)
    np.save(os.path.join(save_dir, 'targets_test.npy'), allTargets)
    np.save(os.path.join(save_dir, 'optimal_thresholds.npy'), optimal_thresholds)

    per_class_rows, overall, summary_rows = compute_extended_split_metrics(
        allTargets, allPreds, optimal_thresholds, class_names,
        pt_hits=pt_hits, pt_tot=pt_tot, sdice_sum=sdice_sum, sdice_cnt=sdice_cnt,
        n_bootstraps=n_bootstraps_class,
    )

    print("\n" + "=" * 112)
    print(f"📊 KẾT QUẢ KIỂM THỬ CHI TIẾT: {split_title} ({model_size.upper()}, {img_size}px, {tta_views}-View TTA, N={len(allTargets):,})")
    print("=" * 112)
    print(f"  {'Bệnh':<19} {'AUROC':>7} {'95% CI':>15} {'PR-AUC':>7} {'Thr*':>6} {'Sens':>6} {'Spec':>6} {'PPV':>6} {'NPV':>6} {'F1*':>6} {'MCC':>6} {'Sp@S90':>7} {'Brier':>6} {'ECE':>6} {'Pos':>6}")
    print("  " + "-" * 110)
    for r in per_class_rows:
        ci_str = f"[{r['AUROC_CI95_Low']:.3f},{r['AUROC_CI95_High']:.3f}]" if not np.isnan(r['AUROC_CI95_Low']) else "   [nan, nan]  "
        sp90 = f"{r['Spec_at_Sens90']:>7.4f}" if not np.isnan(r['Spec_at_Sens90']) else f"{'nan':>7}"
        auc_s = f"{r['AUROC']:>7.4f}" if not np.isnan(r['AUROC']) else f"{'nan':>7}"
        pr_s = f"{r['PR_AUC']:>7.4f}" if not np.isnan(r['PR_AUC']) else f"{'nan':>7}"
        print(
            f"  {r['Disease']:<19} {auc_s} {ci_str:>15} {pr_s} {r['Val_Thr']:>6.3f} "
            f"{r['Sens_at_ValThr']:>6.3f} {r['Spec_at_ValThr']:>6.3f} {r['PPV_at_ValThr']:>6.3f} {r['NPV_at_ValThr']:>6.3f} "
            f"{r['F1_at_ValThr']:>6.3f} {r['MCC_at_ValThr']:>6.3f} {sp90} {r['Brier_Score']:>6.4f} {r['ECE_10bin']:>6.4f} {r['Support_Pos']:>6}"
        )
    print("  " + "-" * 110)
    for sr in summary_rows:
        auc_s = f"{sr['AUROC']:>7.4f}" if not np.isnan(sr['AUROC']) else f"{'nan':>7}"
        pr_s = f"{sr['PR_AUC']:>7.4f}" if not np.isnan(sr['PR_AUC']) else f"{'nan':>7}"
        sp90 = f"{sr['Spec_at_Sens90']:>7.4f}" if not np.isnan(sr['Spec_at_Sens90']) else f"{'nan':>7}"
        print(
            f"  {sr['Disease']:<19} {auc_s} {'-':>15} {pr_s} {'-':>6} "
            f"{sr['Sens_at_ValThr']:>6.3f} {sr['Spec_at_ValThr']:>6.3f} {sr['PPV_at_ValThr']:>6.3f} {sr['NPV_at_ValThr']:>6.3f} "
            f"{sr['F1_at_ValThr']:>6.3f} {sr['MCC_at_ValThr']:>6.3f} {sp90} {sr['Brier_Score']:>6.4f} {sr['ECE_10bin']:>6.4f} {sr['Support_Pos']:>6}"
        )

    print(
        f"\n🌐 Chỉ số tổng hợp ({split_title}): "
        f"MacroAUROC15={overall['Macro_AUROC_15']:.4f} | MacroAUROC14={overall['Macro_AUROC_14']:.4f} | "
        f"WeightedAUROC={overall['Weighted_AUROC_15']:.4f} | MicroAUROC={overall['Micro_AUROC_15']:.4f}\n"
        f"   MacroPRAUC15={overall['Macro_PRAUC_15']:.4f} | MacroPRAUC14={overall['Macro_PRAUC_14']:.4f} | "
        f"MicroPRAUC={overall['Micro_PRAUC_15']:.4f} | LRAP={overall['LRAP']:.4f} | "
        f"RankLoss={overall['Label_Ranking_Loss']:.4f} | CovErr={overall['Coverage_Error']:.4f}\n"
        f"   F1@0.5={overall['Macro_F1_at_0.5']:.4f} | F1@ValThr={overall['Macro_F1_at_ValThr']:.4f} | "
        f"MicroF1*={overall['Micro_F1_at_ValThr']:.4f} | SamplesF1*={overall['Samples_F1_at_ValThr']:.4f} | "
        f"BalAcc*={overall['Macro_Balanced_Acc']:.4f} | YoudenJ*={overall['Macro_Youden_J']:.4f} | MCC*={overall['Macro_MCC']:.4f}\n"
        f"   HammingLoss={overall['Hamming_Loss']:.4f} | ExactMatch={overall['Exact_Match_Acc']:.4f} | "
        f"MeanBrier={overall['Mean_Brier_Score']:.4f} | MeanECE={overall['Mean_ECE_10bin']:.4f} | "
        f"Spec@Sens90={overall['Macro_Spec_at_Sens90']:.4f} | Sens@Spec90={overall['Macro_Sens_at_Spec90']:.4f}"
    )

    per_class_csv = os.path.join(save_dir, f'test_per_class_metrics_{model_size}.csv')
    pd.DataFrame(per_class_rows + summary_rows).to_csv(per_class_csv, index=False)
    overall_csv = os.path.join(save_dir, f'test_overall_summary_{model_size}.csv')
    pd.DataFrame([{'Cohort': split_title, **overall}]).to_csv(overall_csv, index=False)
    print(f"💾 Per-class CSV: {per_class_csv}\n💾 Overall summary CSV: {overall_csv}")

    # Source breakdown + bootstrap
    def _compute_split_metrics(sub_y, sub_p, split_name):
        if len(sub_y) == 0:
            return None
        s_aucs = [roc_auc_score(sub_y[:, c], sub_p[:, c]) if len(np.unique(sub_y[:, c])) > 1 else np.nan for c in range(sub_y.shape[1])]
        s_prs = [average_precision_score(sub_y[:, c], sub_p[:, c]) if sub_y[:, c].sum() > 0 else np.nan for c in range(sub_y.shape[1])]
        rng_s = np.random.RandomState(42)
        b_aucs, b_prs = [], []
        n_s = len(sub_y)
        for _ in range(1000):
            idx_s = rng_s.randint(0, n_s, size=n_s)
            gy, gp = sub_y[idx_s], sub_p[idx_s]
            b_aucs.append(float(np.nanmean(fast_auroc_matrix(gy, gp))))
            b_prs.append(float(np.nanmean(fast_prauc_matrix(gy, gp))))
        ci_auc = np.percentile(b_aucs, [2.5, 97.5]) if b_aucs else [float('nan'), float('nan')]
        ci_pr = np.percentile(b_prs, [2.5, 97.5]) if b_prs else [float('nan'), float('nan')]
        return {
            'Split': split_name,
            'Num_Images': int(n_s),
            'Mean_AUROC_15': round(float(np.nanmean(s_aucs)), 5),
            'Mean_AUROC_14': round(float(np.nanmean(s_aucs[1:])), 5),
            'Mean_PRAUC_15': round(float(np.nanmean(s_prs)), 5),
            'Mean_PRAUC_14': round(float(np.nanmean(s_prs[1:])), 5),
            'Bootstrap_AUROC_CI_Low': round(float(ci_auc[0]), 5),
            'Bootstrap_AUROC_CI_High': round(float(ci_auc[1]), 5),
            'Bootstrap_PRAUC_CI_Low': round(float(ci_pr[0]), 5),
            'Bootstrap_PRAUC_CI_High': round(float(ci_pr[1]), 5),
            'Pointing_Game_Acc': round(float(pt_hits / pt_tot), 5) if (pt_tot > 0 and split_name in ('Full_Hybrid', 'VinDr_CXR')) else None,
            'Soft_Mask_Dice': round(float(sdice_sum / sdice_cnt), 5) if (sdice_cnt > 0 and split_name in ('Full_Hybrid', 'VinDr_CXR')) else None,
        }

    breakdown_rows = []
    full_m = _compute_split_metrics(allTargets, allPreds, 'Full_Hybrid' if allSources is not None and (allSources == 1).any() else split_title)
    if full_m:
        breakdown_rows.append(full_m)
    if allSources is not None and (allSources == 0).any() and (allSources == 1).any():
        nih_m = _compute_split_metrics(allTargets[allSources == 0], allPreds[allSources == 0], 'NIH')
        if nih_m:
            breakdown_rows.append(nih_m)
        vin_m = _compute_split_metrics(allTargets[allSources == 1], allPreds[allSources == 1], 'VinDr_CXR')
        if vin_m:
            breakdown_rows.append(vin_m)

    print(f"\n📈 Phân tách nguồn dữ liệu ({split_title}, Bootstrap 95% CI, N=1000):")
    for bm in breakdown_rows:
        loc_info = (
            f" | Pointing={bm['Pointing_Game_Acc']:.4f} ({pt_hits}/{pt_tot}) | SoftDice={bm['Soft_Mask_Dice']:.4f}"
            if bm['Pointing_Game_Acc'] is not None else ""
        )
        print(
            f"  • {bm['Split']:<20} (N={bm['Num_Images']:,}): "
            f"AUROC15={bm['Mean_AUROC_15']:.4f} [{bm['Bootstrap_AUROC_CI_Low']:.4f},{bm['Bootstrap_AUROC_CI_High']:.4f}] | "
            f"AUROC14={bm['Mean_AUROC_14']:.4f} | PR-AUC15={bm['Mean_PRAUC_15']:.4f}{loc_info}"
        )
    breakdown_csv = os.path.join(save_dir, f'test_source_breakdown_{model_size}.csv')
    pd.DataFrame(breakdown_rows).to_csv(breakdown_csv, index=False)

    allBinary = (allPreds >= 0.5).astype(int)
    print("\n📋 Classification Report (threshold=0.5):")
    print(classification_report(
        allTargets.flatten(), allBinary.flatten(),
        target_names=['Negative', 'Positive'], digits=4, zero_division=0
    ))

    if save_plots:
        _save_evaluation_plots(
            allTargets, allPreds, optimal_thresholds, class_names,
            per_class_rows, float(overall['Macro_AUROC_15']), save_dir, model_size, split_title
        )

    return per_class_rows, overall, breakdown_rows


def _save_cross_dataset_comparison(cohort_results, class_names, save_dir: str, model_size: str):
    """Lưu bảng và biểu đồ so sánh đa tập dữ liệu (Hybrid Test vs NIH Official All vs Unseen)."""
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    overall_rows = []
    pc_records = {'Disease': list(class_names)}
    for cohort_name, pc_rows, overall in cohort_results:
        overall_rows.append({'Cohort': cohort_name, **overall})
        pc_records[f'{cohort_name}_AUROC'] = [r['AUROC'] for r in pc_rows]
        pc_records[f'{cohort_name}_PRAUC'] = [r['PR_AUC'] for r in pc_rows]
        pc_records[f'{cohort_name}_F1_ValThr'] = [r['F1_at_ValThr'] for r in pc_rows]

    comp_csv = os.path.join(save_dir, f'cross_dataset_comparison_{model_size}.csv')
    comp_df = pd.DataFrame(overall_rows)
    comp_df.to_csv(comp_csv, index=False)

    pc_csv = os.path.join(save_dir, f'cross_dataset_per_class_{model_size}.csv')
    pd.DataFrame(pc_records).to_csv(pc_csv, index=False)

    print("\n" + "=" * 112)
    print(f"📊 ĐỐI CHIẾU ĐA TẬP DỮ LIỆU ({model_size.upper()})")
    print("=" * 112)
    cols_show = ['Cohort', 'Num_Images', 'Macro_AUROC_15', 'Macro_AUROC_14', 'Macro_PRAUC_15', 'Macro_F1_at_ValThr', 'Macro_Sens_at_ValThr', 'Macro_Spec_at_ValThr', 'Macro_MCC', 'LRAP', 'Mean_ECE_10bin']
    print(comp_df[[c for c in cols_show if c in comp_df.columns]].to_string(index=False))
    print(f"\n💾 Cross-dataset comparison CSV: {comp_csv}\n💾 Cross-dataset per-class CSV: {pc_csv}")

    # Biểu đồ cột nhóm AUROC từng bệnh giữa các tập chính
    if len(cohort_results) >= 2:
        y_idx = np.arange(len(class_names))
        h = 0.8 / len(cohort_results)
        fig, ax = plt.subplots(figsize=(14, 9))
        for idx, (cname, pc_rows, overall) in enumerate(cohort_results):
            vals = [0.0 if np.isnan(r['AUROC']) else r['AUROC'] for r in pc_rows]
            ax.barh(y_idx + (idx - (len(cohort_results) - 1) / 2.0) * h, vals, height=h,
                    label=f"{cname} (N={overall['Num_Images']:,}, AUC15={overall['Macro_AUROC_15']:.4f})")
        ax.set_yticks(y_idx)
        ax.set_yticklabels(class_names, fontsize=10, fontweight='bold')
        ax.invert_yaxis()
        all_vals = [r['AUROC'] for _, pc_rows, _ in cohort_results for r in pc_rows if not np.isnan(r['AUROC'])]
        xmin = min(0.65, max(0.0, float(np.min(all_vals)) - 0.05)) if all_vals else 0.0
        ax.set_xlim(xmin, 1.02)
        ax.set_xlabel('Test AUROC')
        ax.set_title(f'Cross-Dataset Per-Class AUROC Comparison ({model_size.upper()})')
        ax.legend(loc='lower left', fontsize=8.5)
        ax.grid(axis='x', linestyle='--', alpha=0.4)
        plt.tight_layout()
        png_p = os.path.join(save_dir, 'cross_dataset_auroc_comparison.png')
        plt.savefig(png_p, dpi=180, bbox_inches='tight')
        plt.close()
        print(f"✓ Biểu đồ đối chiếu đa tập: {png_p}")


# ─────────────────────────────────────────────────────────────────────────────
def runTest(args=None):
    print("\n[MODE] Kiểm thử / Đánh giá Mô hình Lai")
    cli_mode = (args is not None and args.mode is not None)

    from read_data import DatasetGenerator, FastDataLoader
    from Model import HybridCNNViTModel
    import numpy as np
    import torch.nn.functional as F
    import torchvision.transforms as transforms
    from sklearn.metrics import roc_curve

    CLASS_NAMES = HybridTrainer.CLASS_NAMES
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if cli_mode:
        pathModel = args.model_path or 'Trainedmodel/hybrid_model.pth'
        pathDirData = args.data_dir
        pathFileTest = args.test_csv
        save_dir = args.save_dir
        tta_views = args.tta_views
    else:
        pathModel   = input("Đường dẫn file model (.pth) [Trainedmodel/hybrid_model.pth]: ").strip() or 'Trainedmodel/hybrid_model.pth'
        pathDirData = input("Thư mục chứa ảnh [Database/]: ").strip() or 'Database'
        pathFileTest = input("File CSV Test [Dataset/test_list.csv]: ").strip() or 'Dataset/test_list.csv'
        save_dir    = input("Thư mục lưu kết quả [Results/]: ").strip() or 'Results'
        tta_views   = 4

    os.makedirs(save_dir, exist_ok=True)
    print(f"\nDevice: {device}")

    ckpt = load_checkpoint_safe(pathModel, device)
    ckpt_model_size = ckpt.get('model_size', 'base')
    ckpt_img_size   = ckpt.get('img_size', 384)
    val_thresholds_ckpt = ckpt.get('optimal_thresholds', None)
    print(f"✅ Checkpoint: epoch={ckpt.get('epoch','?')}, stage={ckpt.get('stage','?')}, "
          f"best_auroc={ckpt.get('best_auroc',0.0):.4f}")
    print(f"   model_size={ckpt_model_size}, img_size={ckpt_img_size}")

    if cli_mode:
        model_size = args.model_size or ckpt_model_size
        img_size = args.img_size or ckpt_img_size
    else:
        print("\n🏗️ Chọn kích thước model:")
        print(f"  1. Base  (mặc định từ checkpoint: {'✓' if ckpt_model_size=='base' else ' '})")
        print(f"  2. Large (mặc định từ checkpoint: {'✓' if ckpt_model_size=='large' else ' '})")
        default_bb = '2' if ckpt_model_size == 'large' else '1'
        bb_in = input(f"Lựa chọn [1/2] (Enter = {default_bb}): ").strip() or default_bb
        model_size = 'large' if bb_in == '2' else 'base'

        print("\n📐 Chọn kích thước ảnh:")
        print(f"  1. 256×256   (mặc định từ checkpoint: {'✓' if ckpt_img_size==256 else ' '})")
        print(f"  2. 384×384   (mặc định từ checkpoint: {'✓' if ckpt_img_size==384 else ' '})")
        default_sz = '2' if ckpt_img_size == 384 else '1'
        sz_in = input(f"Lựa chọn [1/2] (Enter = {default_sz}): ").strip() or default_sz
        img_size = 384 if sz_in == '2' else 256

    print(f"\n🏗️ Đang load model ({model_size.upper()}, {img_size}px)...")
    model = HybridCNNViTModel(num_classes=15, model_size=model_size, img_size=img_size, pretrained=False).to(device)
    state_dict = extract_state_dict(ckpt)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    use_amp = device.type == 'cuda'
    if use_amp:
        compute_cap = torch.cuda.get_device_capability(0)
        if compute_cap >= (8, 0):
            amp_dtype = torch.bfloat16
        elif compute_cap >= (7, 0):
            amp_dtype = torch.float16
        else:
            use_amp = False
            amp_dtype = torch.float32
    else:
        amp_dtype = torch.float32

    outer_size = int(img_size * 1.14)
    transformTest = transforms.Compose([
        transforms.Resize((outer_size, outer_size), antialias=True),
    ])
    test_bs = args.batch_size if (cli_mode and args.batch_size > 0) else 8
    test_nw = args.num_workers if cli_mode else 4
    margin = (outer_size - img_size) // 2

    def _run_tta_pass(loader, label_desc, collect_localization=False):
        preds_list, targets_list, src_list = [], [], []
        pt_hits, pt_tot = 0, 0
        sdice_sum, sdice_cnt = 0.0, 0
        no_finding_idx = CLASS_NAMES.index('No Finding')
        with torch.no_grad():
            from tqdm import tqdm
            for inputs_outer, targets, masks_outer, source_flags in tqdm(loader, desc=label_desc, ncols=100):
                inputs_outer = inputs_outer.to(device, non_blocking=True)
                inputs_crop = inputs_outer[:, :, margin:margin + img_size, margin:margin + img_size]
                with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):
                    logits_c1, attn_c1 = model(inputs_crop)
                    probs = torch.sigmoid(logits_c1.float())
                    if tta_views >= 2:
                        logits_c2, _ = model(torch.flip(inputs_crop, dims=[3]))
                        probs = probs + torch.sigmoid(logits_c2.float())
                    if tta_views >= 4:
                        inputs_full = F.interpolate(inputs_outer, size=(img_size, img_size), mode='bilinear', align_corners=False)
                        logits_f1, _ = model(inputs_full)
                        logits_f2, _ = model(torch.flip(inputs_full, dims=[3]))
                        probs = probs + torch.sigmoid(logits_f1.float()) + torch.sigmoid(logits_f2.float())
                preds_list.append((probs / float(tta_views)).cpu())
                targets_list.append(targets.cpu())
                src_list.append(source_flags.cpu())

                if collect_localization and (source_flags == 1).any():
                    vin_idx = (source_flags == 1).nonzero(as_tuple=True)[0]
                    masks_crop = masks_outer[vin_idx, :, margin:margin + img_size, margin:margin + img_size].to(device)
                    attn_vin = attn_c1[vin_idx].float()
                    attn_up = F.interpolate(attn_vin, size=(img_size, img_size), mode='bilinear', align_corners=False)
                    for b_i in range(masks_crop.shape[0]):
                        for c_i in range(masks_crop.shape[1]):
                            if c_i == no_finding_idx:
                                continue
                            gt_m = masks_crop[b_i, c_i]
                            if gt_m.sum() <= 0:
                                continue
                            pr_a = attn_up[b_i, c_i]
                            flat_idx = int(torch.argmax(pr_a).item())
                            y_pk, x_pk = divmod(flat_idx, img_size)
                            if gt_m[y_pk, x_pk] > 0.5:
                                pt_hits += 1
                            pt_tot += 1
                            inter = (pr_a * gt_m).sum().item()
                            denom = pr_a.sum().item() + gt_m.sum().item() + 1e-4
                            sdice_sum += (2.0 * inter + 1e-4) / denom
                            sdice_cnt += 1

        return (
            torch.cat(preds_list, dim=0).numpy(),
            torch.cat(targets_list, dim=0).numpy(),
            torch.cat(src_list, dim=0).numpy(),
            pt_hits,
            pt_tot,
            sdice_sum,
            sdice_cnt,
        )

    optimal_thresholds = None
    if val_thresholds_ckpt is not None and len(val_thresholds_ckpt) == len(CLASS_NAMES):
        optimal_thresholds = np.array(val_thresholds_ckpt, dtype=np.float32)
        print(f"\n📌 Dùng Optimal Thresholds đã hiệu chỉnh trên Val (từ checkpoint): {[round(float(x), 3) for x in optimal_thresholds]}")
    elif cli_mode and getattr(args, 'val_csv', None) and os.path.isfile(args.val_csv):
        print(f"\n📌 Checkpoint thiếu optimal_thresholds — đang tính Youden Thr* trên Val CSV ({args.val_csv})...")
        datasetValCal = DatasetGenerator(pathDirData, args.val_csv, transformTest)
        loaderValCal = FastDataLoader.create_dataloader(datasetValCal, batch_size=test_bs, shuffle=False, num_workers=test_nw)
        valPredsCal, valTargetsCal, _, _, _, _, _ = _run_tta_pass(loaderValCal, "Calibrating Val Thresholds", collect_localization=False)
        cal_thrs = []
        for i in range(valPredsCal.shape[1]):
            try:
                fpr_v, tpr_v, thr_v = roc_curve(valTargetsCal[:, i], valPredsCal[:, i])
                cal_thrs.append(float(np.clip(thr_v[int(np.argmax(tpr_v - fpr_v))], 0.01, 0.99)))
            except Exception:
                cal_thrs.append(0.5)
        optimal_thresholds = np.array(cal_thrs, dtype=np.float32)
    else:
        print("\n⚠️  Không có Val optimal_thresholds — dùng ngưỡng mặc định 0.50 (không tính trên Test để tránh rò rỉ).")
        optimal_thresholds = np.full(len(CLASS_NAMES), 0.5, dtype=np.float32)

    # ── 1. Đánh giá tập Test chính (Hybrid CSV)
    datasetTest = DatasetGenerator(pathDirData, pathFileTest, transformTest)
    dataLoaderTest = FastDataLoader.create_dataloader(
        datasetTest, batch_size=test_bs, shuffle=False, num_workers=test_nw
    )
    print(f"\n🔍 Đang chạy Hybrid Test inference với {tta_views}-View Multi-Resolution TTA...")
    allPreds, allTargets, allSources, pt_hits, pt_tot, sdice_sum, sdice_cnt = _run_tta_pass(
        dataLoaderTest, f"HybridTest+{tta_views}TTA", collect_localization=True
    )

    pc_hyb, ov_hyb, _ = _evaluate_and_export_split(
        allTargets, allPreds, allSources, optimal_thresholds, CLASS_NAMES,
        save_dir=save_dir, model_size=model_size, img_size=img_size, tta_views=tta_views,
        split_title='Hybrid_Test_Full', pt_hits=pt_hits, pt_tot=pt_tot,
        sdice_sum=sdice_sum, sdice_cnt=sdice_cnt, save_plots=True,
    )

    # ── 2. Đánh giá tập NIH Official Test List (.txt) nếu có --nih-test-txt
    nih_txt_path = getattr(args, 'nih_test_txt', None) if cli_mode else None
    if nih_txt_path and os.path.isfile(nih_txt_path):
        print(f"\n📂 Đang chạy kiểm thử trên NIH Official Test List: {nih_txt_path}")
        datasetNih = DatasetGenerator(pathDirData, nih_txt_path, transformTest)
        loaderNih = FastDataLoader.create_dataloader(
            datasetNih, batch_size=test_bs, shuffle=False, num_workers=test_nw
        )
        nihPreds, nihTargets, nihSources, _, _, _, _ = _run_tta_pass(
            loaderNih, f"NIHOfficial+{tta_views}TTA", collect_localization=False
        )
        nih_save_dir = os.path.join(save_dir, 'NIH_Official_Test')
        pc_nih_all, ov_nih_all, _ = _evaluate_and_export_split(
            nihTargets, nihPreds, nihSources, optimal_thresholds, CLASS_NAMES,
            save_dir=nih_save_dir, model_size=model_size, img_size=img_size, tta_views=tta_views,
            split_title='NIH_Official_Txt_All', save_plots=True,
        )

        # Kiểm tra overlap với train/val CSV để tách đúng phần Strictly Unseen
        seen_imgs = load_seen_image_names([getattr(args, 'train_csv', None), getattr(args, 'val_csv', None)])
        unseen_mask = np.array([os.path.basename(p) not in seen_imgs for p in datasetNih.listImagePaths], dtype=bool)
        overlap_cnt = int((~unseen_mask).sum())
        print(f"\n🔎 Kiểm tra độ chồng lấn giữa {os.path.basename(nih_txt_path)} và Train/Val: "
              f"Tổng={len(unseen_mask):,} | Trùng Train/Val={overlap_cnt:,} | Strictly Unseen={int(unseen_mask.sum()):,}")

        cohort_results = [('Hybrid_Test_Full', pc_hyb, ov_hyb)]
        if (allSources == 0).any():
            pc_hyb_nih, ov_hyb_nih, _ = compute_extended_split_metrics(
                allTargets[allSources == 0], allPreds[allSources == 0], optimal_thresholds, CLASS_NAMES, n_bootstraps=300
            )
            cohort_results.append(('Hybrid_Test_NIH_Unseen', pc_hyb_nih, ov_hyb_nih))
        if (allSources == 1).any():
            pc_hyb_vin, ov_hyb_vin, _ = compute_extended_split_metrics(
                allTargets[allSources == 1], allPreds[allSources == 1], optimal_thresholds, CLASS_NAMES,
                pt_hits=pt_hits, pt_tot=pt_tot, sdice_sum=sdice_sum, sdice_cnt=sdice_cnt, n_bootstraps=300
            )
            cohort_results.append(('Hybrid_Test_VinDr_Unseen', pc_hyb_vin, ov_hyb_vin))

        cohort_results.append(('NIH_Official_Txt_All', pc_nih_all, ov_nih_all))
        if unseen_mask.any():
            pc_nih_unseen, ov_nih_unseen, _ = _evaluate_and_export_split(
                nihTargets[unseen_mask], nihPreds[unseen_mask], nihSources[unseen_mask],
                optimal_thresholds, CLASS_NAMES,
                save_dir=os.path.join(nih_save_dir, 'Strictly_Unseen'),
                model_size=model_size, img_size=img_size, tta_views=tta_views,
                split_title='NIH_Official_Txt_Strictly_Unseen', save_plots=True,
            )
            cohort_results.append(('NIH_Official_Txt_Strictly_Unseen', pc_nih_unseen, ov_nih_unseen))

        _save_cross_dataset_comparison(cohort_results, CLASS_NAMES, save_dir, model_size)

    print(f"\n✅ Hoàn tất toàn bộ kiểm thử. Kết quả lưu tại: {save_dir}/")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠  Interrupted by user")
    except Exception as e:
        import traceback
        print(f"\n\n❌ Error: {e}")
        traceback.print_exc()
