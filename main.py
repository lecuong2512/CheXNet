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
def runTest(args=None):
    print("\n[MODE] Kiểm thử / Đánh giá Mô hình Lai")
    cli_mode = (args is not None and args.mode is not None)

    from read_data import DatasetGenerator, FastDataLoader
    from Model import HybridCNNViTModel
    import numpy as np
    import torch.nn.functional as F
    import torchvision.transforms as transforms
    from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    CLASS_NAMES = HybridTrainer.CLASS_NAMES
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if cli_mode:
        pathModel = args.model_path or 'Trainedmodel/hybrid_model.pth'
        pathDirData = args.data_dir
        pathFileTest = args.test_csv
        save_dir = args.save_dir
        tta_views = args.tta_views
    else:
        # ── Đường dẫn
        pathModel   = input("Đường dẫn file model (.pth) [Trainedmodel/hybrid_model.pth]: ").strip() or 'Trainedmodel/hybrid_model.pth'
        pathDirData = input("Thư mục chứa ảnh [Database/]: ").strip() or 'Database'
        pathFileTest = input("File CSV Test [Dataset/test_list.csv]: ").strip() or 'Dataset/test_list.csv'
        save_dir    = input("Thư mục lưu kết quả [Results/]: ").strip() or 'Results'
        tta_views   = 4

    os.makedirs(save_dir, exist_ok=True)
    print(f"\nDevice: {device}")

    # ── Load checkpoint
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
        # ── Xác nhận hoặc ghi đè model_size / img_size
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

    # ── Build & load model
    print(f"\n🏗️ Đang load model ({model_size.upper()}, {img_size}px)...")
    model = HybridCNNViTModel(num_classes=15, model_size=model_size, img_size=img_size, pretrained=False).to(device)
    state_dict = extract_state_dict(ckpt)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    # ── AMP setup cho Test & Val calibration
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

    from sklearn.metrics import f1_score, precision_recall_curve, average_precision_score, roc_curve
    import pandas as pd

    # ── Ngưỡng quyết định lấy từ Validation (KHÔNG rò rỉ dữ liệu Test)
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

    datasetTest = DatasetGenerator(pathDirData, pathFileTest, transformTest)
    dataLoaderTest = FastDataLoader.create_dataloader(
        datasetTest, batch_size=test_bs, shuffle=False, num_workers=test_nw
    )

    print(f"\n🔍 Đang chạy Test inference với {tta_views}-View Multi-Resolution TTA...")
    allPreds, allTargets, allSources, pt_hits, pt_tot, sdice_sum, sdice_cnt = _run_tta_pass(
        dataLoaderTest, f"Testing+{tta_views}ViewTTA", collect_localization=True
    )

    np.save(os.path.join(save_dir, f'preds_{model_size}.npy'), allPreds)
    np.save(os.path.join(save_dir, 'targets_test.npy'), allTargets)

    allBinary_fixed = (allPreds >= 0.5).astype(int)
    allBinary_optimal = (allPreds >= optimal_thresholds[None, :]).astype(int)

    # ── Per-class AUROC + PR-AUC + F1
    print("\n" + "=" * 80)
    print(f"📊 KẾT QUẢ KIỂM THỬ ({model_size.upper()}, {img_size}px, {tta_views}-View TTA)")
    print("=" * 80)
    print(f"  {'Bệnh':<22} {'AUROC':>8} {'PR-AUC':>8} {'ValThr*':>8} {'F1@0.5':>8} {'F1@Thr*':>8} {'Pos':>6}")
    print("  " + "-" * 74)
    aurocs, pr_aucs, f1_fixed_list, f1_opt_list, pos_counts = [], [], [], [], []
    per_class_rows = []
    for i, name in enumerate(CLASS_NAMES):
        try:
            auc = roc_auc_score(allTargets[:, i], allPreds[:, i])
        except Exception:
            auc = float('nan')
        try:
            pr_auc = average_precision_score(allTargets[:, i], allPreds[:, i]) if allTargets[:, i].sum() > 0 else float('nan')
        except Exception:
            pr_auc = float('nan')
        pos_cnt = int(allTargets[:, i].sum())
        f1_fixed = f1_score(allTargets[:, i], allBinary_fixed[:, i], zero_division=0)
        f1_opt = f1_score(allTargets[:, i], allBinary_optimal[:, i], zero_division=0)
        aurocs.append(auc)
        pr_aucs.append(pr_auc)
        f1_fixed_list.append(f1_fixed)
        f1_opt_list.append(f1_opt)
        pos_counts.append(pos_cnt)
        print(f"  {name:<22} {auc:>8.4f} {pr_auc:>8.4f} {optimal_thresholds[i]:>8.3f} {f1_fixed:>8.4f} {f1_opt:>8.4f} {pos_cnt:>6}")
        per_class_rows.append({
            'Disease': name,
            'AUROC': round(float(auc), 5),
            'PR_AUC': round(float(pr_auc), 5),
            'Val_Thr': round(float(optimal_thresholds[i]), 5),
            'F1_at_0.5': round(float(f1_fixed), 5),
            'F1_at_ValThr': round(float(f1_opt), 5),
            'Support_Pos': pos_cnt,
        })

    mean_auroc = float(np.nanmean(aurocs))
    mean_auroc_14 = float(np.nanmean(aurocs[1:]))
    mean_pr_auc = float(np.nanmean(pr_aucs))
    mean_pr_auc_14 = float(np.nanmean(pr_aucs[1:]))
    print("  " + "-" * 74)
    print(f"  {'Mean (15 classes)':<22} {mean_auroc:>8.4f} {mean_pr_auc:>8.4f} {'-':>8} {float(np.mean(f1_fixed_list)):>8.4f} {float(np.mean(f1_opt_list)):>8.4f}")
    print(f"  {'Mean (14 diseases)':<22} {mean_auroc_14:>8.4f} {mean_pr_auc_14:>8.4f}")

    per_class_csv = os.path.join(save_dir, f'test_per_class_metrics_{model_size}.csv')
    pd.DataFrame(per_class_rows).to_csv(per_class_csv, index=False)
    print(f"\n💾 Per-class metrics CSV: {per_class_csv}")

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
            try:
                b_aucs.append(np.nanmean([roc_auc_score(gy[:, c], gp[:, c]) for c in range(gy.shape[1]) if len(np.unique(gy[:, c])) > 1]))
            except Exception:
                pass
            try:
                b_prs.append(np.nanmean([average_precision_score(gy[:, c], gp[:, c]) for c in range(gy.shape[1]) if gy[:, c].sum() > 0]))
            except Exception:
                pass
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
    full_m = _compute_split_metrics(allTargets, allPreds, 'Full_Hybrid')
    if full_m:
        breakdown_rows.append(full_m)
    nih_mask = (allSources == 0)
    if nih_mask.any():
        nih_m = _compute_split_metrics(allTargets[nih_mask], allPreds[nih_mask], 'NIH')
        if nih_m:
            breakdown_rows.append(nih_m)
    vin_mask = (allSources == 1)
    if vin_mask.any():
        vin_m = _compute_split_metrics(allTargets[vin_mask], allPreds[vin_mask], 'VinDr_CXR')
        if vin_m:
            breakdown_rows.append(vin_m)

    print("\n📈 Phân tách theo nguồn dữ liệu (Bootstrap 95% CI, N=1000) & Localization Audit:")
    for bm in breakdown_rows:
        loc_info = (
            f" | Pointing={bm['Pointing_Game_Acc']:.4f} ({pt_hits}/{pt_tot}) | SoftDice={bm['Soft_Mask_Dice']:.4f}"
            if bm['Pointing_Game_Acc'] is not None else ""
        )
        print(
            f"  • {bm['Split']:<12} (N={bm['Num_Images']:,}): "
            f"AUROC15={bm['Mean_AUROC_15']:.4f} [{bm['Bootstrap_AUROC_CI_Low']:.4f},{bm['Bootstrap_AUROC_CI_High']:.4f}] | "
            f"AUROC14={bm['Mean_AUROC_14']:.4f} | PR-AUC15={bm['Mean_PRAUC_15']:.4f}{loc_info}"
        )
    breakdown_csv = os.path.join(save_dir, f'test_source_breakdown_{model_size}.csv')
    pd.DataFrame(breakdown_rows).to_csv(breakdown_csv, index=False)
    print(f"💾 Source breakdown CSV: {breakdown_csv}")

    # ── Lưu Val optimal thresholds vào file riêng
    thresholds_path = os.path.join(save_dir, 'optimal_thresholds.npy')
    np.save(thresholds_path, optimal_thresholds)
    print(f"\n💾 Đã lưu Val optimal thresholds tại: {thresholds_path}")

    allBinary = allBinary_fixed

    # Classification report
    print("\n📋 Classification Report (threshold=0.5):")
    print(classification_report(
        allTargets.flatten(), allBinary.flatten(),
        target_names=['Negative', 'Positive'], digits=4
    ))

    # ── Biểu đồ AUROC
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(CLASS_NAMES, aurocs, color='steelblue', edgecolor='white', linewidth=0.5)
    ax.axhline(y=mean_auroc, color='tomato', linestyle='--', linewidth=1.5,
               label=f'Mean AUROC = {mean_auroc:.4f}')
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('AUROC')
    ax.set_title(f'Per-class AUROC trên Test Set ({model_size.upper()})')
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=35, ha='right', fontsize=9)
    ax.legend(); ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    auroc_path = os.path.join(save_dir, 'test_auroc.png')
    plt.savefig(auroc_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n✓ Biểu đồ AUROC: {auroc_path}")

    # ── Confusion matrix (flattened)
    cm = confusion_matrix(allTargets.flatten(), allBinary.flatten())
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap='Blues')
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(['Pred 0', 'Pred 1'])
    ax.set_yticklabels(['True 0', 'True 1'])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=12,
                    color='white' if cm[i, j] > cm.max() / 2 else 'black')
    ax.set_title('Confusion Matrix (tổng hợp)')
    plt.tight_layout()
    cm_path = os.path.join(save_dir, 'test_confusion_matrix.png')
    plt.savefig(cm_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Confusion Matrix: {cm_path}")

    # =========================================================================
    # CÁC BIỂU ĐỒ BỔ SUNG (CHI TIẾT)
    # =========================================================================
    print("\n⏳ Đang vẽ các biểu đồ đánh giá chuyên sâu...")
    import seaborn as sns
    
    # 1. ROC Curves (per class)
    plt.figure(figsize=(10, 8))
    for i, name in enumerate(CLASS_NAMES):
        try:
            fpr, tpr, _ = roc_curve(allTargets[:, i], allPreds[:, i])
            plt.plot(fpr, tpr, lw=1.5, label=f'{name} (AUC = {aurocs[i]:.3f})')
        except Exception:
            pass
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
    plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curves per Class ({model_size.upper()})')
    plt.legend(loc="lower right", fontsize=8, ncol=2)
    roc_path = os.path.join(save_dir, 'test_roc_curves.png')
    plt.savefig(roc_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ ROC Curves: {roc_path}")

    # 2. PR Curves (per class)
    plt.figure(figsize=(10, 8))
    for i, name in enumerate(CLASS_NAMES):
        try:
            precision, recall, _ = precision_recall_curve(allTargets[:, i], allPreds[:, i])
            plt.plot(recall, precision, lw=1.5, label=f'{name} (PR-AUC = {pr_aucs[i]:.3f})')
        except Exception:
            pass
    plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
    plt.xlabel('Recall'); plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curves per Class ({model_size.upper()})')
    plt.legend(loc="upper right", fontsize=8, ncol=2)
    pr_path = os.path.join(save_dir, 'test_pr_curves.png')
    plt.savefig(pr_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ PR Curves: {pr_path}")

    # 3. Phân phối xác suất (Probability Distribution)
    plt.figure(figsize=(10, 5))
    preds_flat = allPreds.flatten()
    targets_flat = allTargets.flatten()
    plt.hist(preds_flat[targets_flat == 0], bins=50, alpha=0.5, color='blue', label='Negative (GT=0)', density=True)
    plt.hist(preds_flat[targets_flat == 1], bins=50, alpha=0.5, color='red', label='Positive (GT=1)', density=True)
    plt.xlabel('Predicted Probability')
    plt.ylabel('Density')
    plt.title('Probability Distribution of Predictions')
    plt.legend(loc='upper center')
    prob_path = os.path.join(save_dir, 'test_prob_distribution.png')
    plt.savefig(prob_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Phân phối xác suất: {prob_path}")

    # 4. Per-class Confusion Matrices (Grid 3x5)
    num_classes = len(CLASS_NAMES)
    rows = int(np.ceil(num_classes / 5))
    cols = min(num_classes, 5)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = axes.flatten()
    for i, name in enumerate(CLASS_NAMES):
        cm_i = confusion_matrix(allTargets[:, i], allBinary_optimal[:, i])
        sns.heatmap(cm_i, annot=True, fmt='d', cmap='Blues', ax=axes[i], cbar=False)
        axes[i].set_title(name, fontsize=10)
        axes[i].set_xticks([]); axes[i].set_yticks([])
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
    plt.tight_layout()
    per_class_cm_path = os.path.join(save_dir, 'test_per_class_cm.png')
    plt.savefig(per_class_cm_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Lưới Per-class Confusion Matrix: {per_class_cm_path}")

    # 5. F1-Score vs Threshold (Macro Average)
    thresholds_test = np.linspace(0.01, 0.99, 50)
    f1_scores_mean = []
    for th in thresholds_test:
        binary_preds = (allPreds >= th).astype(int)
        f1_mean_th = np.nanmean([f1_score(allTargets[:, c], binary_preds[:, c], zero_division=0) for c in range(num_classes)])
        f1_scores_mean.append(f1_mean_th)
    plt.figure(figsize=(8, 5))
    plt.plot(thresholds_test, f1_scores_mean, color='purple', lw=2)
    best_th_idx = np.argmax(f1_scores_mean)
    plt.axvline(thresholds_test[best_th_idx], color='red', linestyle='--', label=f'Best Thresh = {thresholds_test[best_th_idx]:.2f}')
    plt.xlabel('Threshold')
    plt.ylabel('Macro-Average F1-Score')
    plt.title('Macro-Average F1-Score vs Decision Threshold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    f1_th_path = os.path.join(save_dir, 'test_threshold_f1.png')
    plt.savefig(f1_th_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ F1-Score vs Threshold: {f1_th_path}")
    print(f"\n✅ Hoàn tất. Kết quả lưu tại: {save_dir}/")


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
