# checkpoint_utils.py
# Tiện ích load & lưu checkpoint dùng chung, hỗ trợ dual checkpoint (full + deploy).
import math
import os
import torch
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple


DEFAULT_CLASS_NAMES = [
    'No Finding', 'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration',
    'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax',
    'Consolidation', 'Edema', 'Emphysema', 'Fibrosis',
    'Pleural_Thickening', 'Hernia',
]


def resolve_project_roots(project_root: str) -> List[str]:
    """
    Trả về danh sách các thư mục gốc hợp lệ theo thứ tự ưu tiên:
    1. Thư mục hiện tại (worktree hoặc kho chính)
    2. Biến môi trường CHEXNET_WEIGHTS_ROOT (nếu có)
    3. Thư mục kho Git chính đọc qua file `.git` -> `commondir` (khi đang chạy từ git worktree)
    """
    roots: List[str] = []

    def _add(candidate: Optional[str]) -> None:
        if not candidate:
            return
        norm = os.path.abspath(candidate)
        if os.path.isdir(norm) and norm not in roots:
            roots.append(norm)

    _add(project_root)
    env_root = os.environ.get('CHEXNET_WEIGHTS_ROOT', '').strip()
    if env_root:
        _add(env_root)

    # Nếu project_root là git worktree, `.git` là một file chứa `gitdir: .../.git/worktrees/<name>`
    dot_git = os.path.join(os.path.abspath(project_root), '.git')
    if os.path.isfile(dot_git):
        try:
            with open(dot_git, 'r', encoding='utf-8') as f:
                first_line = f.readline().strip()
            if first_line.lower().startswith('gitdir:'):
                gitdir = first_line.split(':', 1)[1].strip()
                if not os.path.isabs(gitdir):
                    gitdir = os.path.abspath(os.path.join(project_root, gitdir))
                commondir_file = os.path.join(gitdir, 'commondir')
                if os.path.isfile(commondir_file):
                    with open(commondir_file, 'r', encoding='utf-8') as cf:
                        commondir = cf.read().strip()
                    common_abs = os.path.abspath(os.path.join(gitdir, commondir))
                    if os.path.basename(common_abs) == '.git':
                        _add(os.path.dirname(common_abs))
        except OSError:
            pass

    return roots


def resolve_weight_path(project_root: str, relative_candidates: Sequence[str]) -> Optional[str]:
    """Tìm đường dẫn file trọng số tồn tại đầu tiên trên danh sách project roots."""
    roots = resolve_project_roots(project_root)
    for rel in relative_candidates:
        if not rel:
            continue
        if os.path.isabs(rel) and os.path.isfile(rel):
            return rel
        for root in roots:
            candidate = os.path.join(root, rel)
            if os.path.isfile(candidate):
                return candidate
    return None


def _to_float_list(values: Any) -> Optional[list]:
    """Convert numpy/tensor/sequence of thresholds into pure Python list[float]."""
    if values is None:
        return None
    if torch.is_tensor(values):
        return [float(x) for x in values.detach().cpu().reshape(-1).tolist()]
    if hasattr(values, 'tolist'):
        values = values.tolist()
    return [float(x) for x in values]


def extract_optimal_thresholds(ckpt: Any, expected_len: int = 15) -> Optional[List[float]]:
    """
    Trích xuất và kiểm tra tính hợp lệ của `optimal_thresholds` nhúng trong checkpoint.
    Chỉ trả về danh sách float khi đủ `expected_len` phần tử hữu hạn trong khoảng (0.0, 1.0).
    """
    if not isinstance(ckpt, dict):
        return None
    raw = ckpt.get('optimal_thresholds')
    vals = _to_float_list(raw)
    if vals is None or len(vals) != int(expected_len):
        return None
    if not all(isinstance(v, float) and math.isfinite(v) and 0.0 < v < 1.0 for v in vals):
        return None
    return vals


def load_checkpoint_safe(path, device=None, return_meta: bool = False):
    """
    Load checkpoint an toàn: thử `weights_only=True` thuần trước, tiếp theo thử đăng ký
    numpy scalar safe globals với `weights_only=True`, và chỉ fallback `weights_only=False`
    khi thực sự cần. Nếu `return_meta=True` trả về `(ckpt, {"weights_only_loaded": bool})`.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt = None
    weights_only_loaded = False
    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
        weights_only_loaded = True
    except Exception:
        try:
            import numpy as _np
            from torch import serialization
            try:
                _scalar_cls = _np._core.multiarray.scalar
            except AttributeError:
                _scalar_cls = _np.core.multiarray.scalar
            serialization.add_safe_globals([_scalar_cls])
            ckpt = torch.load(path, map_location=device, weights_only=True)
            weights_only_loaded = True
        except Exception:
            ckpt = torch.load(path, map_location=device, weights_only=False)
            weights_only_loaded = False

    if return_meta:
        return ckpt, {'weights_only_loaded': weights_only_loaded}
    return ckpt


def extract_state_dict(ckpt, strip_module_prefix=True):
    """
    Trích xuất state_dict từ checkpoint, tự động xử lý:
    - Key 'state_dict' hoặc 'model_state_dict' hoặc trực tiếp là state_dict
    - Tiền tố 'module.' từ DataParallel/DDP
    """
    if 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
    elif 'model_state_dict' in ckpt:
        state_dict = ckpt['model_state_dict']
    else:
        state_dict = ckpt
    
    if strip_module_prefix and any(k.startswith('module.') for k in state_dict.keys()):
        state_dict = OrderedDict(
            (k[7:] if k.startswith('module.') else k, v)
            for k, v in state_dict.items()
        )
    
    return state_dict


def atomic_torch_save(obj: Any, path: str) -> str:
    """Lưu file PyTorch nguyên tử (write temp + flush + fsync + replace) để an toàn trên Drive."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, 'wb') as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
    return path


def derive_deploy_path(full_path: str) -> str:
    """Suy ra đường dẫn bản deploy nhẹ từ đường dẫn bản full."""
    if full_path.endswith('_full.pth'):
        return full_path[:-len('_full.pth')] + '_deploy.pth'
    stem, ext = os.path.splitext(full_path)
    return f"{stem}_deploy{ext or '.pth'}"


def build_deploy_checkpoint(full_ckpt: Dict[str, Any], optimal_thresholds: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """
    Tạo bản checkpoint triển khai gọn nhẹ (~75% nhỏ hơn bản full):
    - Chỉ giữ `state_dict` sạch (FP32 / int64 trên CPU) + metadata tối thiểu bằng kiểu Python thuần.
    - Tương thích hoàn toàn với `torch.load(..., weights_only=True)`.
    - Loại bỏ `training_state_dict`, optimizer/scheduler/scaler/uncertainty state và history.
    """
    raw_sd = extract_state_dict(full_ckpt, strip_module_prefix=True)
    clean_sd = OrderedDict()
    for k, v in raw_sd.items():
        if torch.is_tensor(v):
            t = v.detach().cpu()
            if t.is_floating_point() and t.dtype != torch.float32:
                t = t.float()
            clean_sd[k] = t

    thr = optimal_thresholds if optimal_thresholds is not None else full_ckpt.get('optimal_thresholds')
    f1_thr = full_ckpt.get('f1_optimal_thresholds')
    class_names = full_ckpt.get('class_names') or list(DEFAULT_CLASS_NAMES)
    soup_epochs = full_ckpt.get('model_soup_epochs')

    deploy_ckpt = {
        'state_dict': clean_sd,
        'epoch': int(full_ckpt.get('epoch', 0)),
        'stage': int(full_ckpt.get('stage', 2)),
        'best_auroc': float(full_ckpt.get('best_auroc', 0.0)),
        'best_auroc_14': float(full_ckpt.get('best_auroc_14', 0.0)),
        'best_prauc': float(full_ckpt.get('best_prauc', 0.0)),
        'model_size': str(full_ckpt.get('model_size', 'base')),
        'img_size': int(full_ckpt.get('img_size', 384)),
        'class_names': [str(c) for c in class_names],
        'optimal_thresholds': _to_float_list(thr),
        'f1_optimal_thresholds': _to_float_list(f1_thr),
    }
    if soup_epochs is not None:
        deploy_ckpt['model_soup_epochs'] = [int(e) for e in soup_epochs]
    return deploy_ckpt


def save_full_and_deploy_checkpoints(
    full_ckpt: Dict[str, Any],
    full_path: str,
    deploy_path: Optional[str] = None,
    optimal_thresholds: Optional[Sequence[float]] = None,
) -> Tuple[str, str]:
    """Lưu đồng thời cả 2 bản checkpoint (đầy đủ + tối giản triển khai) một cách nguyên tử."""
    resolved_deploy = deploy_path or derive_deploy_path(full_path)
    atomic_torch_save(full_ckpt, full_path)
    deploy_ckpt = build_deploy_checkpoint(full_ckpt, optimal_thresholds=optimal_thresholds)
    atomic_torch_save(deploy_ckpt, resolved_deploy)
    return full_path, resolved_deploy
