# TrainModel.py
import csv
import json
import os
import random
import sys
import time
try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass
from tqdm import tqdm
from collections import OrderedDict
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import torchvision.transforms as transforms
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
)
from typing import Optional
import copy

from Model import HybridCNNViTModel
from read_data import DatasetGenerator, FastDataLoader, HybridBatchSampler, VINDR_SOURCE_NAME
from checkpoint_utils import (
    load_checkpoint_safe,
    extract_state_dict,
    save_full_and_deploy_checkpoints,
    derive_deploy_path,
)


def _unwrap_model(model):
    """Trích xuất model gốc từ DataParallel/DDP wrapper."""
    if isinstance(model, (nn.DataParallel, DDP)):
        return model.module
    return model


def _is_main_process():
    """True nếu là process chính (rank 0 hoặc không dùng DDP)."""
    if dist.is_initialized():
        return dist.get_rank() == 0
    return True


def build_optimizer_param_groups(model, backbone_lr: float, head_lr: float, weight_decay: float = 0.05):
    """
    Tách tham số thành 4 nhóm chuẩn ConvNeXtV2 / SwinV2:
      0: backbone_decay     (lr=backbone_lr, weight_decay=weight_decay)
      1: backbone_no_decay  (lr=backbone_lr, weight_decay=0.0)
      2: head_decay         (lr=head_lr,     weight_decay=weight_decay)
      3: head_no_decay      (lr=head_lr,     weight_decay=0.0)

    Bao gồm đầy đủ các module của head:
      attention_head, fpn_lateral, fpn_merge, classifier, channel_proj, gate_alpha_raw.
    Không áp weight_decay lên bias, LayerNorm/BatchNorm/GroupNorm (ndim <= 1) và gate_alpha_raw.
    """
    raw_model = _unwrap_model(model)
    head_keywords = (
        'attention_head', 'fpn_lateral', 'fpn_merge',
        'classifier', 'channel_proj', 'gate_alpha_raw', 'raw_alpha'
    )
    no_decay_keywords = ('bias', 'norm', 'bn', 'gn', 'ln', 'gate_alpha_raw', 'raw_alpha', 'relative_position_bias_table')

    backbone_decay, backbone_no_decay = [], []
    head_decay, head_no_decay = [], []

    for name, param in raw_model.named_parameters():
        is_head = any(k in name for k in head_keywords)
        is_no_decay = (param.ndim <= 1) or any(k in name.lower() for k in no_decay_keywords)
        if is_head:
            if is_no_decay:
                head_no_decay.append(param)
            else:
                head_decay.append(param)
        else:
            if is_no_decay:
                backbone_no_decay.append(param)
            else:
                backbone_decay.append(param)

    return [
        {'params': backbone_decay,    'lr': backbone_lr, 'weight_decay': weight_decay, 'group_name': 'backbone_decay'},
        {'params': backbone_no_decay, 'lr': backbone_lr, 'weight_decay': 0.0,          'group_name': 'backbone_no_decay'},
        {'params': head_decay,        'lr': head_lr,     'weight_decay': weight_decay, 'group_name': 'head_decay'},
        {'params': head_no_decay,     'lr': head_lr,     'weight_decay': 0.0,          'group_name': 'head_no_decay'},
    ]


class AsymmetricLossOptimized(nn.Module):
    """
    Asymmetric Loss (ASL) — Ridnik et al., ICCV 2021, tối ưu hóa cho 15 lớp X-quang ngực:
    - Lớp 'No Finding' (chiếm ~55.88% mẫu dương tính) sử dụng gamma_neg=1.0, clip=0.0
      để không triệt tiêu gradient của các ca có bệnh (negative của No Finding).
    - 14 lớp bệnh lý hiếm (0.18% – 16.24%) sử dụng gamma_neg=4.0, clip=0.05.
    - Hỗ trợ pos_weights (mild power-law) cho các lớp cực hiếm (Hernia, Pneumonia, Edema).
    """
    def __init__(self, gamma_neg=4, gamma_pos=0, clip=0.05, eps=1e-4,
                 disable_torch_grad_focal_loss=True, label_smoothing=0.0,
                 pos_weights: Optional[torch.Tensor] = None, no_finding_idx: Optional[int] = 0):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps
        self.disable_torch_grad_focal_loss = disable_torch_grad_focal_loss
        self.label_smoothing = label_smoothing
        self.no_finding_idx = no_finding_idx
        if pos_weights is not None:
            self.register_buffer('pos_weights', pos_weights.float())
        else:
            self.pos_weights = None

    def forward(self, logits, targets):
        orig_targets = targets
        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + self.label_smoothing / 2

        xs_pos = torch.sigmoid(logits)
        xs_neg = 1.0 - xs_pos

        # Per-class clip: không dịch xác suất negative trên kênh 'No Finding'
        if self.clip > 0:
            if self.no_finding_idx is not None and logits.ndim == 2 and logits.shape[1] > self.no_finding_idx:
                clip_vec = torch.full((1, logits.shape[1]), self.clip, device=logits.device, dtype=logits.dtype)
                clip_vec[0, self.no_finding_idx] = 0.0
                xs_neg = (xs_neg + clip_vec).clamp(max=1.0)
            else:
                xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        # Basic cross-entropy (với mild pos_weights cho các lớp bệnh hiếm nếu được cung cấp)
        if self.pos_weights is not None:
            pw = self.pos_weights.to(device=logits.device, dtype=logits.dtype).unsqueeze(0)
            los_pos = targets * pw * torch.log(xs_pos.clamp(min=self.eps))
        else:
            los_pos = targets * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        # Asymmetric Focusing (per-class gamma_neg: 1.0 cho No Finding, self.gamma_neg cho 14 bệnh)
        if self.gamma_neg > 0 or self.gamma_pos > 0:
            if self.no_finding_idx is not None and logits.ndim == 2 and logits.shape[1] > self.no_finding_idx:
                gamma_neg_vec = torch.full((1, logits.shape[1]), float(self.gamma_neg), device=logits.device, dtype=logits.dtype)
                gamma_neg_vec[0, self.no_finding_idx] = 1.0
            else:
                gamma_neg_vec = self.gamma_neg

            if self.disable_torch_grad_focal_loss:
                with torch.no_grad():
                    pt0 = xs_pos * orig_targets
                    pt1 = xs_neg * (1.0 - orig_targets)
                    pt = pt0 + pt1
                    one_sided_gamma = self.gamma_pos * orig_targets + gamma_neg_vec * (1.0 - orig_targets)
                    one_sided_w = torch.pow((1.0 - pt).clamp(min=0.0), one_sided_gamma)
            else:
                pt0 = xs_pos * orig_targets
                pt1 = xs_neg * (1.0 - orig_targets)
                pt = pt0 + pt1
                one_sided_gamma = self.gamma_pos * orig_targets + gamma_neg_vec * (1.0 - orig_targets)
                one_sided_w = torch.pow((1.0 - pt).clamp(min=0.0), one_sided_gamma)
            loss = loss * one_sided_w

        return -loss.sum() / logits.shape[0]


class ModelEMA:
    """
    Exponential Moving Average of model parameters AND buffers với dynamic warmup decay.

    Sử dụng công thức warmup chuẩn:
      d = min(decay, (1 + num_updates) / (10 + num_updates))
    với decay mặc định 0.9997 (cửa sổ hiệu dụng ~3,333 steps ≈ ~1 epoch đầy đủ ở Stage 2),
    khắc phục việc decay=0.999 cũ chỉ nhớ ~1/4 epoch Stage 2.
    """
    def __init__(self, model, decay=0.9997, warmup=True, num_updates=0):
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.num_updates = int(num_updates)
        self.shadow = {}
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.detach().clone()
        for name, buf in model.named_buffers():
            self.shadow[name] = buf.data.detach().clone()

    @torch.no_grad()
    def update(self, model):
        self.num_updates += 1
        d = (
            min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
            if self.warmup
            else self.decay
        )
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(d).add_(param.data, alpha=1.0 - d)
        for name, buf in model.named_buffers():
            if name in self.shadow:
                if self.shadow[name].is_floating_point():
                    self.shadow[name].mul_(d).add_(buf.data, alpha=1.0 - d)
                else:
                    self.shadow[name].copy_(buf.data)

    @torch.no_grad()
    def set_weights_from_state_dict(self, state_dict, device=None, reset_updates=True):
        """Gán lại toàn bộ trọng số EMA (ví dụ khôi phục Best Stage-1 EMA khi chuyển Stage 2)."""
        for name, tensor in state_dict.items():
            if name in self.shadow:
                target_dev = device if device is not None else self.shadow[name].device
                self.shadow[name].copy_(tensor.to(device=target_dev, dtype=self.shadow[name].dtype))
        if reset_updates:
            self.num_updates = 0

    def apply_shadow(self, model):
        """Swap model weights+buffers với EMA (dùng trước validation)."""
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])
        for name, buf in model.named_buffers():
            if name in self.shadow:
                self.backup[name] = buf.data.clone()
                buf.data.copy_(self.shadow[name])

    def restore(self, model):
        """Khôi phục trọng số training gốc (dùng sau validation)."""
        for name, param in model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        for name, buf in model.named_buffers():
            if name in self.backup:
                buf.data.copy_(self.backup[name])
        self.backup = {}


def mixup_batch_with_masks(inputs, targets, masks=None, alpha=0.15):
    """
    Mask-aware MixUp: trộn đồng bộ ảnh, nhãn và bản đồ GT mask.
    Ép lam >= 0.5 để mẫu gốc (kèm source_flag và kênh GT hợp lệ) luôn chiếm đa số.
    """
    if alpha <= 0:
        return inputs, targets, masks
    lam = float(np.random.beta(alpha, alpha))
    lam = max(lam, 1.0 - lam)
    perm = torch.randperm(inputs.size(0), device=inputs.device)
    mixed_inputs = lam * inputs + (1.0 - lam) * inputs[perm]
    mixed_targets = lam * targets + (1.0 - lam) * targets[perm]
    mixed_masks = (lam * masks + (1.0 - lam) * masks[perm]) if masks is not None else None
    return mixed_inputs, mixed_targets, mixed_masks


class DiceLoss(nn.Module):
    """
    Dice Loss + Focal Tversky bổ trợ, hỗ trợ MULTI-CHANNEL (1 kênh/bệnh).

    Với kiến trúc 15 attention map (1 map riêng cho mỗi bệnh), GT mask cũng có
    15 kênh tương ứng. Một ảnh VinDr thường chỉ có bbox cho 1-2 bệnh cụ thể;
    13 kênh còn lại không có annotation cho ảnh đó (KHÔNG đồng nghĩa "không có
    tổn thương" - chỉ đơn giản là không được đánh dấu). Vì vậy bắt buộc phải có
    `valid_mask` [N, num_classes] để chỉ tính Dice/Tversky trên đúng các kênh
    THỰC SỰ có ground-truth bbox cho ảnh đó - bỏ qua hoàn toàn các kênh không
    có annotation (không tính cả "đúng" lẫn "sai" trên kênh đó).

    - mask_smooth=0.0: KHÔNG làm mềm GT mask. Giá trị cũ (0.02) đã vô tình
      biến pixel nền (0→0.02) tạo ra "nền giả" chiếm >90% diện tích, khiến
      Dice/Tversky score bị kẹt ở mức rất thấp (~0.08) dù attention đã đúng.
    - tversky_beta > alpha: phạt nặng hơn False Negative (bỏ sót vùng tổn thương)
      so với False Positive, vì mục tiêu là hỗ trợ bác sĩ không bỏ sót tổn thương.
    - focal_gamma: mũ hóa (1 - Tversky) để tạo gradient DỐC HƠN ở vùng loss còn
      cao (attention chưa khớp vị trí) so với công thức Dice/Tversky tuyến tính
      thông thường.
    """
    def __init__(self, smooth=1e-4, mask_smooth=0.0, tversky_alpha=0.3, tversky_beta=0.7,
                 tversky_weight=0.6, focal_gamma=0.75):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.mask_smooth = mask_smooth
        self.tversky_alpha = tversky_alpha  # phạt False Positive
        self.tversky_beta = tversky_beta    # phạt False Negative (ưu tiên cao hơn)
        self.tversky_weight = tversky_weight
        self.focal_gamma = focal_gamma
        self.last_raw_dice = 0.0  # Lưu raw Dice score (trước khi kết hợp Tversky) để logging

    def forward(self, preds, targets, valid_mask):
        """
        preds:      [N, num_classes, H, W] - attention map dự đoán
        targets:    [N, num_classes, H_orig, W_orig] - GT mask gốc (chưa resize)
        valid_mask: [N, num_classes] bool - True nếu kênh đó có GT bbox thật
        """
        # Nội suy mask gốc cho bằng kích thước attention map
        targets = F.interpolate(targets, size=preds.shape[2:], mode='bilinear', align_corners=False)

        # Label smoothing cho mask (mặc định 0.0 = không smooth)
        if self.mask_smooth > 0:
            targets = targets * (1 - 2 * self.mask_smooth) + self.mask_smooth

        # Chỉ giữ lại các kênh THỰC SỰ có GT (valid_mask=True), gom về dạng phẳng
        # theo từng (sample, class) hợp lệ rồi mới flatten không gian - đảm bảo
        # kênh không có annotation không đóng góp gì vào loss (không tính đúng,
        # không tính sai).
        valid_mask = valid_mask.bool()
        if valid_mask.sum() == 0:
            self.last_raw_dice = 0.0
            return preds.sum() * 0.0  # không có kênh hợp lệ nào -> loss = 0 nhưng vẫn giữ graph

        preds_valid = preds[valid_mask]      # [n_valid, H, W]
        targets_valid = targets[valid_mask]  # [n_valid, H, W]

        preds_flat = preds_valid.contiguous().view(-1)
        targets_flat = targets_valid.contiguous().view(-1)

        intersection = (preds_flat * targets_flat).sum()
        dice = (2. * intersection + self.smooth) / (preds_flat.sum() + targets_flat.sum() + self.smooth)
        self.last_raw_dice = dice.item()  # Lưu raw Dice score để epoch loop in ra
        dice_loss = 1 - dice

        # Focal Tversky: TP, FP, FN tính trên giá trị liên tục (soft), sau đó mũ hóa
        # (1 - Tversky) bằng focal_gamma < 1 để "kéo dãn" gradient ở vùng loss cao.
        TP = (preds_flat * targets_flat).sum()
        FP = (preds_flat * (1 - targets_flat)).sum()
        FN = ((1 - preds_flat) * targets_flat).sum()
        tversky = (TP + self.smooth) / (TP + self.tversky_alpha * FP + self.tversky_beta * FN + self.smooth)
        focal_tversky_loss = (1 - tversky).clamp(min=1e-6) ** self.focal_gamma

        return (1 - self.tversky_weight) * dice_loss + self.tversky_weight * focal_tversky_loss


class AttentionSparsityLoss(nn.Module):
    """
    Class-Conditional Hinge Area Sparsity + Weakly-Supervised MIL Peak Regularization:
    Giải quyết triệt để hiện tượng Attention Map Collapse ở Giai đoạn 2 (mean tụt từ 0.171 xuống 0.010):
      1. Kênh bệnh âm tính (targets == 0): ép trung bình không gian về 0 (L1 background suppression).
      2. Kênh bệnh dương tính (targets == 1):
         - Hinge Area Sparsity: chỉ phạt diện tích khi mean vượt ngưỡng max_pos_area (0.30),
           cho phép vùng tổn thương chiếm tới 30% diện tích ảnh mà không bị phạt về 0.
         - MIL Spatial Peak Loss: khuyến khích đỉnh kích hoạt (spatial max) đạt ít nhất min_pos_peak (0.65),
           cung cấp tín hiệu định vị yếu (weakly-supervised localization) cho cả ảnh NIH (không có bbox)
           và 4 bệnh hoàn toàn không có bbox trong VinDr (Pneumonia, Edema, Emphysema, Hernia).
      3. Binary Entropy: làm sắc nét biên bản đồ nhiệt (gần 0 hoặc gần 1).
    """
    def __init__(self, l1_weight=0.1, entropy_weight=0.05, peak_weight=0.05,
                 max_pos_area=0.30, min_pos_peak=0.65):
        super(AttentionSparsityLoss, self).__init__()
        self.l1_weight = l1_weight
        self.entropy_weight = entropy_weight
        self.peak_weight = peak_weight
        self.max_pos_area = max_pos_area
        self.min_pos_peak = min_pos_peak

    def forward(self, attention_map, targets: Optional[torch.Tensor] = None, no_finding_idx: int = 0):
        # Binary entropy: ép pixel về phân cực (gần 0 hoặc gần 1)
        eps = 1e-4  # An toàn cho FP16
        a = attention_map.clamp(eps, 1 - eps)
        entropy = -(a * torch.log(a) + (1 - a) * torch.log(1 - a))
        entropy_loss = entropy.mean()

        if targets is None:
            l1_loss = attention_map.mean()
            return self.l1_weight * l1_loss + self.entropy_weight * entropy_loss

        # Spatial mean và peak cho từng (sample, class): [N, C]
        spatial_mean = attention_map.mean(dim=(2, 3))
        spatial_peak = attention_map.amax(dim=(2, 3))

        # Tách kênh bệnh dương tính và âm tính (bỏ qua kênh No Finding trong MIL peak)
        t_bin = (targets >= 0.5).float()
        if 0 <= no_finding_idx < t_bin.shape[1]:
            pos_disease_mask = t_bin.clone()
            pos_disease_mask[:, no_finding_idx] = 0.0
        else:
            pos_disease_mask = t_bin
        neg_mask = 1.0 - pos_disease_mask

        # 1. Kênh âm tính: phạt L1 toàn phần về 0
        neg_l1 = (spatial_mean * neg_mask).sum() / neg_mask.sum().clamp(min=1.0)

        # 2. Kênh bệnh dương tính: Hinge area (chỉ phạt nếu tràn > max_pos_area) + MIL Peak (ép max >= min_pos_peak)
        pos_count = pos_disease_mask.sum()
        if pos_count > 0:
            pos_hinge_area = (F.relu(spatial_mean - self.max_pos_area) * pos_disease_mask).sum() / pos_count
            pos_peak_loss = (F.relu(self.min_pos_peak - spatial_peak) * pos_disease_mask).sum() / pos_count
        else:
            pos_hinge_area = attention_map.sum() * 0.0
            pos_peak_loss = attention_map.sum() * 0.0

        area_loss = neg_l1 + pos_hinge_area
        return (
            self.l1_weight * area_loss
            + self.peak_weight * pos_peak_loss
            + self.entropy_weight * entropy_loss
        )


class UncertaintyWeighting(nn.Module):
    """Kendall & Gal 2018 — Uncertainty-based automatic multi-task loss weighting.
    
    Thay vì chỉnh tay trọng số loss (vd dice*2.0, sparsity*0.2), học log(σ²)
    cho mỗi task. Loss = Σ (1/(2σ²_i)) * L_i + log(σ²_i).
    Khi một loss giảm nhanh, σ²_i tự tăng (giảm trọng số) để model phân bổ
    capacity sang task khác.
    """
    def __init__(self, n_tasks=3):
        super().__init__()
        # Khởi tạo log(σ²) = 0 → σ² = 1 → trọng số ban đầu = 0.5
        self.log_vars = nn.Parameter(torch.zeros(n_tasks))
    
    def forward(self, *losses, active_mask=None):
        """Tính weighted loss. active_mask: list[bool] — True nếu loss[i] có data thật,
        False nếu loss[i] = 0 do không có data (vd Dice khi batch không có VinDr).
        Khi active_mask[i]=False, bỏ qua hoàn toàn loss[i] và KHÔNG update log_vars[i]."""
        total = 0
        weighted_losses = []
        # Clamp log_vars để chặn trôi vô hạn khi bất kỳ loss component nào → 0.
        # Khoảng [-4, 4] → precision ∈ [0.018, 54.6] — đủ linh hoạt mà không bùng nổ.
        clamped_log_vars = torch.clamp(self.log_vars, min=-4.0, max=4.0)
        for i, loss in enumerate(losses):
            # Bỏ qua loss không có data — tránh log_vars[i] trôi khi loss luôn = 0
            if active_mask is not None and not active_mask[i]:
                weighted_losses.append(0.0)
                continue
            precision = torch.exp(-clamped_log_vars[i])  # 1/σ²
            # Đúng công thức Kendall & Gal 2018: 0.5 * (1/σ²) * L + 0.5 * log(σ²)
            weighted = 0.5 * precision * loss + 0.5 * clamped_log_vars[i]
            total += weighted
            weighted_losses.append(weighted.item())
        return total, weighted_losses


def _save_training_curves_plot(history: list, save_path: str, model_size: str):
    """Lưu biểu đồ 4 panel theo dõi quá trình huấn luyện theo từng epoch."""
    if not history:
        return
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        epochs = [h['epoch'] for h in history]
        tr_loss = [h['train_loss'] for h in history]
        tr_asl = [h['train_asl'] for h in history]
        val_loss = [h['val_loss'] for h in history]
        val_auc15 = [h['val_auroc_15'] for h in history]
        val_auc14 = [h['val_auroc_14'] for h in history]
        val_prauc = [h['val_prauc_15'] for h in history]
        raw_dice = [h['train_raw_dice'] for h in history]
        attn_mean = [h['attn_mean'] for h in history]
        attn_std = [h['attn_std'] for h in history]
        gate_alpha = [h['gate_alpha'] for h in history]
        lr_bb = [h['lr_backbone'] for h in history]
        lr_hd = [h['lr_head'] for h in history]
        stages = [h['stage'] for h in history]

        s2_start = next((epochs[i] for i, s in enumerate(stages) if s == 2), None)

        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        fig.suptitle(f'CheXNet Hybrid ({model_size.upper()}) Training Diagnostics', fontsize=14, fontweight='bold')

        # Panel 1: Loss
        ax = axes[0, 0]
        ax.plot(epochs, tr_loss, 'o-', label='Train Total (weighted)')
        ax.plot(epochs, tr_asl, 's--', label='Train ASL')
        ax.plot(epochs, val_loss, '^-', label='Val BCE')
        if s2_start is not None:
            ax.axvline(s2_start - 0.5, color='gray', linestyle=':', label='Stage 2 Start')
        ax.set_title('Loss Curves')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

        # Panel 2: Validation Metrics
        ax = axes[0, 1]
        ax.plot(epochs, val_auc15, 'o-', color='#1f77b4', label='Val AUROC (15)')
        ax.plot(epochs, val_auc14, 's--', color='#ff7f0e', label='Val AUROC (14 diseases)')
        ax.plot(epochs, val_prauc, 'd-.', color='#2ca02c', label='Val PR-AUC (15)')
        if s2_start is not None:
            ax.axvline(s2_start - 0.5, color='gray', linestyle=':')
        ax.set_title('Validation Discrimination (EMA + TTA)')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Score')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

        # Panel 3: Attention & Localization Health
        ax = axes[1, 0]
        ax.plot(epochs, raw_dice, 'o-', color='#d62728', label='Raw Dice Score')
        ax.plot(epochs, attn_mean, 's--', color='#9467bd', label='Attention Mean')
        ax.plot(epochs, attn_std, '^--', color='#8c564b', label='Attention Std')
        if s2_start is not None:
            ax.axvline(s2_start - 0.5, color='gray', linestyle=':')
        ax.set_title('Localization & Attention Health')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Value')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

        # Panel 4: Gate Alpha & Learning Rates
        ax = axes[1, 1]
        l1 = ax.plot(epochs, gate_alpha, 'o-', color='#17becf', label='gate_alpha')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('gate_alpha', color='#17becf')
        ax.grid(alpha=0.3)
        ax_r = ax.twinx()
        l2 = ax_r.plot(epochs, lr_bb, 's--', color='#e377c2', label='LR Backbone')
        l3 = ax_r.plot(epochs, lr_hd, '^:', color='#7f7f7f', label='LR Head')
        ax_r.set_yscale('log')
        ax_r.set_ylabel('Learning Rate (log)')
        lines = l1 + l2 + l3
        ax.legend(lines, [l.get_label() for l in lines], fontsize=8, loc='best')
        ax.set_title('Gate Dynamics & LR Schedule')

        plt.tight_layout()
        tmp_png = f"{save_path}.tmp.png"
        plt.savefig(tmp_png, dpi=150, bbox_inches='tight')
        plt.close(fig)
        os.replace(tmp_png, save_path)
    except Exception as exc:
        print(f"⚠️  Không thể vẽ biểu đồ training curves: {exc}")


class HybridTrainer:
    CLASS_NAMES = [
        'No Finding', 'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration',
        'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax',
        'Consolidation', 'Edema', 'Emphysema', 'Fibrosis',
        'Pleural_Thickening', 'Hernia'
    ]

    @staticmethod
    def train(pathDirData: str, pathFileTrain: str, pathFileVal: str,
              model_size: str, img_size: int, trBatchSize: int, trMaxEpoch: int,
              pathModel: str = 'Trainedmodel/hybrid_model.pth',
              preload_images: bool = False, num_workers_preload: int = 8,
              resume_path: str = None, use_torch_compile: bool = False,
              num_workers_train: int = 12,
              pathModelDeploy: Optional[str] = None,
              log_dir: Optional[str] = None,
              grad_accum_steps: int = 1,
              grad_checkpointing: Optional[bool] = None,
              top_k_soup: int = 3,
              stage1_max_epochs: Optional[int] = None):
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"\nDevice: {device}")
        
        # ── Tối ưu hóa GPU (A100/H100) ──
        if device.type == 'cuda':
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        # ── AMP (Automatic Mixed Precision) ──
        use_amp = device.type == 'cuda'
        if use_amp:
            compute_cap = torch.cuda.get_device_capability(0)
            amp_dtype = torch.bfloat16 if compute_cap >= (8, 0) else torch.float16
        else:
            amp_dtype = torch.float32
        use_scaler = use_amp and (amp_dtype == torch.float16)
        scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)
        if use_amp:
            dtype_name = 'BF16' if amp_dtype == torch.bfloat16 else 'FP16'
            print(f"⚡ AMP: {dtype_name} | GradScaler: {'ON' if use_scaler else 'OFF'}")
        
        # ---- Build Model
        print(f"\n🏗️ Building Hybrid Model ({model_size.upper()}, img_size={img_size})...")
        model = HybridCNNViTModel(
            num_classes=15,
            model_size=model_size,
            img_size=img_size,
            grad_checkpointing=grad_checkpointing,
        ).to(device)
        print(f"   • Gradient Checkpointing: {'ON' if getattr(model, 'grad_checkpointing_enabled', False) else 'OFF'}")
        
        # Multi-GPU: ưu tiên DDP > DataParallel
        use_ddp = False
        if torch.cuda.device_count() > 1:
            if 'LOCAL_RANK' in os.environ:
                local_rank = int(os.environ['LOCAL_RANK'])
                if not dist.is_initialized():
                    dist.init_process_group(backend='nccl')
                torch.cuda.set_device(local_rank)
                device = torch.device(f'cuda:{local_rank}')
                model = model.to(device)
                model = DDP(model, device_ids=[local_rank])
                use_ddp = True
                if _is_main_process():
                    print(f"🚀 DDP: ENABLED ({torch.cuda.device_count()} GPUs, rank {dist.get_rank()})")
            else:
                model = torch.nn.DataParallel(model)
                print(f"⚠️  DataParallel: {torch.cuda.device_count()} GPUs "
                      f"(dùng `torchrun --nproc_per_node={torch.cuda.device_count()} main.py` để tăng tốc với DDP)")

        # ── torch.compile (PyTorch 2.0+) ──
        if use_torch_compile and device.type == 'cuda' and hasattr(torch, 'compile'):
            try:
                compile_target = _unwrap_model(model)
                compiled = torch.compile(compile_target, mode='reduce-overhead')
                if isinstance(model, (nn.DataParallel, DDP)):
                    model.module = compiled
                else:
                    model = compiled
                print("⚡ torch.compile: ENABLED (reduce-overhead mode)")
            except Exception as e:
                print(f"⚠️  torch.compile không khả dụng: {e}")
        elif not use_torch_compile:
            print("ℹ️  torch.compile: DISABLED (use_torch_compile=False)")

        # ---- Resume từ checkpoint cũ nếu được yêu cầu
        resume_epoch = 0
        resume_stage = 1
        resume_best_auroc = 0.0
        resume_ckpt = None
        if resume_path and os.path.isfile(resume_path):
            print(f"\n🔄 Resume từ checkpoint: {resume_path}")
            ckpt = load_checkpoint_safe(resume_path, device)
            if 'training_state_dict' in ckpt:
                state_dict = extract_state_dict({'state_dict': ckpt['training_state_dict']})
                print("ℹ️  Load TRAINING weights (không phải EMA) để resume training")
            else:
                state_dict = extract_state_dict(ckpt)
                print("ℹ️  Checkpoint cũ — dùng state_dict (có thể là EMA weights)")
            target_model = _unwrap_model(model)
            target_model.load_state_dict(state_dict)
            resume_epoch      = ckpt.get('epoch', 0)
            resume_stage      = ckpt.get('stage', 1)
            resume_best_auroc = ckpt.get('best_auroc', 0.0)
            ckpt_model_size   = ckpt.get('model_size', model_size)
            ckpt_img_size     = ckpt.get('img_size', img_size)
            if ckpt_model_size != model_size or ckpt_img_size != img_size:
                print(f"⚠️  Checkpoint: model_size={ckpt_model_size}, img_size={ckpt_img_size}")
                print(f"    Tham số hiện tại: model_size={model_size}, img_size={img_size}")
                print("    Đảm bảo hai bộ tham số khớp nhau để tránh lỗi khi load weights.")
            print(f"✅ Đã load checkpoint (epoch {resume_epoch}, stage {resume_stage}, "
                  f"best AUROC={resume_best_auroc:.4f})")
            print(f"   Sẽ tiếp tục từ epoch {resume_epoch + 1}, "
                  f"còn tối đa {trMaxEpoch} epoch nữa.")
            resume_ckpt = ckpt
        elif resume_path:
            print(f"⚠️  Không tìm thấy checkpoint tại '{resume_path}' — bắt đầu train mới.")

        # ---- Data Transforms (Bảo toàn góc sườn hoành / đỉnh phổi + antialias đồng nhất)
        class ImageOnlyTransform(torch.nn.Module):
            """Áp dụng transform chỉ lên 3 kênh ảnh đầu tiên (hỗ trợ cả tensor 3 kênh lẫn 18 kênh)."""
            def __init__(self, transform):
                super().__init__()
                self.transform = transform
            def forward(self, combined):
                if combined.shape[0] == 3:
                    return self.transform(combined)
                img = self.transform(combined[:3])
                return torch.cat([img, combined[3:]], dim=0)

        _base_geometric = [
            transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.90, 1.10), antialias=True),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        ]
        _color_augs = [
            ImageOnlyTransform(transforms.ColorJitter(brightness=0.15, contrast=0.15)),
            ImageOnlyTransform(transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))),
        ]
        transformTrain_stage1 = transforms.Compose(_base_geometric)
        transformTrain_stage2 = transforms.Compose(_base_geometric + _color_augs)
        transformTrain = transformTrain_stage2 if resume_stage == 2 else transformTrain_stage1
        
        transformVal = transforms.Compose([
            transforms.Resize(int(img_size * 1.14), antialias=True),
            transforms.CenterCrop(img_size),
        ])

        print("\n📂 Loading datasets...")
        datasetTrain = DatasetGenerator(
            pathDirData, pathFileTrain, transformTrain,
            preload_images=preload_images, num_workers_preload=num_workers_preload
        )
        datasetVal = DatasetGenerator(
            pathDirData, pathFileVal, transformVal,
            preload_images=preload_images, num_workers_preload=num_workers_preload
        )

        vin_indices_train = [i for i, s in enumerate(datasetTrain.sources) if s == VINDR_SOURCE_NAME]
        vin_subset_train = torch.utils.data.Subset(datasetTrain, vin_indices_train)
        
        num_workers = num_workers_train        
        ddp_sampler_stage1 = None
        ddp_sampler_val = None
        if use_ddp:
            ddp_sampler_stage1 = torch.utils.data.distributed.DistributedSampler(vin_subset_train, shuffle=True)
            ddp_sampler_val = torch.utils.data.distributed.DistributedSampler(datasetVal, shuffle=False)

        loader_stage1 = FastDataLoader.create_dataloader(
            vin_subset_train, batch_size=trBatchSize,
            shuffle=(ddp_sampler_stage1 is None), num_workers=num_workers,
            sampler=ddp_sampler_stage1
        )
        hybrid_sampler = HybridBatchSampler(datasetTrain.sources, trBatchSize)
        loader_stage2 = FastDataLoader.create_dataloader(
            datasetTrain, batch_size=trBatchSize, num_workers=num_workers, batch_sampler=hybrid_sampler
        )
        dataLoaderVal = FastDataLoader.create_dataloader(
            datasetVal, batch_size=trBatchSize, shuffle=False, num_workers=num_workers,
            sampler=ddp_sampler_val
        )

        # ---- Optimizers, Grad Accumulation & Loss
        grad_accum_steps = max(1, int(grad_accum_steps))
        eff_bs = trBatchSize * grad_accum_steps
        lr_scale = min(1.5, max(0.75, (eff_bs / 64.0) ** 0.5))
        print(f"📦 Batch Config: micro_bs={trBatchSize}, grad_accum={grad_accum_steps}, eff_bs={eff_bs}, lr_scale={lr_scale:.3f}")

        init_backbone_lr = (1e-4 if resume_stage == 1 else (8e-5 if model_size == 'base' else 5e-5)) * lr_scale
        init_head_lr = (5e-4 if resume_stage == 1 else 2e-4) * lr_scale
        param_groups = build_optimizer_param_groups(
            model, backbone_lr=init_backbone_lr, head_lr=init_head_lr, weight_decay=0.05
        )
        optimizer = optim.AdamW(param_groups, weight_decay=0.05)

        no_finding_idx = HybridTrainer.CLASS_NAMES.index('No Finding')
        freqs = datasetTrain.class_frequencies.clamp(min=1e-4, max=1.0 - 1e-4)
        pos_weights = torch.pow((1.0 - freqs) / freqs, 0.15).clamp(min=1.0, max=2.5)
        pos_weights[no_finding_idx] = 1.0

        criterion_bce = AsymmetricLossOptimized(
            gamma_neg=4, gamma_pos=0, clip=0.05,
            label_smoothing=0.02 if resume_stage == 2 else 0.0,
            pos_weights=pos_weights.to(device), no_finding_idx=no_finding_idx
        )
        criterion_val = nn.BCEWithLogitsLoss()
        criterion_dice = DiceLoss()
        criterion_sparsity = AttentionSparsityLoss()

        uncertainty_weights = UncertaintyWeighting(n_tasks=2).to(device)
        optimizer.add_param_group({
            'params': uncertainty_weights.parameters(),
            'lr': 1e-3,
            'weight_decay': 0.0,
            'group_name': 'uncertainty_weights'
        })

        def _build_stage2_scheduler(opt, total_s2_epochs: int):
            if total_s2_epochs >= 3:
                w_sch = optim.lr_scheduler.LinearLR(opt, start_factor=0.2, end_factor=1.0, total_iters=1)
                c_sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_s2_epochs - 1), eta_min=1e-6)
                return optim.lr_scheduler.SequentialLR(opt, schedulers=[w_sch, c_sch], milestones=[1])
            return optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_s2_epochs), eta_min=1e-6)

        if resume_stage == 2:
            scheduler = _build_stage2_scheduler(optimizer, max(1, trMaxEpoch))
        else:
            warmup_epochs = min(3, max(1, trMaxEpoch - 1))
            warmup_scheduler = optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
            )
            cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, trMaxEpoch - warmup_epochs), eta_min=1e-6
            )
            scheduler = optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup_scheduler, cosine_scheduler],
                milestones=[warmup_epochs]
            )

        # ── EMA (decay=0.9997 + dynamic warmup) ──
        target_model_ref = _unwrap_model(model)
        resume_ema_updates = resume_ckpt.get('ema_num_updates', 0) if resume_ckpt else 0
        ema = ModelEMA(target_model_ref, decay=0.9997, warmup=True, num_updates=resume_ema_updates)
        if resume_path and os.path.isfile(resume_path):
            print("ℹ️  EMA khởi tạo từ checkpoint weights")
        print(f"🎯 ASL: gamma_neg={criterion_bce.gamma_neg} (NoFinding=1.0), gamma_pos={criterion_bce.gamma_pos}, clip={criterion_bce.clip}")
        print(f"📊 EMA: decay={ema.decay} (dynamic warmup ON)")

        history = []
        if resume_ckpt is not None:
            history = list(resume_ckpt.get('history', []))
            if 'optimizer_state_dict' in resume_ckpt:
                try:
                    optimizer.load_state_dict(resume_ckpt['optimizer_state_dict'])
                    print("✅ Đã khôi phục Optimizer state")
                except Exception as e:
                    print(f"⚠️  Không load được optimizer state: {e} — khởi tạo lại momentum")
            if 'scaler_state_dict' in resume_ckpt:
                try:
                    scaler.load_state_dict(resume_ckpt['scaler_state_dict'])
                    print("✅ Đã khôi phục GradScaler state")
                except Exception as e:
                    print(f"⚠️  Không load được scaler state: {e}")
            if 'scheduler_state_dict' in resume_ckpt:
                try:
                    scheduler.load_state_dict(resume_ckpt['scheduler_state_dict'])
                    print("✅ Đã khôi phục Scheduler state")
                except Exception as e:
                    print(f"⚠️  Không load được scheduler state: {e}")
            if 'uncertainty_weights_state_dict' in resume_ckpt:
                try:
                    saved_uw = resume_ckpt['uncertainty_weights_state_dict']
                    saved_log_vars = saved_uw.get('log_vars', None)
                    current_n = uncertainty_weights.log_vars.data.shape[0]
                    if saved_log_vars is not None and saved_log_vars.shape[0] != current_n:
                        uncertainty_weights.log_vars.data = saved_log_vars[:current_n].clone()
                    else:
                        uncertainty_weights.load_state_dict(saved_uw)
                    print(f"✅ Đã khôi phục UncertaintyWeighting (log_vars={uncertainty_weights.log_vars.data.tolist()})")
                except Exception as e:
                    print(f"⚠️  Không load được uncertainty_weights state: {e}")

            stage1_dice_met_ever = resume_ckpt.get('stage1_dice_met_ever', False)
            del resume_ckpt
        else:
            stage1_dice_met_ever = False

        # Đường dẫn lưu Dual Checkpoints & Real-time Logs
        resolved_deploy_path = pathModelDeploy or derive_deploy_path(pathModel)
        resolved_log_dir = log_dir or os.path.join(os.path.dirname(os.path.abspath(pathModel)), 'logs')
        if _is_main_process():
            os.makedirs(resolved_log_dir, exist_ok=True)
            os.makedirs(os.path.dirname(os.path.abspath(pathModel)), exist_ok=True)
            os.makedirs(os.path.dirname(os.path.abspath(resolved_deploy_path)), exist_ok=True)
        csv_metrics_path = os.path.join(resolved_log_dir, f'train_{model_size}_metrics.csv')
        jsonl_history_path = os.path.join(resolved_log_dir, f'train_{model_size}_history.jsonl')
        curves_png_path = os.path.join(resolved_log_dir, f'training_curves_{model_size}.png')
        print(f"💾 Checkpoint Full  : {pathModel}")
        print(f"📦 Checkpoint Deploy: {resolved_deploy_path}")
        print(f"📝 Real-time Logs   : {resolved_log_dir}")

        bestAUROC = resume_best_auroc
        stage = resume_stage
        current_loader = loader_stage1 if stage == 1 else loader_stage2
        stage1_streak = 0
        best_stage1_ema_state = None
        best_ckpt_payload = None
        stage2_snapshots = []  # list[(val_auroc15, global_epoch, cpu_ema_state_dict)]

        patience_stage1 = 10
        patience_stage2 = 7
        early_stop_patience = patience_stage1 if stage == 1 else patience_stage2
        epochs_no_improve = 0

        stage_label = f"Giai đoạn {stage}" if stage == 1 else "Giai đoạn 2 (Resume)"
        print(f"\n🚀 Bắt đầu {stage_label}: Warm-up Attention với Bounding Box")
        if resume_epoch > 0:
            print(f"   (Tiếp tục từ epoch {resume_epoch}, best AUROC={bestAUROC:.4f})")

        for epoch in range(trMaxEpoch):
            global_epoch = resume_epoch + epoch + 1
            is_cooldown = (stage == 2 and trMaxEpoch >= 4 and epoch >= trMaxEpoch - 2)
            print(f"\n{'='*72}\nEpoch [{global_epoch}] (session {epoch+1}/{trMaxEpoch}) - STAGE {stage}{' [COOLDOWN]' if is_cooldown else ''}\n{'='*72}")

            if use_ddp and stage == 1 and ddp_sampler_stage1 is not None:
                ddp_sampler_stage1.set_epoch(global_epoch)
            if use_ddp and ddp_sampler_val is not None:
                ddp_sampler_val.set_epoch(global_epoch)

            # Label smoothing & Mask-aware MixUp chỉ bật ở Stage 2 (và tắt ở 2 epoch Cooldown cuối)
            if stage == 2 and not is_cooldown:
                criterion_bce.label_smoothing = 0.02
                epoch_mixup_alpha = 0.15
                epoch_mixup_prob = 0.4
            else:
                criterion_bce.label_smoothing = 0.0
                epoch_mixup_alpha = 0.0
                epoch_mixup_prob = 0.0

            lr_backbone_cur = next((pg['lr'] for pg in optimizer.param_groups if pg.get('group_name', '').startswith('backbone')), 0.0)
            lr_head_cur = next((pg['lr'] for pg in optimizer.param_groups if pg.get('group_name', '').startswith('head')), 0.0)

            epoch_t0 = time.perf_counter()
            trainLoss, bceLoss, diceLoss, sparsityLoss, rawDice, attnMean, attnStd, trainThr, peakVramGb = HybridTrainer.epochTrain(
                model, current_loader, optimizer, criterion_bce, criterion_dice, criterion_sparsity, device, stage,
                no_finding_idx=no_finding_idx, scaler=scaler, amp_dtype=amp_dtype, ema=ema,
                uncertainty_weights=uncertainty_weights, grad_accum_steps=grad_accum_steps,
                mixup_alpha=epoch_mixup_alpha, mixup_prob=epoch_mixup_prob,
            )

            # Val: dùng EMA weights để đánh giá
            target_model_ref = _unwrap_model(model)
            ema.apply_shadow(target_model_ref)
            (
                valLoss, valAUROC, valAUROC14, valPRAUC, valAcc,
                perClassAuroc, perClassPrauc, youdenThresholds, f1Thresholds
            ) = HybridTrainer.epochVal(
                model, dataLoaderVal, criterion_val, device,
                amp_dtype=amp_dtype, use_tta=True
            )
            ema_snapshot_cpu = (
                {k: v.detach().cpu().clone() for k, v in target_model_ref.state_dict().items()}
                if _is_main_process() else None
            )
            ema.restore(target_model_ref)
            epoch_elapsed = time.perf_counter() - epoch_t0

            gate_raw_val = float(_unwrap_model(model).gate_alpha_raw.detach().cpu().item())
            gate_alpha_val = float((1.0 / (1.0 + np.exp(-gate_raw_val))) * getattr(_unwrap_model(model), 'max_gate_alpha', 0.8))

            log_vars = uncertainty_weights.log_vars.data.tolist()
            precisions = [float(torch.exp(-v).item()) for v in uncertainty_weights.log_vars.data]
            sparsity_w = 0.1 if stage == 1 else 0.05

            print(f"\n⏱️  Time: {epoch_elapsed:.1f}s ({trainThr:.1f} img/s) | Peak VRAM: {peakVramGb:.2f} GB | LR(bb/hd): {lr_backbone_cur:.2e}/{lr_head_cur:.2e} | gate_alpha: {gate_alpha_val:.4f}")
            print(f"🔧 UW log_vars: ASL={log_vars[0]:.3f}, Dice={log_vars[1]:.3f} | Precision(1/σ²): ASL={precisions[0]:.3f}, Dice={precisions[1]:.3f} | SparsityW={sparsity_w}")
            print(f"Train - Total: {trainLoss:.4f} | ASL: {bceLoss:.4f} | DiceLoss: {diceLoss:.4f} | RawDice: {rawDice:.4f} | Sparsity: {sparsityLoss:.4f} | MixUp: {epoch_mixup_prob:.1f}/{criterion_bce.label_smoothing:.2f}")
            print(f"Val   - Loss: {valLoss:.4f} | AUROC(15): {valAUROC:.4f} | AUROC(14): {valAUROC14:.4f} | PR-AUC(15): {valPRAUC:.4f} | Acc@0.5: {valAcc:.4f}")
            print("   Per-Class Val AUROC / PR-AUC:")
            for cls_idx, cls_name in enumerate(HybridTrainer.CLASS_NAMES):
                print(f"     • {cls_name:<20} AUROC={perClassAuroc[cls_idx]:.4f}  PR-AUC={perClassPrauc[cls_idx]:.4f}  Thr*={youdenThresholds[cls_idx]:.3f}")

            epoch_record = {
                'epoch': global_epoch,
                'stage': stage,
                'cooldown': is_cooldown,
                'elapsed_sec': round(epoch_elapsed, 2),
                'throughput_img_s': round(trainThr, 2),
                'peak_vram_gb': round(peakVramGb, 3),
                'lr_backbone': float(lr_backbone_cur),
                'lr_head': float(lr_head_cur),
                'gate_alpha': round(gate_alpha_val, 5),
                'uw_logvar_asl': round(float(log_vars[0]), 4),
                'uw_logvar_dice': round(float(log_vars[1]), 4),
                'train_loss': round(float(trainLoss), 5),
                'train_asl': round(float(bceLoss), 5),
                'train_dice_loss': round(float(diceLoss), 5),
                'train_raw_dice': round(float(rawDice), 5),
                'train_sparsity': round(float(sparsityLoss), 5),
                'attn_mean': round(float(attnMean), 5),
                'attn_std': round(float(attnStd), 5),
                'val_loss': round(float(valLoss), 5),
                'val_auroc_15': round(float(valAUROC), 5),
                'val_auroc_14': round(float(valAUROC14), 5),
                'val_prauc_15': round(float(valPRAUC), 5),
                'val_acc': round(float(valAcc), 5),
                'per_class_auroc': {HybridTrainer.CLASS_NAMES[i]: round(float(perClassAuroc[i]), 5) for i in range(len(HybridTrainer.CLASS_NAMES))},
                'per_class_prauc': {HybridTrainer.CLASS_NAMES[i]: round(float(perClassPrauc[i]), 5) for i in range(len(HybridTrainer.CLASS_NAMES))},
            }
            history.append(epoch_record)

            if _is_main_process():
                csv_exists = os.path.isfile(csv_metrics_path) and os.path.getsize(csv_metrics_path) > 0
                csv_cols = [k for k in epoch_record.keys() if not isinstance(epoch_record[k], dict)]
                with open(csv_metrics_path, 'a', newline='', encoding='utf-8') as cf:
                    writer = csv.DictWriter(cf, fieldnames=csv_cols)
                    if not csv_exists:
                        writer.writeheader()
                    writer.writerow({k: epoch_record[k] for k in csv_cols})
                    cf.flush()
                with open(jsonl_history_path, 'a', encoding='utf-8') as jf:
                    jf.write(json.dumps(epoch_record, ensure_ascii=False) + '\n')
                    jf.flush()
                _save_training_curves_plot(history, curves_png_path, model_size)

            scheduler.step()

            # Check Stage Transition & Top-K Soup Collection
            transition_now = False
            if stage == 1:
                if best_stage1_ema_state is None or valAUROC >= bestAUROC:
                    best_stage1_ema_state = {k: v.clone() for k, v in ema_snapshot_cpu.items()} if ema_snapshot_cpu is not None else None

                stage1_threshold_met = (diceLoss < 0.65) and (valAUROC > 0.68)
                if stage1_threshold_met:
                    if not stage1_dice_met_ever:
                        print(f"🎉 Lần đầu đạt chuẩn Dice! Reset bestAUROC từ {bestAUROC:.4f} xuống {valAUROC - 1.0:.4f}")
                        bestAUROC = valAUROC - 1.0
                        stage1_dice_met_ever = True
                    stage1_streak += 1
                    print(f"  ✓ Stage 1 threshold met ({stage1_streak}/2): Dice={diceLoss:.4f}<0.65, AUROC={valAUROC:.4f}>0.68")
                else:
                    stage1_streak = 0

                if stage1_streak >= 2:
                    transition_now = True
                elif stage1_max_epochs is not None and (epoch + 1) >= stage1_max_epochs:
                    print(f"\n⏭️ Đạt giới hạn Stage 1 ({stage1_max_epochs} epochs) — chuyển sang Stage 2")
                    transition_now = True
                elif stage1_max_epochs is None and (epoch + 1) >= 6 and rawDice >= 0.35 and valAUROC > 0.68:
                    print(f"\n⏭️ Đạt ngưỡng dự phòng Stage 1 tại epoch {epoch + 1} (RawDice={rawDice:.4f}>=0.35, AUROC={valAUROC:.4f}>0.68) — chuyển sang Stage 2")
                    transition_now = True
            else:
                # Stage 2: thu thập ứng viên cho Top-K EMA Model Soup
                if top_k_soup > 1 and ema_snapshot_cpu is not None:
                    stage2_snapshots.append((float(valAUROC), int(global_epoch), ema_snapshot_cpu))
                    stage2_snapshots.sort(key=lambda item: item[0], reverse=True)
                    if len(stage2_snapshots) > top_k_soup:
                        del stage2_snapshots[top_k_soup:]

            # Save Best Dual Checkpoints (trước khi Stage 2 re-anchor để không ghi nhầm scheduler/optimizer cũ)
            if valAUROC > bestAUROC:
                bestAUROC = valAUROC
                epochs_no_improve = 0
                if _is_main_process():
                    raw_m = _unwrap_model(model)
                    training_state = {k: v.detach().cpu().clone() for k, v in raw_m.state_dict().items()}
                    ema_state = ema_snapshot_cpu if ema_snapshot_cpu is not None else {k: v.detach().cpu().clone() for k, v in training_state.items()}
                    best_ckpt_payload = {
                        'epoch': global_epoch,
                        'state_dict': ema_state,
                        'training_state_dict': training_state,
                        'best_auroc': bestAUROC,
                        'best_auroc_14': float(valAUROC14),
                        'best_prauc': float(valPRAUC),
                        'stage': stage,
                        'stage1_dice_met_ever': stage1_dice_met_ever,
                        'model_size': model_size,
                        'img_size': img_size,
                        'class_names': list(HybridTrainer.CLASS_NAMES),
                        'optimal_thresholds': [float(x) for x in youdenThresholds],
                        'f1_optimal_thresholds': [float(x) for x in f1Thresholds],
                        'history': history,
                        'ema_num_updates': int(ema.num_updates),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'scaler_state_dict': scaler.state_dict(),
                        'uncertainty_weights_state_dict': uncertainty_weights.state_dict(),
                    }
                    save_full_and_deploy_checkpoints(
                        best_ckpt_payload,
                        full_path=pathModel,
                        deploy_path=resolved_deploy_path,
                        optimal_thresholds=youdenThresholds,
                    )
                    print(f"✅ Dual checkpoints saved (epoch {global_epoch}, Val AUROC: {bestAUROC:.4f})")
            else:
                epochs_no_improve += 1
                print(f"⏳ No improvement ({epochs_no_improve}/{early_stop_patience})")

            if transition_now and (epoch + 1) < trMaxEpoch:
                print("\n🔓 Chuyển sang Giai đoạn 2 (Toàn bộ dữ liệu + Hybrid 1:3 Sampler + Mask-Aware MixUp)")
                stage = 2
                current_loader = loader_stage2
                early_stop_patience = patience_stage2
                epochs_no_improve = 0
                datasetTrain.transform = transformTrain_stage2

                # Khôi phục Best Stage-1 EMA vào model & EMA để bước vào Stage 2 sạch sẽ
                if best_stage1_ema_state is not None:
                    raw_m = _unwrap_model(model)
                    raw_m.load_state_dict({k: v.to(device) for k, v in best_stage1_ema_state.items()}, strict=True)
                    ema.set_weights_from_state_dict(best_stage1_ema_state, device=device, reset_updates=True)
                    print("   🔄 Đã khôi phục Best Stage-1 EMA làm điểm xuất phát cho Stage 2")
                    best_stage1_ema_state = None

                s2_backbone_lr = (8e-5 if model_size == 'base' else 5e-5) * lr_scale
                s2_head_lr = 2e-4 * lr_scale
                s2_param_groups = build_optimizer_param_groups(
                    model, backbone_lr=s2_backbone_lr, head_lr=s2_head_lr, weight_decay=0.05
                )
                optimizer = optim.AdamW(s2_param_groups, weight_decay=0.05)
                optimizer.add_param_group({
                    'params': uncertainty_weights.parameters(),
                    'lr': 1e-3,
                    'weight_decay': 0.0,
                    'group_name': 'uncertainty_weights'
                })
                scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)
                remaining_s2 = max(1, trMaxEpoch - epoch - 1)
                scheduler = _build_stage2_scheduler(optimizer, remaining_s2)
                print(f"   📉 Stage 2 Warmup+Cosine: backbone_lr={s2_backbone_lr:.2e}, head_lr={s2_head_lr:.2e}, epochs={remaining_s2}")

            if epochs_no_improve >= early_stop_patience and not transition_now:
                print(f"\n🛑 Early stopping triggered tại epoch {global_epoch} (patience={early_stop_patience})")
                break

        # ── Top-K EMA Model Soup cuối buổi train ──
        if _is_main_process() and len(stage2_snapshots) >= 2 and best_ckpt_payload is not None:
            print(f"\n🥣 Đánh giá Top-{len(stage2_snapshots)} EMA Model Soup...")
            soup_epochs = [ep for _, ep, _ in stage2_snapshots]
            soup_scores = [sc for sc, _, _ in stage2_snapshots]
            print(f"   Ứng viên epochs={soup_epochs} | Val AUROCs={[round(s, 4) for s in soup_scores]}")
            base_sd = stage2_snapshots[0][2]
            soup_sd = OrderedDict()
            n_snap = float(len(stage2_snapshots))
            for k, v0 in base_sd.items():
                if v0.is_floating_point():
                    acc_t = torch.zeros_like(v0, dtype=torch.float32)
                    for _, _, snap_sd in stage2_snapshots:
                        acc_t += snap_sd[k].float()
                    soup_sd[k] = acc_t / n_snap
                else:
                    soup_sd[k] = v0.clone()

            raw_m = _unwrap_model(model)
            raw_m.load_state_dict({k: v.to(device) for k, v in soup_sd.items()}, strict=True)
            (
                soupValLoss, soupAuroc15, soupAuroc14, soupPrauc15, soupAcc,
                soupPerAuroc, soupPerPrauc, soupYoudenThr, soupF1Thr
            ) = HybridTrainer.epochVal(
                model, dataLoaderVal, criterion_val, device, amp_dtype=amp_dtype, use_tta=True
            )
            print(f"   • Single Best Val AUROC : {bestAUROC:.4f}")
            print(f"   • Model Soup Val AUROC  : {soupAuroc15:.4f} (AUROC14={soupAuroc14:.4f}, PR-AUC={soupPrauc15:.4f})")

            if soupAuroc15 >= bestAUROC:
                bestAUROC = soupAuroc15
                best_ckpt_payload['state_dict'] = soup_sd
                best_ckpt_payload['best_auroc'] = float(soupAuroc15)
                best_ckpt_payload['best_auroc_14'] = float(soupAuroc14)
                best_ckpt_payload['best_prauc'] = float(soupPrauc15)
                best_ckpt_payload['optimal_thresholds'] = [float(x) for x in soupYoudenThr]
                best_ckpt_payload['f1_optimal_thresholds'] = [float(x) for x in soupF1Thr]
                best_ckpt_payload['model_soup_epochs'] = soup_epochs
                soup_record = {
                    'epoch': 'soup',
                    'stage': 2,
                    'soup_epochs': soup_epochs,
                    'val_loss': round(float(soupValLoss), 5),
                    'val_auroc_15': round(float(soupAuroc15), 5),
                    'val_auroc_14': round(float(soupAuroc14), 5),
                    'val_prauc_15': round(float(soupPrauc15), 5),
                    'val_acc': round(float(soupAcc), 5),
                    'selected': True,
                }
                history.append(soup_record)
                best_ckpt_payload['history'] = history
                with open(jsonl_history_path, 'a', encoding='utf-8') as jf:
                    jf.write(json.dumps(soup_record, ensure_ascii=False) + '\n')
                    jf.flush()
                save_full_and_deploy_checkpoints(
                    best_ckpt_payload,
                    full_path=pathModel,
                    deploy_path=resolved_deploy_path,
                    optimal_thresholds=soupYoudenThr,
                )
                print(f"✅ Model Soup thắng! Đã cập nhật Dual Checkpoints (AUROC: {soupAuroc15:.4f})")
            else:
                print("ℹ️  Giữ nguyên Single Best checkpoint (cao hơn Model Soup).")

        stage2_snapshots.clear()

        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()

    @staticmethod
    def epochTrain(model, dataLoader, optimizer, criterion_bce, criterion_dice, criterion_sparsity, device, stage,
                   no_finding_idx=0, scaler=None, amp_dtype=torch.float32, ema=None, uncertainty_weights=None,
                   grad_accum_steps: int = 1, mixup_alpha: float = 0.0, mixup_prob: float = 0.0):
        model.train()
        total_loss, total_bce, total_dice, total_sparsity = 0.0, 0.0, 0.0, 0.0
        total_raw_dice = 0.0
        n_dice_batches = 0
        attn_mean_sum, attn_std_sum = 0.0, 0.0
        samples_processed = 0

        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        t_start = time.perf_counter()

        use_amp = (amp_dtype != torch.float32)
        grad_accum_steps = max(1, int(grad_accum_steps))
        n_batches = len(dataLoader)

        pbar = tqdm(dataLoader, desc="Training", ncols=100)
        for step_idx, (inputs, targets, masks, source_flags) in enumerate(pbar):
            bs_cur = inputs.size(0)
            samples_processed += bs_cur
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            source_flags = source_flags.to(device, non_blocking=True)

            if step_idx % grad_accum_steps == 0:
                optimizer.zero_grad(set_to_none=True)

            if stage >= 2 and mixup_alpha > 0 and mixup_prob > 0 and random.random() < mixup_prob:
                inputs, targets, masks = mixup_batch_with_masks(inputs, targets.float(), masks.float(), alpha=mixup_alpha)

            with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):
                logits, attention_maps = model(inputs)

            logits = logits.float()
            attention_maps = attention_maps.float()

            attn_mean_sum += attention_maps.mean().item()
            attn_std_sum += attention_maps.std().item()

            vin_mask = (source_flags == 1)

            bce_loss = criterion_bce(logits, targets.float())
            total_bce += bce_loss.item()

            sparsity_loss = criterion_sparsity(attention_maps, targets.float(), no_finding_idx=no_finding_idx)
            total_sparsity += sparsity_loss.item()

            dice_loss_val = torch.tensor(0.0, device=device)
            has_valid_dice = False
            if vin_mask.sum() > 0:
                vin_attention = attention_maps[vin_mask]
                vin_gt_masks = masks[vin_mask].float()
                valid_mask = (vin_gt_masks.sum(dim=(2, 3)) > 0)
                valid_mask[:, no_finding_idx] = False
                has_valid_dice = valid_mask.sum() > 0
                dice_loss_val = criterion_dice(vin_attention, vin_gt_masks, valid_mask)
                if has_valid_dice:
                    total_dice += dice_loss_val.item()
                    total_raw_dice += criterion_dice.last_raw_dice
                    n_dice_batches += 1

            sparsity_weight = 0.1 if stage == 1 else 0.05
            if uncertainty_weights is not None:
                loss, _ = uncertainty_weights(bce_loss, dice_loss_val, active_mask=[True, has_valid_dice])
                loss = loss + sparsity_weight * sparsity_loss
            else:
                loss = bce_loss + dice_loss_val * (2.0 if stage == 1 else 1.2) + sparsity_loss * sparsity_weight

            probs_all = torch.sigmoid(logits)
            p_no_finding = probs_all[:, no_finding_idx]
            p_diseases = torch.cat([probs_all[:, :no_finding_idx], probs_all[:, no_finding_idx+1:]], dim=1)
            p_max_disease = p_diseases.max(dim=1)[0]
            consistency_loss = (p_no_finding * p_max_disease).mean()
            raw_loss = loss + consistency_loss * 0.1

            scaled_loss = raw_loss / float(grad_accum_steps)
            if scaler is not None and scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            should_step = ((step_idx + 1) % grad_accum_steps == 0) or ((step_idx + 1) == n_batches)
            if should_step:
                if scaler is not None and scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    if uncertainty_weights is not None:
                        torch.nn.utils.clip_grad_norm_(uncertainty_weights.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    if uncertainty_weights is not None:
                        torch.nn.utils.clip_grad_norm_(uncertainty_weights.parameters(), max_norm=1.0)
                    optimizer.step()

                if ema is not None:
                    ema.update(_unwrap_model(model))

            total_loss += raw_loss.item()
            pbar.set_postfix({'Loss': f'{raw_loss.item():.4f}', 'Spars': f'{sparsity_loss.item():.3f}'})

        denom = max(1, n_batches)
        avg_attn_mean = attn_mean_sum / denom
        avg_attn_std = attn_std_sum / denom
        avg_sparsity = total_sparsity / denom
        elapsed = max(1e-6, time.perf_counter() - t_start)
        throughput = samples_processed / elapsed
        peak_vram_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == 'cuda' else 0.0

        print(f"📐 Attention stats - mean: {avg_attn_mean:.3f} | std: {avg_attn_std:.3f}")
        if avg_attn_std < 0.05:
            print(f"⚠️  CẢNH BÁO: Attention map có dấu hiệu collapse (mean={avg_attn_mean:.3f}, std={avg_attn_std:.3f} < 0.05).")

        avg_dice = total_dice / n_dice_batches if n_dice_batches > 0 else 0.0
        avg_raw_dice = total_raw_dice / n_dice_batches if n_dice_batches > 0 else 0.0
        return (
            total_loss / denom,
            total_bce / denom,
            avg_dice,
            avg_sparsity,
            avg_raw_dice,
            avg_attn_mean,
            avg_attn_std,
            throughput,
            peak_vram_gb,
        )

    @staticmethod
    def epochVal(model, dataLoader, criterion_bce, device, amp_dtype=torch.float32, use_tta=False):
        model.eval()
        total_loss = 0.0
        allPreds, allTargets = [], []
        use_amp = (amp_dtype != torch.float32)
        
        tta_label = "Validation+TTA" if use_tta else "Validation"
        pbar = tqdm(dataLoader, desc=tta_label, ncols=100)
        with torch.no_grad():
            for inputs, targets, _, _ in pbar:
                inputs = inputs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):
                    logits, _ = model(inputs)
                logits = logits.float()
                
                if use_tta:
                    with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):
                        logits_flip, _ = model(torch.flip(inputs, dims=[3]))
                    logits_flip = logits_flip.float()
                    avg_probs = (torch.sigmoid(logits) + torch.sigmoid(logits_flip)) / 2.0
                else:
                    avg_probs = torch.sigmoid(logits)
                
                loss = criterion_bce(logits, targets.float())
                total_loss += loss.item()
                allPreds.append(avg_probs.cpu())
                allTargets.append(targets.float().cpu())
                
        allPreds = torch.cat(allPreds, dim=0).numpy()
        allTargets = torch.cat(allTargets, dim=0).numpy()

        num_classes = allTargets.shape[1]
        per_class_auroc = []
        per_class_prauc = []
        youden_thresholds = []
        f1_thresholds = []

        for i in range(num_classes):
            gt_i = allTargets[:, i]
            pr_i = allPreds[:, i]
            try:
                per_class_auroc.append(float(roc_auc_score(gt_i, pr_i)))
            except Exception:
                per_class_auroc.append(float('nan'))
            try:
                per_class_prauc.append(float(average_precision_score(gt_i, pr_i)) if gt_i.sum() > 0 else float('nan'))
            except Exception:
                per_class_prauc.append(float('nan'))
            try:
                fpr, tpr, thr_roc = roc_curve(gt_i, pr_i)
                best_j = int(np.argmax(tpr - fpr))
                youden_thresholds.append(float(np.clip(thr_roc[best_j], 0.01, 0.99)))
            except Exception:
                youden_thresholds.append(0.5)
            try:
                prec, rec, thr_pr = precision_recall_curve(gt_i, pr_i)
                f1s = (2.0 * prec[:-1] * rec[:-1]) / np.maximum(prec[:-1] + rec[:-1], 1e-8)
                best_f = int(np.argmax(f1s)) if len(f1s) > 0 else 0
                f1_thresholds.append(float(np.clip(thr_pr[best_f], 0.01, 0.99)) if len(thr_pr) > 0 else 0.5)
            except Exception:
                f1_thresholds.append(0.5)

        auroc_15 = float(np.nanmean(per_class_auroc))
        auroc_14 = float(np.nanmean(per_class_auroc[1:])) if num_classes > 1 else auroc_15
        prauc_15 = float(np.nanmean(per_class_prauc))
        acc = accuracy_score(allTargets.flatten(), (allPreds >= 0.5).astype(int).flatten())

        if auroc_15 <= 0.55 or np.isnan(auroc_15):
            print(f"\n🔍 DEBUG AUROC={auroc_15:.4f} — Kiểm tra predictions:")
            print(f"   Pred range: [{allPreds.min():.6f}, {allPreds.max():.6f}] | mean={allPreds.mean():.6f} | std={allPreds.std():.6f}")
            print(f"   Target sum per class: {allTargets.sum(axis=0).astype(int).tolist()}")

        return (
            total_loss / max(1, len(dataLoader)),
            auroc_15,
            auroc_14,
            prauc_15,
            acc,
            np.array(per_class_auroc, dtype=np.float32),
            np.array(per_class_prauc, dtype=np.float32),
            np.array(youden_thresholds, dtype=np.float32),
            np.array(f1_thresholds, dtype=np.float32),
        )

    @staticmethod
    def computeAUROC_mean(dataGT, dataPRED):
        aurocIndividual = []
        for i in range(dataGT.shape[1]):
            try:
                aurocIndividual.append(roc_auc_score(dataGT[:, i], dataPRED[:, i]))
            except Exception:
                aurocIndividual.append(np.nan)
        return np.nanmean(aurocIndividual)
