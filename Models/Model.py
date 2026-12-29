# Model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class HybridCNNViTModel(nn.Module):
    """
    Hybrid ConvNeXtV2 + SwinV2 for Multi-label Classification with Residual Masking
    """
    def __init__(self, num_classes=15, model_size='base', img_size=384, dropout_rate=0.3,
                 pretrained=True, drop_path_rate=None, num_msd=5, grad_checkpointing=None):
        """
        pretrained: True khi TRAIN (cần tải ImageNet weights làm điểm khởi tạo).
                    False khi INFERENCE/BACKEND — chỉ cần đúng "khung" kiến trúc,
                    toàn bộ trọng số thật sẽ được nạp đè bằng checkpoint đã fine-tune
                    ngay sau đó. Trước đây tham số này không tồn tại nên backend
                    (main.py) gọi HybridCNNViTModel(..., pretrained=False) sẽ ném
                    TypeError ngay khi khởi tạo -> model không bao giờ load được,
                    mọi request /predict chỉ nhận lỗi "Mô hình chưa được tải".
        drop_path_rate: Stochastic Depth rate chống overfit cho ConvNeXtV2 & SwinV2.
                        Mặc định: 0.3 cho Large, 0.2 cho Base khi train (pretrained=True),
                        0.0 khi inference (pretrained=False). Không làm thay đổi state_dict.
        num_msd: Số nhánh Multi-Sample Dropout (MSD) ở Classifier Head khi training
                 (giảm phương sai gradient tương đương R-Drop nhưng tốn ~0% thời gian).
                 Khi model.eval(), Dropout tắt hoàn toàn nên kết quả giống hệt 1 nhánh.
        grad_checkpointing: None (tự động bật cho Large trên GPU < 65 GB VRAM khi train),
                            hoặc True/False ép buộc bật/tắt.
        """
        super(HybridCNNViTModel, self).__init__()

        if drop_path_rate is None:
            if pretrained:
                drop_path_rate = 0.3 if model_size == 'large' else 0.2
            else:
                drop_path_rate = 0.0
        self.num_msd = num_msd
        
        # Chọn cấu hình cặp Backbone khớp độ phân giải ảnh để giữ nguyên native window
        _CONVNEXTV2_TAGS = {
            'large': {
                384: 'convnextv2_large.fcmae_ft_in22k_in1k_384',
                256: 'convnextv2_large.fcmae_ft_in22k_in1k_384',  # fallback
            },
            'base': {
                384: 'convnextv2_base.fcmae_ft_in22k_in1k_384',
                256: 'convnextv2_base.fcmae_ft_in1k',  # pretrained @224, OK cho 256
            },
        }
        _SWINV2_TAGS = {
            'large': {
                384: 'swinv2_large_window12to24_192to384.ms_in22k_ft_in1k',
                256: 'swinv2_large_window12to16_192to256.ms_in22k_ft_in1k',
            },
            'base': {
                384: 'swinv2_base_window12to24_192to384.ms_in22k_ft_in1k',
                256: 'swinv2_base_window12to16_192to256.ms_in22k_ft_in1k',
            },
        }
        if model_size == 'large':
            cnn_name = _CONVNEXTV2_TAGS['large'].get(img_size, 'convnextv2_large.fcmae_ft_in22k_in1k_384')
            swin_name = _SWINV2_TAGS['large'].get(img_size, 'swinv2_large_window12to24_192to384.ms_in22k_ft_in1k')
            cnn_dim, swin_dim = 1536, 1536
        else: # base
            cnn_name = _CONVNEXTV2_TAGS['base'].get(img_size, 'convnextv2_base.fcmae_ft_in22k_in1k_384')
            swin_name = _SWINV2_TAGS['base'].get(img_size, 'swinv2_base_window12to24_192to384.ms_in22k_ft_in1k')
            cnn_dim, swin_dim = 1024, 1024

        self.model_size = model_size
        self.img_size = int(img_size)
        self.embedding_dim = int(swin_dim)

        # 1. Local Feature Extractor (CNN) với Stochastic Depth (drop_path_rate)
        self.cnn = timm.create_model(
            cnn_name, pretrained=pretrained, features_only=True, drop_path_rate=drop_path_rate
        )
        
        # FPN for multi-scale attention map
        cnn_feature_info = self.cnn.feature_info
        self.cnn_stage3_dim = cnn_feature_info[-2]['num_chs']
        self.cnn_stage4_dim = cnn_feature_info[-1]['num_chs']
        
        self.fpn_lateral = nn.Conv2d(self.cnn_stage3_dim, swin_dim, kernel_size=1)
        self.fpn_merge = nn.Sequential(
            nn.Conv2d(swin_dim, swin_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(swin_dim),
            nn.GELU(),
        )

        # Projector để đồng bộ số kênh giữa CNN và ViT (nếu cần)
        self.channel_proj = nn.Conv2d(cnn_dim, swin_dim, kernel_size=1) if cnn_dim != swin_dim else nn.Identity()

        # 2. Global Context (ViT - Lấy stage cuối của SwinV2) với Stochastic Depth
        swin_full = timm.create_model(
            swin_name, pretrained=pretrained, num_classes=0, global_pool='', drop_path_rate=drop_path_rate
        )
        self.vit_blocks = swin_full.layers[-1] 
        if hasattr(self.vit_blocks, 'downsample') and self.vit_blocks.downsample is not None:
            self.vit_blocks.downsample = nn.Identity()
        self.vit_norm = swin_full.norm
        self.swin_window = tuple(int(x) for x in self.vit_blocks.blocks[0].window_size)

        # 3. Attention Map Generator (Segmentation Head)
        # Output num_classes kênh (1 attention map RIÊNG cho mỗi bệnh) thay vì 1
        # map dùng chung. Mỗi kênh học cách khoanh vùng tổn thương đặc trưng cho
        # đúng bệnh đó (vd kênh Cardiomegaly học khoanh vùng tim to, kênh Mass
        # học khoanh vùng khối u...).
        self.num_classes = num_classes
        self.attention_head = nn.Sequential(
            nn.Conv2d(swin_dim, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.Conv2d(256, num_classes, kernel_size=1),
            nn.Sigmoid()
        )

        # Chia kênh của cnn_features (swin_dim kênh) thành num_classes NHÓM để
        # mỗi nhóm được gate riêng bởi đúng attention map của bệnh tương ứng.
        # swin_dim không chia hết cho num_classes (vd 1024/15) -> các nhóm đầu
        # nhận floor(swin_dim/num_classes) kênh, nhóm CUỐI nhận phần dư còn lại
        # (không đều, nhưng đơn giản và không làm mất/lặp kênh nào).
        base_group_size = swin_dim // num_classes
        self.channel_group_sizes = [base_group_size] * (num_classes - 1)
        self.channel_group_sizes.append(swin_dim - base_group_size * (num_classes - 1))
        assert sum(self.channel_group_sizes) == swin_dim

        # 4. Classifier Head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(swin_dim, num_classes)
        )

        # Gate alpha: học được nhưng bị giới hạn trong [0, max_gate_alpha] qua Sigmoid.
        # Khởi tạo thấp (tương đương alpha~0.3 sau sigmoid) và chặn trần 0.8 để nhánh
        # BCE không thể "ăn gian" bằng cách đẩy gate lên quá cao - nếu gate_alpha lớn
        # và attention_map collapse về ~1.0 khắp nơi, residual gần như nhân đôi toàn bộ
        # feature mà không cần học đúng vùng tổn thương. Giới hạn trần giữ ảnh hưởng
        # của attention luôn ở mức có ý nghĩa nhưng không quá áp đảo.
        self.max_gate_alpha = 0.8
        self.gate_alpha_raw = nn.Parameter(torch.tensor([-0.5]))  # sigmoid(-0.5)*0.8 ≈ 0.30

        # Gradient Checkpointing: tự động bật cho Large trên GPU < 65 GB VRAM để tránh OOM,
        # và tự động tắt trên H100/A100 80GB để tăng tốc backward ~25%.
        if grad_checkpointing is not None:
            enable_gc = bool(grad_checkpointing)
        elif pretrained and model_size == 'large':
            has_large_gpu = (
                torch.cuda.is_available()
                and (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) >= 65.0
            )
            enable_gc = not has_large_gpu
        else:
            enable_gc = False
        self.grad_checkpointing_enabled = enable_gc

        if enable_gc:
            self.cnn.set_grad_checkpointing(True)
            # Bật grad checkpointing trên swin_full TRƯỚC khi trích xuất layers,
            # timm SwinV2 propagate flag xuống từng SwinTransformerV2Stage.
            # Verify bằng cách bật trên cả swin_full (propagate) lẫn trực tiếp
            # trên self.vit_blocks nếu có method.
            swin_full.set_grad_checkpointing(True)
            if hasattr(self.vit_blocks, 'set_grad_checkpointing'):
                self.vit_blocks.set_grad_checkpointing(True)
            elif hasattr(self.vit_blocks, 'grad_checkpointing'):
                self.vit_blocks.grad_checkpointing = True

    def forward(self, x, return_embedding=False):
        """
        return_embedding=False (mặc định): trả về (logits, attention_map) — GIỮ NGUYÊN
            hành vi cũ để không phá TrainModel.py / predict_single.py / head_map.py,
            tất cả đang unpack đúng 2 giá trị.
        return_embedding=True: trả thêm (logits, attention_map, pooled) — `pooled`
            là vector đặc trưng sau Global Average Pooling (trước classifier), dùng
            làm embedding cho CBIR (cbir.py). Trước đây main.py/cbir.py gọi
            model(x, return_embedding=True) nhưng forward() cũ không có tham số
            này -> TypeError, khiến /predict luôn lỗi và index CBIR không bao giờ
            build được (build_index bắt lỗi rồi âm thầm nhét vector 0 giả vào index).
        """
        # 1. Trích xuất đặc trưng cục bộ
        cnn_all = self.cnn(x)
        cnn_features_low = cnn_all[-2]
        cnn_features = cnn_all[-1] 
        cnn_features = self.channel_proj(cnn_features)
        
        # Chuẩn bị shape cho SwinV2
        vit_input = cnn_features.permute(0, 2, 3, 1) 
        
        # 2. Tính toán Attention toàn cục qua ViT
        vit_features = self.vit_blocks(vit_input)
        vit_features = self.vit_norm(vit_features)
        vit_features = vit_features.permute(0, 3, 1, 2)

        # FPN: upsample coarse vit_features to match higher-res stage[-2]
        lateral = self.fpn_lateral(cnn_features_low)
        vit_up = F.interpolate(vit_features, size=lateral.shape[2:], mode='bilinear', align_corners=False)
        fpn_features = self.fpn_merge(vit_up + lateral)

        # 3. Sinh Attention Map (Mask) [B, num_classes, H, W] - 1 kênh/bệnh
        attention_map_hires = self.attention_head(fpn_features) 
        attention_map = attention_map_hires
        
        # Cho gated residual attention, downscale về kích thước coarse
        attention_map_coarse = F.interpolate(
            attention_map_hires, size=cnn_features.shape[2:],
            mode='bilinear', align_corners=False
        )

        # ====================================================================
        # Gated Residual Attention theo NHÓM KÊNH (per-class channel grouping)
        # gate_alpha được khởi tạo trong __init__ để optimizer theo dõi đúng
        #
        # Mỗi bệnh có 1 nhóm kênh CNN feature riêng (self.channel_group_sizes)
        # VÀ 1 attention map riêng (attention_map[:, k]). Nhóm kênh thứ k chỉ bị
        # gate bởi đúng attention map của bệnh thứ k - không trộn lẫn thông tin
        # không gian giữa các bệnh khác nhau. Sau đó ghép lại đúng thứ tự kênh
        # ban đầu để vào classifier.
        #
        # KHÔNG còn clamp(min=0.1) như trước: clamp cũ tạo "sàn an toàn" khiến
        # attention_map có thể đổ về ~1.0 ở MỌI pixel mà vẫn không bị phạt gì ở
        # nhánh classification. Bỏ sàn này để nhánh BCE thực sự phụ thuộc vào
        # việc attention phải khoanh đúng vùng.
        # ====================================================================

        gate_alpha = torch.sigmoid(self.gate_alpha_raw) * self.max_gate_alpha
        gated_groups = []
        ch_start = 0
        for k, group_size in enumerate(self.channel_group_sizes):
            ch_end = ch_start + group_size
            group_features = cnn_features[:, ch_start:ch_end, :, :]
            group_attention = attention_map_coarse[:, k:k+1, :, :]  # [B,1,H,W], broadcast theo kênh
            highlighted_group = group_features * group_attention
            gated_group = group_features + gate_alpha * highlighted_group
            gated_groups.append(gated_group)
            ch_start = ch_end
        masked_features = torch.cat(gated_groups, dim=1)

        # 5. Global Average Pooling & Phân loại (Multi-Sample Dropout khi training)
        pooled = F.adaptive_avg_pool2d(masked_features, (1, 1)).flatten(1)
        if self.training and self.num_msd > 1:
            logits = torch.stack([self.classifier(pooled) for _ in range(self.num_msd)], dim=0).mean(dim=0)
        else:
            logits = self.classifier(pooled)

        if return_embedding:
            return logits, attention_map, pooled
        return logits, attention_map

    def set_grad_checkpointing(self, enable=True):
        """Bật / tắt gradient checkpointing cho CNN và ViT blocks."""
        self.grad_checkpointing_enabled = bool(enable)
        if hasattr(self.cnn, 'set_grad_checkpointing'):
            try:
                self.cnn.set_grad_checkpointing(enable)
            except Exception:
                pass
        for m in self.vit_blocks.modules():
            if hasattr(m, 'grad_checkpointing'):
                m.grad_checkpointing = enable
            if hasattr(m, 'set_grad_checkpointing'):
                try:
                    m.set_grad_checkpointing(enable)
                except Exception:
                    pass
