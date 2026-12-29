# 🫁 CheXNet Hybrid AI — Hệ Thống Hỗ Trợ Phân Tích Ảnh X-Quang Lồng Ngực

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Express](https://img.shields.io/badge/Express-5.x-000000.svg?style=flat&logo=express&logoColor=white)](https://expressjs.com/)
[![React](https://img.shields.io/badge/React-19.2-61DAFB.svg?style=flat&logo=react&logoColor=black)](https://react.dev/)
[![YOLO11](https://img.shields.io/badge/YOLO11m-Ultralytics-00FFFF.svg?style=flat)](https://github.com/ultralytics/ultralytics)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-lecuong25%2FCheXNet--Hybrid--CXR-FFD21E.svg?style=flat&logo=huggingface&logoColor=black)](https://huggingface.co/lecuong25/CheXNet-Hybrid-CXR)

> **🤗 Pretrained Weights:** Bộ trọng số triển khai chính thức (`hybrid_large.pth`, `hybrid_base.pth`, `yolov11m.pt` — chuẩn `weights_only=True`, nhúng sẵn 15 ngưỡng tối ưu Youden) được lưu trữ công khai tại **[huggingface.co/lecuong25/CheXNet-Hybrid-CXR](https://huggingface.co/lecuong25/CheXNet-Hybrid-CXR)**.

**CheXNet Hybrid AI** là hệ thống nghiên cứu **CADx (Computer-Aided Diagnosis)** hỗ trợ phân tích ảnh X-quang ngực, kết hợp mô hình phân loại đa nhãn **Hybrid CNN–ViT (`ConvNeXtV2` + `SwinV2`)** cho **15 nhãn lớp** (14 bệnh lý/dấu hiệu phổi + `No Finding`) với bộ định vị tổn thương **YOLO11m** (`14` lớp VinDr-CXR), cơ chế **FPN Grad-CAM / Attention fallback** cho các nhãn chưa có khung YOLO, cùng nền tảng web 3 tầng (React 19 + Express 5 TypeScript Gateway + FastAPI AI Service).

---

## 📑 Mục Lục

- [🌟 Đặc Điểm Thực Tế Của Hệ Thống](#-đặc-điểm-thực-tế-của-hệ-thống)
- [🏗️ Kiến Trúc Tổng Thể](#️-kiến-trúc-tổng-thể)
  - [1. Sơ Đồ Luồng Web Full-Stack](#1-sơ-đồ-luồng-web-full-stack)
  - [2. Mô Hình Phân Loại Hybrid (`Models/Model.py`)](#2-mô-hình-phân-loại-hybrid-modelsmodelpy)
  - [3. Bộ Định Vị YOLO11m & Cơ Chế Bổ Sung Từ Hybrid](#3-bộ-định-vị-yolo11m--cơ-chế-bổ-sung-từ-hybrid)
  - [4. Khối Phân Tích Lâm Sàng & Tra Cứu Ca Tương Tự](#4-khối-phân-tích-lâm-sàng--tra-cứu-ca-tương-tự)
- [🎓 Quy Trình Huấn Luyện & Đóng Gói](#-quy-trình-huấn-luyện--đóng-gói)
- [💻 Ngăn Xếp Công Nghệ Thực Tế](#-ngăn-xếp-công-nghệ-thực-tế)
- [📂 Cấu Trúc Thư Mục Dự Án](#-cấu-trúc-thư-mục-dự-án)
- [📊 Số Liệu Phần Cứng, Checkpoint & Đánh Giá Thực Nghiệm](#-số-liệu-phần-cứng-checkpoint--đánh-giá-thực-nghiệm)
- [🚀 Hướng Dẫn Cài Đặt, Khởi Chạy & Kiểm Thử](#-hướng-dẫn-cài-đặt-khởi-chạy--kiểm-thử)
- [📚 Danh Mục Bệnh Lý Nhận Diện](#-danh-mục-bệnh-lý-nhận-diện)
- [⚖️ Tuyên Bố Miễn Trừ Trách Nhiệm Y Tế](#️-tuyên-bố-miễn-trừ-trách-nhiệm-y-tế)

---

## 🌟 Đặc Điểm Thực Tế Của Hệ Thống

1. **Phân loại đa nhãn Hybrid CNN–ViT (`HybridCNNViTModel`, đầu vào `384×384`)**:
   - Kết hợp nhánh đặc trưng cục bộ `ConvNeXtV2` và stage cuối của nhánh ngữ cảnh toàn cục `SwinV2` (cửa sổ tự nhiên `12×12`), giải mã qua `FPN`, sinh **15 bản đồ chú ý riêng biệt cho từng lớp bệnh** và điều chế qua cơ chế `Per-Class Residual Channel Gating` (`α = Sigmoid(θ_gate) × 0.8`).
   - Toàn bộ các checkpoint triển khai chính thức trên Hugging Face ([`hybrid_large.pth`](https://huggingface.co/lecuong25/CheXNet-Hybrid-CXR/blob/main/hybrid_large.pth) và [`hybrid_base.pth`](https://huggingface.co/lecuong25/CheXNet-Hybrid-CXR/blob/main/hybrid_base.pth)) đều tương thích `weights_only=True`, khớp khóa kiến trúc `100%` và **nhúng sẵn bộ 15 ngưỡng tối ưu từng lớp (`optimal_thresholds`)** hiệu chỉnh theo Youden's $J$ trên tập Validation.
   - Trên web (`/v3/predict`), kết quả trả về **đủ 15 xác suất** cùng quyết định vượt ngưỡng và cảnh báo xung đột `No Finding`; JPEG heatmap kết xuất cho tối đa 6 nhãn dương tính có xác suất cao nhất, nhưng mọi nhãn dương tính từ vị trí thứ 7 trở đi vẫn được giữ nguyên trong danh sách chẩn đoán, báo cáo PDF và `hybrid_boxes`.

2. **Định vị đa nguồn minh bạch (`YOLO11m` + Hybrid Fallback)**:
   - Chạy song song `YOLODetector` (`Trainedmodel/yolov11m.pt`, `imgsz=1024`, `conf=0.15`, lọc Cascade `P_cls × Conf_YOLO`) cho `14` lớp tổn thương VinDr-CXR.
   - Với các nhãn vượt ngưỡng chưa có YOLO box (như `Pneumonia`, `Edema`, `Emphysema`, `Hernia` không có trong bộ nhãn VinDr-CXR), `Backend/main.py` trích xuất `hybrid_boxes` (quy chiếu về tọa độ ảnh gốc) từ **FPN Grad-CAM** (`model.fpn_merge`) hoặc **Attention Map** (lọc phổi + fallback thô).
   - Trên trình xem `XrayViewer` (một khung ảnh duy nhất), `yolo_detections` (viền liền `#58d6a4`) và `hybrid_boxes` (viền đứt `#f59e0b`) được tách biệt rõ ràng: mặc định hiển thị bệnh nổi bật nhất, khi bác sĩ chọn dấu hiệu nào thì hiển thị khung và bản đồ chú ý của dấu hiệu đó.

3. **Kiểm soát đầu vào, truy vết thực thi và lưu trữ an toàn**:
   - Hỗ trợ JPEG, PNG và DICOM đơn khung thang độ xám (`pydicom 3.0.1`: `MONOCHROME1/2`, áp dụng `Modality LUT` / `VOI LUT`, gỡ bỏ toàn bộ thẻ metadata bệnh nhân trước khi xuất `preview.png`).
   - Bộ kiểm định `ClipChestXRayValidator` (`open-clip-torch` `ViT-B-32` + bộ lọc ảnh màu thông thường) từ chối các ảnh không phải phim X-quang ngực tại `/v3/predict`.
   - `ModelCallTrace` gắn PyTorch forward hook trực tiếp lên `hybrid` và `yolo` để ghi nhật ký đối chiếu thực thi thật (`traceId`, `forwardCalls`, `inputShape`, `outputShape`, thời gian thực thi) vào `.runtime/inference-audit.log`, lưu MongoDB và in vào phiếu PDF.

4. **Quản lý ca bệnh & báo cáo quy tắc lâm sàng (không dùng LLM ngoài)**:
   - API Gateway Node.js/Express 5 TypeScript (`Backend/src/`) cung cấp xác thực JWT + phân quyền RBAC (`admin`, `doctor`, `user`), quản lý bệnh nhân, tải phim bất đồng bộ kèm `Idempotency-Key`, Socket.IO thông báo thời gian thực (`scan:completed`), xác minh phiếu với khóa lạc quan `revision` (`HTTP 409`), cổng thống kê nghiên cứu và xuất CSV UTF-8 BOM / PDF tiếng Việt qua ReportLab.
   - Báo cáo lâm sàng được sinh từ hệ quy tắc RSNA/ACR trong [`Backend/report_generator.py`](Backend/report_generator.py) và ma trận đồng xuất hiện `15×15` tại [`Backend/post_processing.py`](Backend/post_processing.py). **Hệ thống vận hành hoàn toàn nội bộ, không gọi Google Gemini hay bất kỳ LLM bên ngoài nào.**

---

## 🏗️ Kiến Trúc Tổng Thể

### 1. Sơ Đồ Luồng Web Full-Stack

```mermaid
flowchart TB
    FE["Frontend (React 19 + Vite 8 + AntD 6)<br/>Cổng 5173 · Giao diện y khoa & /legacy.html"]
    GW["API Gateway (Express 5 + TypeScript)<br/>Cổng 3006 (Docker: 3000) · JWT • RBAC • Socket.IO"]
    DB[("MongoDB 7.0<br/>Users • Patients • Scans • Diagnoses")]
    RD[("Redis 7.0 (tùy chọn)<br/>Kiểm tra health")]
    AI["AI Service Wrapper (Backend.ai_service.main)<br/>Cổng 8000 • InferenceRunner (1 worker, queue cap 3)"]
    VAL["Giải mã DICOM (pydicom) + CLIP ViT-B-32 Validator"]
    HYB["Backend.main (HybridCNNViTModel Large/Base + YOLO11m)<br/>FPN Grad-CAM / Attention • Cascade • ReportGen • ReferenceStore (FAISS)"]

    FE <-->|"REST + Socket.IO"| GW
    GW <--> DB
    GW -.-> RD
    GW -->|"POST /v3/predict, /v3/reference-cases"| AI
    AI --> VAL --> HYB
```

### 2. Mô Hình Phân Loại Hybrid (`Models/Model.py`)

Kiến trúc `HybridCNNViTModel` hỗ trợ hai cấu hình `base` và `large` ở độ phân giải chuẩn `384×384` (duy trì kích thước lưới đặc trưng `12×12` ở Stage 4, khớp hoàn hảo cửa sổ tự nhiên `12×12` của Swin Transformer V2):

| Thành phần | Cấu hình `base` (`125,263,967` params) | Cấu hình `large` (`279,118,207` params) | Đầu ra tại `384×384` |
|:---|:---|:---|:---|
| CNN Backbone | `convnextv2_base.fcmae_ft_in22k_in1k_384` | `convnextv2_large.fcmae_ft_in22k_in1k_384` | Stage 3: `[B, 512/768, 24, 24]`; Stage 4: `[B, 1024/1536, 12, 12]` |
| ViT Branch | `swinv2_base_window12to24_192to384.ms_in22k_ft_in1k` (`layers[-1]`, cửa sổ `12×12`) | `swinv2_large_window12to24_192to384.ms_in22k_ft_in1k` (`layers[-1]`, cửa sổ `12×12`) | `[B, 1024/1536, 12, 12]` |
| FPN Decoder | `Conv1x1` Stage 3 + `Upsample(2×)` ViT → `Conv3x3 + BN + GELU` | `Conv1x1` Stage 3 + `Upsample(2×)` ViT → `Conv3x3 + BN + GELU` | `[B, 1024/1536, 24, 24]` |
| Attention Head | `Conv3x3(→256) + BN + GELU + Conv1x1(→15) + Sigmoid` | `Conv3x3(→256) + BN + GELU + Conv1x1(→15) + Sigmoid` | `[B, 15, 24, 24]` |
| Channel Gating | Chia 15 nhóm kênh (`14×68 + 1×72`), `α ∈ [0, 0.8]` | Chia 15 nhóm kênh (`14×102 + 1×108`), `α ∈ [0, 0.8]` | `[B, 1024/1536, 12, 12]` |
| Embedding & Head | GAP `[B, 1024]` + `5× Multi-Sample Dropout` → Linear `15` | GAP `[B, 1536]` + `5× Multi-Sample Dropout` → Linear `15` | Logits `[B, 15]` + `pooled` (`1024D`/`1536D`) |

### 3. Bộ Định Vị YOLO11m & Cơ Chế Bổ Sung Từ Hybrid

- **Nhánh YOLO11m (`Backend/yolo_detector.py`)**:
  - Mô hình `YOLO11m` (`20,063,802` tham số) suy luận trên ảnh gốc tại `imgsz=1024`, `conf=0.15`, phát hiện **14 lớp VinDr-CXR**: `Aortic enlargement`, `Atelectasis`, `Calcification`, `Cardiomegaly`, `Consolidation`, `ILD`, `Infiltration`, `Lung Opacity`, `Nodule/Mass`, `Other lesion`, `Pleural effusion`, `Pleural thickening`, `Pneumothorax`, `Pulmonary fibrosis`.
  - Ánh xạ sang hệ khóa CheXNet qua `VINDR_TO_CHEXNET` (`Nodule/Mass → Mass`, `Pleural effusion → Effusion`, `Pulmonary fibrosis → Fibrosis`, `Pleural thickening → Pleural_Thickening`; 5 lớp riêng của VinDr giữ nguyên tên gốc).
  - Bộ lọc Cascade (`P_CheXNet × Conf_YOLO`): `Pneumothorax: 0.05`, `Cardiomegaly: 0.10`, `Effusion: 0.10`, `Consolidation: 0.12`, các lớp khác `0.15` (các lớp chỉ có ở VinDr dùng `Conf_YOLO >= 0.15`).
- **Nhánh Fallback Từ Hybrid (`Backend/main.py`)**:
  - Đối với mọi bệnh vượt ngưỡng `optimal_thresholds` mà YOLO chưa khoanh khung, `_select_hybrid_localization` chọn **FPN Grad-CAM** trên `model.fpn_merge` (cho 4 lớp không có trong VinDr-CXR là `Pneumonia`, `Edema`, `Emphysema`, `Hernia`, hoặc khi attention không tạo được khung) hoặc bản đồ chú ý từ `attention_head` đã lọc mặt nạ phổi (tự động khôi phục từ attention thô nếu mask làm triệt tiêu vùng chú ý), rồi chiếu ngược từ hệ tọa độ `CenterCrop(384)` về kích thước ảnh gốc (`>= 0.2%` diện tích ảnh, tối đa 2 khung/bệnh).
- **Trực quan hóa**:
  - Trên Web UI (`XrayViewer.tsx`): chế độ khung chỉ vẽ khung của **dấu hiệu đang chọn**, phân biệt YOLO (xanh `#58d6a4`, nét liền) và Hybrid Fallback (vàng cam `#f59e0b`, nét đứt).
  - Trên CLI (`run_predict.py`, mặc định dùng `hybrid_large.pth`): xuất `_bbox.png`, `_fusion.png` (Display Fusion lồng ghép Attention Map bên trong YOLO box) và `_predict.png`.

### 4. Khối Phân Tích Lâm Sàng & Tra Cứu Ca Tương Tự

- **Phân vùng phổi (`Backend/lung_segmentation.py`)**: CLAHE + Gaussian Blur `5×5` + Otsu nghịch đảo + biến đổi hình thái học (bỏ qua lọc phổi đối với `Cardiomegaly`, `Hernia`, `No Finding`), ước lượng 6 vùng giải phẫu (`Đỉnh phổi`, `Thùy trên`, `Thùy giữa / rốn phổi`, `Thùy dưới`, `Góc sườn hoành` hai bên).
- **Ma trận đồng xuất hiện & Báo cáo (`Backend/post_processing.py`, `Backend/report_generator.py`)**: Ma trận tương quan Pearson `15×15` xây dựng từ `107,880` ảnh tập Train kết hợp bộ mẫu khuyến nghị lâm sàng tiếng Việt, xuất PDF A4 qua [`Backend/ai_service/report_pdf.py`](Backend/ai_service/report_pdf.py).
- **CBIR Vector Search (`Backend/cbir.py`, `Backend/ai_service/reference_store.py`)**: FAISS `IndexFlatIP(D)` tự động đồng bộ chiều đặc trưng với mô hình đang nạp (`1536` chiều cho `Large`, `1024` chiều cho `Base`) và chuẩn hóa L2 tại thời điểm đánh chỉ mục/truy vấn. `ReferenceStore` bọc khóa liên tiến trình (`writer.lock`) cùng cơ chế xuất bản nguyên tử theo thế hệ (`Backend/data/reference-generations/`) có dự phòng khôi phục khi sự cố ghi đĩa.

---

## 🎓 Quy Trình Huấn Luyện & Đóng Gói

### Dữ Liệu Phân Chia Chuẩn Hóa (`Dataset/*.csv`)

Tổng hợp từ 2 nguồn công khai quốc tế và Việt Nam (`NIH ChestX-ray14` và `VinDr-CXR`), gồm `166,226` bản ghi nhãn/bbox cho **`126,884` ảnh X-quang duy nhất** và `22,279` khung ground-truth (GT BBox từ VinDr-CXR):

| Tập chia | Tổng ảnh duy nhất | Ảnh NIH | Ảnh VinDr-CXR | Tổng dòng CSV |
|:---|---:|---:|---:|---:|
| `train_list.csv` | `107,880` | `95,332` | `12,548` | `141,279` |
| `val_list.csv` | `6,577` | `5,838` | `739` | `8,506` |
| `test_list.csv` | `12,427` | `10,950` | `1,477` | `16,441` |

*(Ngoài bộ `test_list.csv` 12,427 ảnh chuẩn, mô hình còn được kiểm định độc lập trên toàn bộ tập công bố chính thức `NIH test_list.txt` gồm **`22,433` ảnh** và tập con tách ly hoàn toàn giao thoa bệnh nhân `NIH Strictly Unseen` gồm **`2,275` ảnh**. Nguồn phân tích phân phối: [`Results/Comparison/dataset_balance_audit.csv`](Results/Comparison/dataset_balance_audit.csv)).*

![Phân phối mất cân bằng lớp và mật độ GT Bounding Box](Results/Comparison/dataset_imbalance_and_bboxes.png)

### Kiến Trúc Huấn Luyện 2 Giai Đoạn & Đóng Gói Kép (`Models/TrainModel.py`, `Models/checkpoint_utils.py`)

- **Tiền xử lý & Augmentation (`Models/read_data.py`)**: Giải mã thô theo nhu cầu/RAM bytes cache, hợp nhất đa bác sĩ đọc phim VinDr-CXR bằng phép hội (`OR`), áp dụng biến đổi hình học đồng bộ trên tensor 18 kênh (`3 kênh ảnh RGB + 15 kênh mặt nạ bệnh`).
- **Giai đoạn 1 — Khởi động định vị (`Stage 1`, Epoch `1–3`)**: Huấn luyện trên tập VinDr-CXR Train (`12,548` ảnh có BBox), hàm `Dice + Focal Tversky Loss` chỉ tính trên các kênh có GT qua `valid_mask`, kèm Linear Warm-up (`3` epoch). Chuyển Stage 2 khi `Dice Loss < 0.65` và `Val AUROC > 0.68` trong 2 epoch liên tiếp (thực tế đạt ngay ở cuối Epoch 3).
- **Giai đoạn 2 — Đồng huấn luyện Hybrid tỉ lệ 1:3 (`Stage 2`, Epoch `4–15`)**: Sử dụng `HybridBatchSampler` (25% VinDr-CXR / 75% NIH trong mỗi batch), độ chính xác hỗn hợp `bfloat16` trên GPU máy chủ Blackwell RTX PRO 6000 (`94.97 GB` VRAM), đồng bộ `MixUp` ảnh–mặt nạ (`mixup_alpha = 0.15`, tắt ở 2 epoch cooldown `14–15`), `ModelEMA` suy giảm động (`decay = 0.9997`, warmup khởi đầu), và tối ưu `CosineAnnealingLR`.
- **Hàm mất mát đa mục tiêu 5 thành phần**:
  1. `AsymmetricLossOptimized` (`γ_neg=4, γ_pos=0, clip=0.05`; riêng `No Finding` đặt `γ_neg=1.0, clip=0.0`; kèm `pos_weights ∈ [1.0, 2.5]`).
  2. Multi-Channel Focal Tversky Dice (`0.4 × Dice + 0.6 × FocalTversky`, `α=0.3, β=0.7, γ=0.75`).
  3. `AttentionSparsityLoss`: Phạt L1 kênh âm + **Class-Conditional Hinge Area** (`relu(mean - 0.30)`) + **MIL Spatial Peak** (`relu(0.65 - peak)`) trên kênh dương + Binary Entropy.
  4. `UncertaintyWeighting` (`log_vars ∈ [-4.0, 4.0]`) cân bằng tự động hai nhánh `[ASL, Dice]`.
  5. `No Finding Consistency` (`0.1 × mean(P_no_finding × P_max_disease)`).
- **Cơ chế đóng gói kép `Full / Deploy` (`build_deploy_checkpoint`)**: Lưu đồng thời bản đầy đủ (`_full.pth`, giữ optimizer/EMA/history để tiếp tục train) và bản triển khai tối giản (`_deploy.pth`, rút gọn `75%` dung lượng, chỉ giữ trọng số FP32 sạch + 15 ngưỡng tối ưu `optimal_thresholds` và `f1_optimal_thresholds`, nạp an toàn bằng `weights_only=True`). Cả hai mô hình `Base` và `Large` đều đạt đỉnh `Val AUROC` ở **Stage 2 Epoch 9** (`0.8674` với Base và `0.8642` với Large).

<table>
  <thead>
    <tr>
      <th width="50%">Đường cong huấn luyện Hybrid Large (15 epochs)</th>
      <th width="50%">Đường cong huấn luyện Hybrid Base (15 epochs)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img src="Results/Training/training_curves_large.png" alt="Training Curves Large" width="100%" /><br/><sub>Peak Val AUROC-15 = <code>0.8642</code> (Epoch 9, Stage 2)</sub></td>
      <td align="center"><img src="Results/Training/training_curves_base.png" alt="Training Curves Base" width="100%" /><br/><sub>Peak Val AUROC-15 = <code>0.8674</code> (Epoch 9, Stage 2)</sub></td>
    </tr>
  </tbody>
</table>

### Bộ Định Vị Tổn Thương `YOLO11m` (`Trainedmodel/yolov11m.pt`)

- Checkpoint `Trainedmodel/yolov11m.pt` (`153.83 MiB` / `161.30 MB`, `20,063,802` tham số) được huấn luyện `45` epoch (`Ultralytics 8.4.120`) cho **14 lớp VinDr-CXR** ở độ phân giải `imgsz=1024`, vận hành độc lập theo kiến trúc song song với bộ phân loại `HybridCNNViTModel`.

---

## 💻 Ngăn Xếp Công Nghệ Thực Tế

| Lớp hệ thống | Công nghệ & Phiên bản (`package.json` / `requirements*.txt`) | Vai trò |
|:---|:---|:---|
| **AI Core** | `PyTorch >= 2.0`, `torchvision >= 0.15`, `timm >= 0.9`, `ultralytics >= 8.0` | Huấn luyện & suy luận `HybridCNNViTModel` (`Base`/`Large`) + `YOLO11m` |
| **Xử lý ảnh & Tìm kiếm** | `OpenCV >= 4.8`, `Pillow >= 10.0`, `pydicom == 3.0.1`, `faiss-cpu >= 1.7.4`, `open-clip-torch >= 2.24` | Phân vùng phổi, giải mã DICOM an toàn, kiểm định CLIP, FAISS CBIR `1024D`/`1536D` |
| **Khoa học dữ liệu** | `NumPy >= 1.24`, `Pandas >= 2.0`, `scikit-learn >= 1.3`, `matplotlib >= 3.7`, `seaborn >= 0.12` | Tính AUROC, PR-AUC, Bootstrap CI 1.000 mẫu, ECE/Brier, Pointing Game |
| **AI Service API** | `FastAPI >= 0.100`, `Uvicorn >= 0.22`, `python-multipart >= 0.0.6`, `python-dotenv >= 1.0`, `reportlab >= 4.4,<5` | Phục vụ `/v3/predict`, `/v3/reference-cases`, `/health`, xuất PDF tiếng Việt |
| **API Gateway** | `Node.js`, `Express ^5.1.0`, `TypeScript ^5.9.3`, `Mongoose ^9.1.5`, `ioredis ^5.10.1`, `Socket.IO ^4.8.3` | Xác thực JWT/RBAC, quản lý bệnh nhân/ca chụp, MongoDB, thông báo thực, Swagger `/docs` |
| **Frontend Web UI** | `React ^19.2.6`, `TypeScript ~6.0.2`, `Vite ^8.0.12`, `Ant Design ^6.4.3`, `Tailwind CSS ^3.4.1`, `Redux Toolkit ^2.12.0` | Giao diện web y khoa, trình xem `XrayViewer` đa chế độ, Export CSV/PDF, `/legacy.html` |

---

## 📂 Cấu Trúc Thư Mục Dự Án

```text
CheXNet/
├── main.py                          # CLI train / resume / evaluate 4-view TTA + Bootstrap 95% CI
├── predict_single.py                # Suy luận CLI 1 ảnh + Attention heatmap (tự nạp ngưỡng từ checkpoint)
├── run_predict.py                   # Demo CLI Hybrid Large + YOLO11m trên Results/EX/
├── compare_models.py                # Đo kiểm phần cứng Base vs Large & biểu đồ diagnostics
├── start-web.ps1                    # Khởi chạy đồng bộ AI Service (:8000) + Gateway (:3006) + Frontend (:5173)
├── requirements.txt                 # Phụ thuộc Python cho AI Core & đánh giá
│
├── Models/                          # HybridCNNViTModel, HybridTrainer, DatasetGenerator, checkpoint_utils
├── Dataset/                         # train_list.csv (107,880), val_list.csv (6,577), test_list.csv (12,427)
├── Notebooks/                       # Notebook huấn luyện Colab & kiểm thử YOLO11m
├── docs/                            # Hồ sơ nghiệm thu đề tài KH&CN Sinh viên S2026-07-45 & tài liệu kỹ thuật
│
├── Trainedmodel/                    # Tải trọng số từ Hugging Face (ngoài Git theo .gitignore)
│   ├── hybrid_large.pth             # Checkpoint mặc định Web & CLI (1,064.89 MiB / 1.12 GB, Ep 9)
│   ├── hybrid_base.pth              # Checkpoint nhẹ triển khai / Ensemble (477.98 MiB / 0.50 GB, Ep 9)
│   └── yolov11m.pt                  # Bộ định vị YOLO11m 14 lớp VinDr-CXR (153.83 MiB / 161.30 MB, Ep 45)
│
├── Backend/
│   ├── main.py                      # FastAPI core: /predict, Grad-CAM & Attention fallback, CBIR
│   ├── yolo_detector.py             # YOLODetector, ánh xạ VINDR_TO_CHEXNET, Cascade filter
│   ├── lung_segmentation.py         # Phân vùng phổi CLAHE + Otsu & định vị 6 vùng giải phẫu
│   ├── post_processing.py           # cam_to_bboxes, ma trận tương quan 15×15
│   ├── report_generator.py          # Sinh báo cáo lâm sàng tiếng Việt theo quy tắc RSNA/ACR
│   ├── cbir.py                      # FAISS IndexFlatIP (hỗ trợ động 1024D Base & 1536D Large)
│   ├── ai_service/                  # Wrapper Web: /v3/predict, /health, DICOM, CLIP ViT-B-32, PDF, Trace, ReferenceStore
│   ├── src/                         # Express 5 TypeScript Gateway (auth, users, patients, scans, diagnoses, research, system)
│   └── tests/                       # Bộ kiểm thử Python unittest & Node integration
│
├── Frontend/
│   ├── index.html & legacy.html     # Ứng dụng chính (/) và công cụ nghiên cứu (/legacy.html)
│   ├── src/                         # React 19 + AntD 6 + RTK Query + XrayViewer + HybridAnalysisPanel
│   └── tests/yoloBoxes.test.cjs     # Kiểm thử kiểm định tọa độ khung bounding box
│
└── Results/
    ├── Training/                    # Đường cong huấn luyện & nhật ký chỉ số Base / Large (15 epochs)
    ├── Comparison/                  # Đối chiếu toàn diện Base vs Large vs Ensemble trên 5 tập kiểm thử
    ├── Hybrid/                      # Biểu đồ ROC, PR-AUC, Confusion Matrix trên Hybrid_Test_Full (N=12,427)
    ├── NIH/                         # Biểu đồ trên NIH Official Test (N=22,433) & Strictly_Unseen (N=2,275)
    └── EX/                          # Ảnh mẫu Cardiomegally.png và đầu ra kết xuất từ Hybrid Large + YOLO11m
```

---

## 📊 Số Liệu Phần Cứng, Checkpoint & Đánh Giá Thực Nghiệm

### 1. Thông Số Phần Cứng `Base` vs `Large` ([`Results/Comparison/base_vs_large_hardware.csv`](Results/Comparison/base_vs_large_hardware.csv))

Đo kiểm thực nghiệm bằng [`compare_models.py`](compare_models.py) ở độ phân giải `384×384` (FP16 Tensor Core cho suy luận, ghi nhận đỉnh VRAM cấp phát qua `torch.cuda.max_memory_allocated()`):

| Mô hình | Tổng tham số | Latency (`BS=1`) | Throughput (`BS=1`) | Peak VRAM (`BS=1`) | Peak VRAM (`BS=4`) | Latency / Throughput (`BS=4`) |
|:---|---:|---:|---:|---:|---:|---:|
| **Hybrid Base (`384px`)** | `125,263,967` | `7.82 ms/ảnh` | `127.90 img/s` | `786.2 MB` | `846.0 MB` | `2.51 ms/ảnh` (`397.81 img/s`) |
| **Hybrid Large (`384px`)** | `279,118,207` | `7.86 ms/ảnh` | `127.16 img/s` | `1,718.4 MB` | `1,786.0 MB` | `3.77 ms/ảnh` (`265.10 img/s`) |

*(Trên GPU laptop NVIDIA GeForce RTX 3050 khi khởi chạy thực tế toàn stack suy luận đồng thời bằng `run_predict.py`, bộ đôi `hybrid_large.pth` + `yolov11m.pt` chiếm tổng cộng **`1.21 GB` VRAM** GPU tại trạng thái nạp tĩnh: `1.12 GB` cho Hybrid Large và `0.09 GB` cho YOLO11m.)*

![So sánh thông số phần cứng và hiệu năng suy luận Base vs Large](Results/Comparison/base_vs_large_benchmark.png)

### 2. Bộ Trọng Số Chính Thức Trên Hugging Face ([`lecuong25/CheXNet-Hybrid-CXR`](https://huggingface.co/lecuong25/CheXNet-Hybrid-CXR))

Toàn bộ trọng số mô hình đã được rút gọn bản triển khai (`-75%` dung lượng so với checkpoint huấn luyện đầy đủ), kiểm định `weights_only=True` và công bố tại **[huggingface.co/lecuong25/CheXNet-Hybrid-CXR](https://huggingface.co/lecuong25/CheXNet-Hybrid-CXR)**:

| Tệp trọng số | Dung lượng chính xác | Vai trò mặc định | Chỉ số Validation & Cấu hình | An toàn & Ngưỡng |
|:---|---:|:---|:---|:---|
| [`hybrid_large.pth`](https://huggingface.co/lecuong25/CheXNet-Hybrid-CXR/resolve/main/hybrid_large.pth) | `1,064.89 MiB` (`1,116,622,301 B`) | **Mặc định trên Web & CLI** | Stage 2 Epoch `9`, `best_auroc = 0.8642`, `best_auroc_14 = 0.8660`, `best_prauc = 0.4051` (`384px`, `1536D`) | `weights_only=True`, nhúng sẵn `15` `optimal_thresholds` |
| [`hybrid_base.pth`](https://huggingface.co/lecuong25/CheXNet-Hybrid-CXR/resolve/main/hybrid_base.pth) | `477.98 MiB` (`501,201,245 B`) | Dự phòng nhẹ & cấu thành `Ensemble` | Stage 2 Epoch `9`, `best_auroc = 0.8674`, `best_auroc_14 = 0.8695`, `best_prauc = 0.4134` (`384px`, `1024D`) | `weights_only=True`, nhúng sẵn `15` `optimal_thresholds` |
| [`yolov11m.pt`](https://huggingface.co/lecuong25/CheXNet-Hybrid-CXR/resolve/main/yolov11m.pt) | `153.83 MiB` (`161,304,748 B`) | Bộ định vị bounding box trên Web & `run_predict.py` | Ultralytics `8.4.120`, Epoch `45`, `20.1M` params (`14` lớp VinDr-CXR, `imgsz=1024`) | Chạy song song cùng Cascade `P_cls × Conf_YOLO` |

### 3. Kết Quả Đánh Giá Chẩn Đoán & Định Vị Đa Tập Dữ Liệu (`4-view TTA`, `Bootstrap N=1,000`)

#### 3.1. Tổng Hợp Hiệu Năng Trên 5 Tập Kiểm Thử Độc Lập

Số liệu chuẩn hóa từ [`Results/Comparison/master_cross_dataset_comparison.csv`](Results/Comparison/master_cross_dataset_comparison.csv), [`Results/Hybrid/test_source_breakdown_large.csv`](Results/Hybrid/test_source_breakdown_large.csv) và [`Results/Hybrid/test_source_breakdown_base.csv`](Results/Hybrid/test_source_breakdown_base.csv):

| Tập kiểm thử | Số ảnh | Hệ thống | Mean AUROC-15 (CI95%) | Mean AUROC-14 | Mean PR-AUC-15 | F1@ValThr | LRAP | Định vị (`Pointing` / `SoftDice`) |
|:---|---:|:---|---:|---:|---:|---:|---:|---:|
| **`Hybrid_Test_Full`** *(Unseen)* | `12,427` | `ENS[base+large]` | **`0.8829`** `[0.8788, 0.8875]` | **`0.8861`** | **`0.4243`** | **`0.3116`** | `0.7187` | — |
| `Hybrid_Test_Full` *(Unseen)* | `12,427` | `Hybrid Base` | `0.8805` `[0.8757, 0.8852]` | `0.8836` | `0.4223` | `0.3094` | **`0.7197`** | `33.33%` / **`0.4868`** |
| `Hybrid_Test_Full` *(Unseen)* | `12,427` | `Hybrid Large` | `0.8800` `[0.8754, 0.8849]` | `0.8832` | `0.4150` | `0.3066` | `0.7131` | **`54.55%`** / `0.4626` |
| `Hybrid_Test_NIH_Unseen` | `10,950` | `ENS[base+large]` | **`0.8597`** | `0.8640` | `0.3374` | — | — | — |
| **`Hybrid_Test_VinDr_Unseen`** | `1,477` | `ENS[base+large]` | **`0.9735`** | **`0.9716`** | **`0.7466`** | — | — | — |
| `Hybrid_Test_VinDr_Unseen` | `1,477` | `Hybrid Base / Large` | `0.9722` / `0.9722` | `0.9702` / `0.9703` | `0.7372` / `0.7399` | `0.4434` / `0.4501` | `0.9570` / **`0.9574`** | Dice `0.4868` / Point **`54.55%`** |
| **`NIH_Official_All`** *(`test_list.txt`)* | `22,433` | `ENS[base+large]` | **`0.8849`** `[0.8818, 0.8883]` | **`0.8892`** | **`0.4163`** | — | `0.7076` | — |
| `NIH_Official_All` *(`test_list.txt`)* | `22,433` | `Hybrid Base / Large` | `0.8839` / `0.8814` | `0.8880` / `0.8856` | `0.4149` / `0.4049` | `0.3005` / `0.2962` | **`0.7097`** / `0.7012` | — |
| **`NIH_Official_Strictly_Unseen`** | `2,275` | `ENS[base+large]` | **`0.8616`** `[0.8502, 0.8720]` | **`0.8659`** | `0.3598` | — | `0.6762` | — |
| `NIH_Official_Strictly_Unseen` | `2,275` | `Hybrid Base / Large` | `0.8611` / `0.8580` | `0.8653` / `0.8621` | **`0.3642`** / `0.3463` | **`0.2851`** / `0.2798` | **`0.6795`** / `0.6678` | — |

*(Kiểm định Paired Bootstrap `1,000` lần cho thấy `ENS[base+large]` cải thiện có ý nghĩa thống kê rất cao so với mô hình đơn tốt nhất trên cả `Hybrid_Test_Full` với `Δ = +0.00238, p = 0.003` và `NIH_Official_All` với `Δ = +0.00107, p < 0.001`; trong khi `Hybrid Large` vượt trội rõ rệt về khả năng định vị điểm tổn thương **Pointing Game = `54.55%` (`18/33`)** so với `33.33%` của `Base`.)*

![So sánh hiệu năng đa tập kiểm thử Master Cross-Dataset Comparison](Results/Comparison/master_cross_dataset_comparison.png)

#### 3.2. Phân Tích Chẩn Đoán Chi Tiết 15 Nhãn Bệnh (`Hybrid_Test_Full`, `N = 12,427`)

Bảng đối chiếu toàn bộ 15 lớp từ [`Results/Comparison/test_per_class_auroc_all_systems.csv`](Results/Comparison/test_per_class_auroc_all_systems.csv), [`Results/Hybrid/test_per_class_metrics_large.csv`](Results/Hybrid/test_per_class_metrics_large.csv) và [`Results/Hybrid/test_per_class_metrics_base.csv`](Results/Hybrid/test_per_class_metrics_base.csv):

| Nhãn bệnh | `Large` AUROC | `Base` AUROC | `ENS` AUROC | `Large` PR-AUC | `ENS` PR-AUC | `Large` Val_Thr | `Large` Sens / Spec | `Large` F1@ValThr |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `No Finding` | `0.8353` | `0.8373` | **`0.8376`** | `0.8721` | **`0.8741`** | `0.5616` | `78.1% / 74.7%` | `0.7902` |
| `Atelectasis` | `0.8575` | `0.8556` | **`0.8584`** | `0.4353` | **`0.4379`** | `0.6183` | `77.1% / 77.3%` | `0.3827` |
| `Cardiomegaly` | `0.9454` | `0.9417` | **`0.9466`** | `0.6517` | **`0.6530`** | `0.5674` | `83.0% / 91.2%` | `0.4232` |
| `Effusion` | `0.9064` | `0.9059` | **`0.9076`** | `0.5944` | **`0.5972`** | `0.6545` | `80.7% / 84.6%` | `0.5279` |
| `Infiltration` | `0.7457` | **`0.7488`** | `0.7487` | `0.3678` | **`0.3682`** | `0.6851` | `55.1% / 78.6%` | `0.4093` |
| `Mass` | `0.8975` | `0.8987` | **`0.9006`** | `0.4180` | **`0.4285`** | `0.5342` | `81.9% / 80.3%` | `0.2832` |
| `Nodule` | `0.8553` | `0.8541` | **`0.8578`** | `0.3683` | **`0.3766`** | `0.5761` | `72.8% / 82.1%` | `0.3028` |
| `Pneumonia` | **`0.7987`** | `0.7917` | `0.7982` | `0.0399` | **`0.0407`** | `0.5094` | `51.1% / 85.5%` | `0.0723` |
| `Pneumothorax` | `0.8884` | **`0.8924`** | `0.8920` | `0.3319` | `0.3438` | `0.5306` | `82.9% / 82.1%` | `0.2840` |
| `Consolidation` | `0.8598` | `0.8573` | **`0.8606`** | `0.2390` | **`0.2409`** | `0.5653` | `79.4% / 77.8%` | `0.2184` |
| `Edema` | `0.9167` | `0.9148` | **`0.9172`** | **`0.1892`** | `0.1813` | `0.5074` | `85.8% / 82.7%` | `0.1445` |
| `Emphysema` | `0.9563` | `0.9538` | **`0.9567`** | `0.3905` | **`0.3944`** | `0.4453` | `90.7% / 86.1%` | `0.1927` |
| `Fibrosis` | `0.8969` | `0.9022` | **`0.9024`** | `0.5266` | **`0.5384`** | `0.4650` | `83.6% / 80.3%` | `0.2066` |
| `Pleural_Thickening` | `0.8760` | **`0.8810`** | `0.8807` | `0.4303` | `0.4428` | `0.5373` | `80.9% / 80.6%` | `0.2613` |
| `Hernia` | `0.9641` | `0.9719` | **`0.9778`** | `0.3697` | `0.4463` | `0.3723` | `80.6% / 96.4%` | `0.1000` |

<table>
  <thead>
    <tr>
      <th width="50%">So sánh trực tiếp AUROC 15 lớp (`Base` vs `Large` vs `Ensemble`)</th>
      <th width="50%">Tương quan AUROC theo tỉ lệ mất cân bằng &amp; chuẩn trọng số</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img src="Results/Comparison/head_to_head_auroc_comparison.png" alt="Head to Head AUROC Comparison" width="100%" /><br/><sub>Đối chiếu AUROC 15 nhãn trên <code>Hybrid_Test_Full (N=12,427)</code></sub></td>
      <td align="center"><img src="Results/Comparison/large_auroc_vs_imbalance.png" alt="Large AUROC vs Imbalance" width="100%" /><br/><sub><code>Hybrid Large</code>: Mean AUROC-15 = <code>0.8800</code>; lớp hiếm <code>Hernia</code> đạt <code>0.9641</code></sub></td>
    </tr>
  </tbody>
</table>

#### 3.3. Bộ Biểu Đồ Kiểm Định Toàn Diện (`Hybrid Test` vs `NIH Official Test`)

Toàn bộ biểu đồ chi tiết của `Hybrid Large` trên 3 tập (`Results/Hybrid/`, `Results/NIH/`, `Results/NIH/Strictly_Unseen/`) được lưu đồng bộ trong thư mục `Results/`:

<table>
  <thead>
    <tr>
      <th width="50%">Bộ kiểm thử Hybrid NIH + VinDr-CXR (<code>12,427</code> ảnh — <code>Results/Hybrid/</code>)</th>
      <th width="50%">Bộ kiểm thử NIH Official Test (<code>22,433</code> ảnh — <code>Results/NIH/</code>)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img src="Results/Hybrid/test_roc_curves.png" alt="Hybrid ROC Curves" width="100%" /><br/><sub><b>Đường cong ROC (15 lớp)</b> — Mean AUROC = <code>0.8800</code> (<code>ENS 0.8829</code>)</sub></td>
      <td align="center"><img src="Results/NIH/test_roc_curves.png" alt="NIH ROC Curves" width="100%" /><br/><sub><b>Đường cong ROC (15 lớp)</b> — Mean AUROC = <code>0.8814</code> (<code>ENS 0.8849</code>)</sub></td>
    </tr>
    <tr>
      <td align="center"><img src="Results/Hybrid/test_pr_curves.png" alt="Hybrid PR Curves" width="100%" /><br/><sub><b>Đường cong Precision–Recall</b> — Mean PR-AUC = <code>0.4150</code> (<code>ENS 0.4243</code>)</sub></td>
      <td align="center"><img src="Results/NIH/test_pr_curves.png" alt="NIH PR Curves" width="100%" /><br/><sub><b>Đường cong Precision–Recall</b> — Mean PR-AUC = <code>0.4049</code> (<code>ENS 0.4163</code>)</sub></td>
    </tr>
    <tr>
      <td align="center"><img src="Results/Hybrid/test_auroc.png" alt="Hybrid Per-Class AUROC" width="100%" /><br/><sub><b>AUROC từng lớp</b> trên tập <code>Hybrid_Test_Full</code></sub></td>
      <td align="center"><img src="Results/NIH/test_auroc.png" alt="NIH Per-Class AUROC" width="100%" /><br/><sub><b>AUROC từng lớp</b> trên tập <code>NIH Official Test</code></sub></td>
    </tr>
    <tr>
      <td align="center"><img src="Results/Hybrid/test_per_class_cm.png" alt="Hybrid 15-Class Confusion Matrix" width="100%" /><br/><sub><b>Ma trận nhầm lẫn 15 lớp</b> (dùng <code>Val_Thr</code> nhúng trong checkpoint)</sub></td>
      <td align="center"><img src="Results/NIH/test_per_class_cm.png" alt="NIH 15-Class Confusion Matrix" width="100%" /><br/><sub><b>Ma trận nhầm lẫn 15 lớp</b> trên <code>NIH Official Test</code></sub></td>
    </tr>
  </tbody>
</table>

<details>
<summary><strong>Xem thêm biểu đồ phân tích ngưỡng F1, phân phối xác suất và tập Strictly Unseen (N=2,275)</strong></summary>

<table>
  <thead>
    <tr>
      <th width="50%">Hybrid Test (<code>N=12,427</code>)</th>
      <th width="50%">NIH Strictly Unseen (<code>N=2,275</code>)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img src="Results/Hybrid/cross_dataset_auroc_comparison.png" alt="Cross Dataset AUROC Large" width="100%" /><br/><sub><b>Đối chiếu AUROC 5 tập</b> của mô hình <code>Hybrid Large</code></sub></td>
      <td align="center"><img src="Results/NIH/Strictly_Unseen/test_roc_curves.png" alt="NIH Strictly Unseen ROC" width="100%" /><br/><sub><b>Đường cong ROC (<code>N=2,275</code>)</b> — Large <code>0.8580</code> / Base <code>0.8611</code> / ENS <code>0.8616</code></sub></td>
    </tr>
    <tr>
      <td align="center"><img src="Results/Hybrid/test_threshold_f1.png" alt="Hybrid Threshold F1" width="100%" /><br/><sub><b>Macro-F1 theo ngưỡng quyết định</b> (Hybrid)</sub></td>
      <td align="center"><img src="Results/NIH/Strictly_Unseen/test_per_class_cm.png" alt="NIH Strictly Unseen CM" width="100%" /><br/><sub><b>Ma trận nhầm lẫn 15 lớp</b> trên <code>Strictly Unseen</code></sub></td>
    </tr>
  </tbody>
</table>

</details>

#### 3.4. Ảnh Mẫu Đầu Vào & Minh Họa Kết Quả Thực Tế (`Results/EX/`)

Chuỗi 4 ảnh minh họa dưới đây được kết xuất trực tiếp từ ca bệnh **`Cardiomegaly` kèm tràn dịch màng phổi (`Effusion`)** trên phim [`Results/EX/Cardiomegally.png`](Results/EX/Cardiomegally.png) (`1060 × 960 px`, có máy tạo nhịp tim ở ngực trái) bằng cặp mô hình chính thức `hybrid_large.pth` + `yolov11m.pt`:

<table>
  <tbody>
    <tr>
      <td align="center" width="50%">
        <img src="Results/EX/Cardiomegally.png" alt="Ảnh X-quang gốc Cardiomegaly" width="100%" /><br/>
        <b>1. Ảnh X-quang đầu vào gốc</b> (<code>1060 × 960 px</code>)<br/>
        <sub>Bóng tim giãn rộng kèm máy tạo nhịp tim ở ngực trái.</sub>
      </td>
      <td align="center" width="50%">
        <img src="Results/EX/Cardiomegally_bbox.png" alt="Kết quả BBox CLI" width="100%" /><br/>
        <b>2. Định vị BBox chế độ CLI (<code>run_predict.py</code>)</b><br/>
        <sub>Khoanh vùng <code>Cardiomegaly 57%</code> (CheXNet <code>86.93%</code>, YOLO <code>65.57%</code>) và <code>Effusion 17%</code> (CheXNet <code>85.31%</code>).</sub>
      </td>
    </tr>
    <tr>
      <td align="center" width="50%">
        <img src="Results/EX/Cardiomegally_fusion.png" alt="Display Fusion Attention Overlay" width="100%" /><br/>
        <b>3. Bản đồ nhiệt Display Fusion</b><br/>
        <sub>Bản đồ chú ý nội sinh được hội tụ bên trong khung định vị YOLO box.</sub>
      </td>
      <td align="center" width="50%">
        <img src="Results/EX/Cardiomegally_predict.png" alt="Bố cục 3 khung dự đoán đầy đủ" width="100%" /><br/>
        <b>4. Tổng hợp 3 khung &amp; phổ xác suất 15 bệnh</b><br/>
        <sub>Đối chiếu ảnh gốc, Display Fusion và xác suất 15 nhãn (đậm màu = có YOLO Cascade box).</sub>
      </td>
    </tr>
  </tbody>
</table>

- **Kết quả thực tế khi gửi ca mẫu qua Web AI Service `/v3/predict` (`hybrid_large.pth` + `yolov11m.pt`, RTX 3050 GPU)**:
  - Thời gian xử lý toàn luồng (gồm `CLIP ViT-B-32` X-ray validation đạt `96.9%` + Hybrid inference + YOLO11m + Display Fusion + ReportGen): **`1.362 giây`**.
  - Trả về đầy đủ **`7` nhãn dương tính vượt ngưỡng `Val_Thr` tích hợp sẵn trong checkpoint**: `Cardiomegaly` (`86.93%` ≥ `56.74%`), `Effusion` (`85.31%` ≥ `65.45%`), `Atelectasis` (`73.82%` ≥ `61.83%`), `Infiltration` (`71.54%` ≥ `68.51%`), `Consolidation` (`64.31%` ≥ `56.53%`), `Pleural_Thickening` (`58.96%` ≥ `53.73%`), và `Fibrosis` (`46.56%` ≥ `46.50%` — đứng vị trí thứ 7 vẫn được bảo toàn đầy đủ trong danh sách chẩn đoán và báo cáo PDF).
  - Kết xuất **`7` khung `yolo_detections`** (`2× Cardiomegaly`, `Aortic enlargement`, `Calcification`, `3× Effusion`) cùng **`5` khung `hybrid_boxes`** (`hybrid-attention`) cho 5 bệnh lý còn lại chưa có YOLO box.

---

## 🚀 Hướng Dẫn Cài Đặt, Khởi Chạy & Kiểm Thử

### Bước 1: Chuẩn Bị Môi Trường

Yêu cầu **Python 3.10+**, **Node.js 20+**, **Docker Desktop / MongoDB 7** (tùy chọn GPU NVIDIA + CUDA).

```powershell
# 1. Tạo virtual environment Python (.venv ở thư mục gốc)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Cài đầy đủ thư viện cho AI Core, AI Service và kiểm thử PDF
pip install -r requirements.txt
pip install -r Backend/requirements.txt
pip install -r Backend/ai_service/requirements.txt
pip install -r Backend/tests/requirements.txt

# 3. Cài phụ thuộc và build Backend Gateway (Express TypeScript)
cd Backend
yarn install
yarn build
cd ..

# 4. Cài phụ thuộc Frontend (React 19 + Vite 8)
cd Frontend
yarn install
cd ..
```

### Bước 2: Tải Bộ Trọng Số Từ Hugging Face Vào `Trainedmodel/`

Vì các tệp trọng số nặng không lưu trực tiếp trên GitHub, hãy tải về thư mục `Trainedmodel/` từ **[huggingface.co/lecuong25/CheXNet-Hybrid-CXR](https://huggingface.co/lecuong25/CheXNet-Hybrid-CXR)** bằng 1 trong 2 cách:

```powershell
# Cách 1 — Dùng Hugging Face CLI (khuyên dùng)
pip install -U huggingface_hub
hf download lecuong25/CheXNet-Hybrid-CXR hybrid_large.pth hybrid_base.pth yolov11m.pt --local-dir Trainedmodel

# Cách 2 — Dùng Python một dòng
python -c "from huggingface_hub import snapshot_download; snapshot_download('lecuong25/CheXNet-Hybrid-CXR', local_dir='Trainedmodel', allow_patterns=['hybrid_large.pth','hybrid_base.pth','yolov11m.pt'])"
```

Có thể chỉ định checkpoint cụ thể qua biến `MODEL_PATH` trong `Backend/ai_service/.env` (`Backend/ai_service/.env.example`, mặc định tự nạp `Trainedmodel/hybrid_large.pth`).

### Bước 3: Khởi Động Hạ Tầng & Hệ Thống Web (3 Dịch Vụ)

```powershell
# Khởi động MongoDB & Redis qua Docker Compose
docker compose -f Backend/docker-compose.yml up -d mongodb redis

# Khởi chạy đồng thời AI Service (:8000), API Gateway (:3006) và Frontend (:5173)
.\start-web.ps1
```

Các địa chỉ mặc định sau khi khởi chạy:
- **Giao diện chính**: `http://127.0.0.1:5173/`
- **Công cụ nghiên cứu nâng cao**: `http://127.0.0.1:5173/legacy.html`
- **Swagger API Gateway**: `http://127.0.0.1:3006/docs`
- **AI Service Health**: `http://127.0.0.1:8000/health`

Tài khoản seed mặc định trong `Backend/src/common/migration/seedData.ts`:
- Admin: `admin@chexnet.vn` / `Admin@123456`
- Bác sĩ: `bacsi@chexnet.vn` / `Doctor@123456`

*(Lưu ý: Để sử dụng đầy đủ `/v3/predict`, CLIP X-ray validator, giải mã DICOM và `ReferenceStore`, cần chạy `uvicorn Backend.ai_service.main:app --host 127.0.0.1 --port 8000` hoặc dùng `.\start-web.ps1`.)*

### Bước 4: Chạy CLI Độc Lập (Không Cần Web Stack)

```powershell
# Suy luận hàng loạt trong Results/EX/ bằng hybrid_large.pth + yolov11m.pt
python run_predict.py

# Hoặc suy luận 1 ảnh cụ thể
python run_predict.py Results/EX/Cardiomegally.png

# Suy luận tương tác 15 nhãn (tự động đọc ngưỡng tối ưu trong checkpoint)
python predict_single.py

# Kiểm thử 4-view TTA + Bootstrap 95% CI trên dữ liệu đánh giá
python main.py --mode test --model-size large --tta-views 4 --model-path Trainedmodel/hybrid_large.pth
```

### Bước 5: Chạy Bộ Kiểm Thử (Unit Test & Build Verification)

```powershell
# Unit test Python (kiểm tra contract, v3 checkpoints, ngưỡng, CBIR động 1024/1536, PDF, Grad-CAM)
.\.venv\Scripts\python.exe -m unittest discover -s Backend\tests -v

# Unit test bounding box & build Backend + Frontend
node --test Frontend\tests\yoloBoxes.test.cjs
cd Backend; npx tsc; npx tscpaths -p tsconfig.json -s ./src -o ./dist; cd ..
cd Frontend; npx tsc -b; npx vite build; cd ..

# Integration & E2E API thật (yêu cầu MongoDB + AI Service đang chạy)
node --test Backend\tests\upload-consistency.test.cjs Backend\tests\upload-api.test.cjs
```

---

## 📚 Danh Mục Bệnh Lý Nhận Diện

Mô hình phân loại **14 nhãn bệnh lý/dấu hiệu và 1 nhãn `No Finding`**. Bảng dưới đây giữ đúng thứ tự kênh đầu ra (`0..14`) của mã huấn luyện, AI Service và Frontend; tên tiếng Việt được dùng thống nhất trên giao diện web và PDF báo cáo.

| STT | Tên tiếng Anh | Tên tiếng Việt | Mức độ lâm sàng |
|:---:|:---|:---|:---:|
| 0 | **No Finding** | Không phát hiện bất thường | Bình thường |
| 1 | **Atelectasis** | Xẹp phổi | Trung bình |
| 2 | **Cardiomegaly** | Phì đại bóng tim (Tim to) | Nguy cơ cao |
| 3 | **Effusion** | Tràn dịch màng phổi | Nguy cơ cao |
| 4 | **Infiltration** | Thâm nhiễm nhu mô phổi | Trung bình |
| 5 | **Mass** | Khối u phổi (> 3cm) | Cần sinh thiết |
| 6 | **Nodule** | Nốt mờ phổi (≤ 3cm) | Cần theo dõi |
| 7 | **Pneumonia** | Viêm phổi | Khẩn cấp |
| 8 | **Pneumothorax** | Tràn khí màng phổi | Cấp cứu tối khẩn |
| 9 | **Consolidation** | Đông đặc phế nang | Nguy cơ cao |
| 10 | **Edema** | Phù phổi cấp | Nguy cơ cao |
| 11 | **Emphysema** | Khí phế thũng | Bệnh mạn tính |
| 12 | **Fibrosis** | Xơ hóa phổi | Bệnh mạn tính |
| 13 | **Pleural Thickening** | Dày màng phổi | Theo dõi |
| 14 | **Hernia** | Thoát vị hoành | Hiếm gặp |

> **Lưu ý về khóa kỹ thuật và mô tả nhãn:**
> - Nhãn hiển thị `"Pleural Thickening"` ánh xạ trực tiếp khóa kỹ thuật `Pleural_Thickening` trong mô hình và JSON API.
> - Phần mô tả kích thước trong `"Khối u phổi (> 3cm)"` và `"Nốt mờ phổi (≤ 3cm)"` là định nghĩa phân loại chuẩn của bộ nhãn Mass/Nodule, **không** phải kết quả đo đạc kích thước tổn thương từ ảnh chụp.

---

## ⚖️ Tuyên Bố Miễn Trừ Trách Nhiệm Y Tế

*CheXNet Hybrid AI là hệ thống nghiên cứu học thuật hỗ trợ ra quyết định lâm sàng (CADx). Toàn bộ xác suất phân loại, bản đồ chú ý, khung định vị YOLO/Hybrid và báo cáo sinh tự động chỉ có giá trị tham khảo cho bác sĩ chuyên khoa; hệ thống không thay thế chẩn đoán xác định và chỉ định điều trị y khoa chính thức.*
