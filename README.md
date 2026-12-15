# Model Image Generator

### Nghiên cứu thực nghiệm về chất lượng và hiệu quả tính toán của VAE, DCGAN và DDPM

Repository cung cấp mã nguồn huấn luyện, sinh ảnh và đánh giá ba họ mô hình sinh ảnh trên **Fashion-MNIST, CIFAR-10 và CelebA**. Thiết kế thực nghiệm tập trung vào khả năng tái lập và sự đánh đổi giữa **chất lượng ảnh, độ đa dạng và chi phí tính toán**, thay vì chỉ so sánh một chỉ số chất lượng riêng lẻ.



## Mục lục

- [1. Tổng quan nghiên cứu](#1-tổng-quan-nghiên-cứu)
- [2. Mô hình và giao thức thực nghiệm](#2-mô-hình-và-giao-thức-thực-nghiệm)
- [3. Cấu trúc repository](#3-cấu-trúc-repository)
- [4. Môi trường và cài đặt](#4-môi-trường-và-cài-đặt)
- [5. Chuẩn bị dữ liệu](#5-chuẩn-bị-dữ-liệu)
- [6. Hướng dẫn chạy](#6-hướng-dẫn-chạy)
- [7. Đánh giá và tổng hợp kết quả](#7-đánh-giá-và-tổng-hợp-kết-quả)
- [8. Tái lập thực nghiệm và giới hạn](#8-tái-lập-thực-nghiệm-và-giới-hạn)
- [9. Tài liệu tham khảo](#9-tài-liệu-tham-khảo)

## 1. Tổng quan nghiên cứu

### Bối cảnh

Các mô hình sinh ảnh tiếp cận bài toán học phân phối dữ liệu theo những cơ chế khác nhau: tối ưu suy luận biến phân, học đối kháng và khử nhiễu lặp. Khác biệt này ảnh hưởng đến khả năng tái tạo chi tiết, mức độ bao phủ phân phối dữ liệu, độ ổn định huấn luyện và tốc độ suy luận.

### Mục tiêu

Nghiên cứu xây dựng một quy trình so sánh thống nhất nhằm trả lời:

1. VAE, DCGAN và DDPM khác nhau như thế nào về chất lượng và độ đa dạng ảnh sinh?
2. Chất lượng đạt được phải đánh đổi bao nhiêu về thời gian huấn luyện, tốc độ sinh ảnh và tài nguyên bộ nhớ?
3. Siêu tham số và số bước lấy mẫu ảnh hưởng như thế nào đến hiệu quả của từng mô hình?

Các thành phần chính của repository gồm pipeline dữ liệu dùng chung, cấu hình YAML theo mô hình và bộ dữ liệu, giao diện sinh ảnh thống nhất, công cụ đánh giá định lượng, và công cụ xuất bảng/biểu đồ phục vụ báo cáo.

## 2. Mô hình và giao thức thực nghiệm

### 2.1. Các mô hình

| Mô hình | Nguyên lý | Thành phần huấn luyện | Thành phần sinh ảnh |
|---|---|---|---|
| **VAE** | Học biểu diễn ẩn bằng mất mát tái tạo và điều chuẩn KL | Encoder, Decoder | Decoder |
| **DCGAN** | Học đối kháng giữa mạng sinh và mạng phân biệt tích chập | Generator, Discriminator | Generator |
| **DDPM** | Học dự đoán nhiễu bằng U-Net có điều kiện thời gian | U-Net; duy trì trọng số EMA | U-Net với sampler DDIM hoặc DDPM |

- **VAE:** có cấu hình thay đổi hệ số KL (`beta`) và mất mát tái tạo MSE/L1.
- **DCGAN:** có cấu hình khảo sát learning rate, kích thước latent và label smoothing.
- **DDPM:** cấu hình `base.yaml` là **baseline**, không phải kết quả của một tìm kiếm siêu tham số đầy đủ. Cấu hình hiện tại sử dụng 1.000 bước khuếch tán; dòng đánh giá chính dùng DDIM 100 bước, dòng phụ so sánh dùng DDPM 500 bước.

Các ví dụ bên dưới sử dụng sinh ảnh **không điều kiện**. Việc dataloader trả về nhãn lớp hoặc thuộc tính CelebA không đồng nghĩa mô hình đã sử dụng nhãn để điều khiển ảnh sinh.

### 2.2. Dữ liệu và tiền xử lý

| Bộ dữ liệu | Kích thước đầu vào | Train | Validation | Test |
|---|---|---:|---:|---:|
| Fashion-MNIST | 32 × 32 × 1 | 50.000 | 10.000 | 10.000 |
| CIFAR-10 | 32 × 32 × 3 | 45.000 | 5.000 | 10.000 |
| CelebA | 64 × 64 × 3 | 162.770 | 19.867 | 19.962 |

- Fashion-MNIST được đưa từ 28 × 28 lên 32 × 32 theo cấu hình; CelebA được center-crop 140 × 140 trước khi resize.
- Ảnh đầu vào được chuẩn hóa về `[-1, 1]`; giao diện sinh ảnh trả về tensor trong `[0, 1]`.
- Random horizontal flip chỉ áp dụng cho tập train theo YAML. Ảnh tham chiếu đánh giá được xuất **không augmentation**, kể cả từ tập train.
- Fashion-MNIST và CIFAR-10 dùng split cố định với seed `42`; CelebA cần metadata phân vùng chính thức để giữ đúng split chuẩn.

### 2.3. Nguyên tắc đánh giá

| Nhóm | Chỉ số / phương pháp | Mục đích |
|---|---|---|
| Chất lượng phân phối | FID, KID | Đo khác biệt giữa phân phối đặc trưng ảnh thật và ảnh sinh |
| Bao phủ và độ trung thực | Precision, Recall, Density, Coverage (PRDC) | Phân tích chất lượng và mức độ bao phủ dữ liệu |
| Đa dạng cảm nhận | LPIPS diversity | So sánh khác biệt giữa các cặp ảnh sinh và mức tham chiếu ảnh thật |
| Hiệu quả suy luận | Latency, throughput, peak GPU memory | Đo chi phí sinh ảnh trên phần cứng cụ thể |
| Chi phí mô hình | Số tham số, MACs/FLOPs, dung lượng checkpoint, thời gian train | Phân tích đánh đổi chất lượng–tài nguyên |
| Phân tích định tính | Ảnh mẫu, nội suy, nearest-neighbor | Quan sát tính liên tục và dấu hiệu học thuộc |

Giao thức chất lượng được khai báo tại [`configs/eval/fid.yaml`](configs/eval/fid.yaml):

- **Tuning:** 5.000 ảnh sinh, đánh giá KID trên validation.
- **Đánh giá chính:** 50.000 ảnh sinh PNG với seed `42`; FID/KID sử dụng `clean-fid==0.1.35`.
- **FID test:** chia 50.000 ảnh sinh thành 5 nhóm, mỗi nhóm 10.000 ảnh, báo cáo trung bình và độ lệch chuẩn.
- **PRDC:** 10.000 ảnh với `k = 5`. **LPIPS:** 2.000 cặp ảnh với backbone AlexNet.
- **So sánh sampler DDPM:** dùng giao thức phụ 10.000 ảnh; không trộn với dòng chính 50.000 ảnh.
- **Fashion-MNIST:** có thêm FID trên đặc trưng CNN chuyên biệt khi checkpoint bộ trích đặc trưng đã được chuẩn bị.

## 3. Cấu trúc repository

```text
.
├── configs/
│   ├── datasets_config/       # Đường dẫn dữ liệu, split, tiền xử lý
│   ├── vae/                  # Cấu hình VAE theo bộ dữ liệu
│   ├── dcgan/                # Cấu hình DCGAN và các biến thể
│   ├── ddpm/                 # Selected baseline DDPM
│   └── eval/                 # Giao thức chất lượng và benchmark tốc độ
├── datasets/
│   ├── preprocessing/        # Dataset loader và pipeline biến đổi ảnh
│   └── splits/               # Metadata phân chia dữ liệu
├── src/
│   ├── interface.py          # GenerativeModel và Trainer dùng chung
│   ├── fashion_mnist_cnn.py  # Bộ trích đặc trưng riêng Fashion-MNIST
│   └── models/               # vae/, gan/, ddpm/, mô hình giả kiểm thử
├── scripts/                  # Train, sampling, nội suy, xuất ảnh, tổng hợp
├── evaluation/               # FID/KID, PRDC, LPIPS, speed, FLOPs, calibration
├── notebooks/                # Notebook thực nghiệm và nghiên cứu nội suy
├── outputs/                  # Khung thư mục đầu ra (đồng bộ bố cục Drive; không commit artifact chạy)
│   ├── cache/fid/            # Cache đặc trưng đánh giá
│   ├── checkpoints/          # DCGAN/, ddpm/, VAE/ và fashion_mnist_cnn.pt dùng chung
│   ├── figures/              # DCGAN/, ddpm/, VAE/ (lưới ảnh, nội suy, nearest-neighbor)
│   ├── manifests/sampling/   # Manifest sampling và speed spec
│   ├── metrics/              # DCGAN/, ddpm/, VAE/ và summary/
│   ├── reference/            # PNG ảnh thật tham chiếu
│   └── samples/              # PNG ảnh sinh
├── requirements.txt
└── TASK_ASSIGNMENT.md        # Đặc tả thực nghiệm và quy ước đầu ra
```

Trong Git, `outputs/` chỉ giữ khung thư mục (`.gitkeep`) và `outputs/checkpoints/fashion_mnist_cnn.pt` để tránh xung đột khi người khác tái lập hoặc đồng bộ kết quả từ Drive. Các file chạy thực tế được bỏ qua qua `.gitignore`.

## 4. Môi trường và cài đặt

### 4.1. Yêu cầu

| Thành phần | Hướng dẫn |
|---|---|
| Python | Khuyến nghị **3.10 hoặc 3.11** để thuận tiện tương thích hệ sinh thái; repository chưa khóa một môi trường đầy đủ |
| PyTorch | `torch >= 2.1`, `torchvision >= 0.16`; chọn cặp phiên bản tương thích |
| Thiết bị | CPU cho kiểm tra nhỏ; khuyến nghị GPU NVIDIA hỗ trợ CUDA cho huấn luyện và đánh giá đầy đủ |
| Hệ điều hành | Ví dụ shell dùng Bash trên Linux/WSL; có thể điều chỉnh cho Windows |
| Dung lượng | Cần chỗ cho dữ liệu gốc có thể để trên drive, ảnh tham chiếu, 50.000 PNG mỗi run, checkpoint và cache |
| Kết nối mạng | Cần cho lần tải dữ liệu và trọng số pretrained của các bộ đánh giá |

Không có một mức VRAM tối thiểu đã được xác nhận cho mọi cấu hình. Khi thiếu bộ nhớ, giảm batch size và ghi rõ thay đổi; không xem kết quả tốc độ ở batch size khác nhau là tương đương.

### 4.2. Cài đặt

Sau khi clone hoặc tải repository, mở terminal tại thư mục gốc:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Cài torch và torchvision phù hợp phần cứng trước, sau đó:
python -m pip install -r requirements.txt
python -m pip check
```

Nếu không có `python3.11`, dùng trình thông dịch Python 3.10/3.11 đã cài. Trên Windows PowerShell, kích hoạt bằng `.\.venv\Scripts\Activate.ps1`.

Chọn bản PyTorch CPU/CUDA tại [hướng dẫn cài đặt chính thức](https://pytorch.org/get-started/locally/). Không mặc định sử dụng cùng một CUDA wheel cho mọi máy.

Kiểm tra môi trường:

```bash
python -c "import torch, torchvision; print('torch:', torch.__version__); print('torchvision:', torchvision.__version__); print('CUDA:', torch.version.cuda); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Các thư viện chính gồm PyTorch/torchvision, NumPy, PyYAML, Pillow, clean-fid, SciPy, LPIPS, PRDC, fvcore và THOP. Xem phiên bản/ràng buộc trong [`requirements.txt`](requirements.txt).

> Các lệnh chạy sau đây giả định đang đứng tại **thư mục gốc repository**, đã kích hoạt môi trường và có GPU CUDA. Dùng `--device cpu` cho kiểm tra nhỏ nếu cần; đây không phải cấu hình khuyến nghị để chạy benchmark đầy đủ.

## 5. Chuẩn bị dữ liệu

### Nguồn Google Drive chung và lưu trữ trên Colab

- **Thư mục dữ liệu**: [Google Drive của nhóm](https://drive.google.com/drive/folders/1yXu8NLNHrcf1Uo7lwAjjSvzEuaZ2vLzx?usp=sharing).
- **Thư mục `outputs` tham chiếu**: [Google Drive outputs](https://drive.google.com/drive/folders/1bqrtDXhp7MlD8fppoC4aJRID8Pjx25Sx) (bố cục tách theo `checkpoints/{DCGAN,ddpm,VAE}`, `figures/{DCGAN,ddpm,VAE}`, `metrics/{DCGAN,ddpm,VAE}`, `manifests/` và `cache/fid/`).
- Với notebook 01–03, thêm lối tắt thư mục dữ liệu trên vào **My Drive**, rồi đặt `os.environ["DRIVE_DATA_ZIP_DIR"]` thành đường dẫn thư mục chứa ZIP **trước khi chạy cell cấu hình**. Xem [hướng dẫn chi tiết](datasets/README.md#4-hướng-dẫn-nạp-dữ-liệu-trên-google-colab--kaggle).
- Với checkpoint/output trên Drive (notebook 01–04), có thể trỏ qua `DRIVE_PROJECT_ROOT` hoặc `DRIVE_OUTPUT_ROOT` (hoặc biến riêng `VAE_DRIVE_OUTPUT_ROOT`, `DCGAN_DRIVE_OUTPUT_ROOT`, `DDPM_DRIVE_OUTPUT_ROOT`) để lưu/đọc kết quả ngoài repo mà không đụng dữ liệu trong Git.
- Dữ liệu được giải nén/chuẩn bị trên ổ cục bộ tại `/content/Model-Image-Generator-/datasets/raw/<dataset>/`, không giải nén lên Drive. CIFAR-10 được sao chép archive về đây rồi loader torchvision giải nén.
- Nguồn dữ liệu độc lập với `DRIVE_PROJECT_ROOT` và các đường dẫn checkpoint/output trên Drive; **không đổi thư mục output để trỏ tới thư mục dữ liệu**. Dữ liệu dưới `/content` sẽ mất khi runtime bị xóa.

### Fashion-MNIST và CIFAR-10

Loader tự tải dữ liệu khi cần. Kiểm tra `datasets_config.raw_dir` trong `configs/datasets_config/<dataset>.yaml` để xác định nơi lưu. Ví dụ kiểm tra một batch:

```bash
python -c "from datasets.preprocessing.builder import build_dataloader; loader, ds = build_dataloader('configs/datasets_config/cifar10.yaml', split='train', num_workers=0); images, labels = next(iter(loader)); print('Số ảnh:', len(ds)); print('Batch:', tuple(images.shape))"
```

### CelebA

Tải dữ liệu từ [nguồn CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) hoặc nguồn phân phối phù hợp điều khoản sử dụng. Cấu trúc khuyến nghị:

```text
datasets/raw/celeba/
├── img_align_celeba/
│   ├── 000001.jpg
│   └── ...
├── list_eval_partition.txt
└── list_attr_celeba.txt
```

Loader hỗ trợ cả metadata `.txt` và `.csv`, cùng một số cấu trúc thư mục lồng nhau. Cập nhật `datasets_config.raw_dir` trong [`configs/datasets_config/celeba.yaml`](configs/datasets_config/celeba.yaml) nếu dữ liệu nằm ở vị trí khác. Trên Colab, nên giữ đường dẫn mặc định và giải nén từ Drive về `/content` theo hướng dẫn trên.

**Cần giữ file phân vùng chính thức** để tái lập split CelebA. Cấu hình dữ liệu hiện tại bật nhãn thuộc tính `Smiling`, vì vậy VAE/DCGAN cũng cần file thuộc tính dù ví dụ mô hình không sử dụng nhãn điều kiện. Riêng script train DDPM chủ động tắt nhãn điều kiện, nhưng bắt buộc có file phân vùng chính thức.

### Xuất ảnh thật tham chiếu

Thực hiện trước khi chọn checkpoint bằng KID validation hoặc đánh giá chất lượng cuối:

```bash
# Xuất cả train, val và test cho CIFAR-10
python scripts/export_reference_images.py --dataset cifar10

# Khi chạy các bộ dữ liệu còn lại:
# python scripts/export_reference_images.py --dataset fashion_mnist
# python scripts/export_reference_images.py --dataset celeba
```

Đầu ra: `outputs/reference/<dataset>/<split>/`, gồm PNG và metadata. Fashion-MNIST được lặp thành 3 kênh RGB khi xuất tham chiếu. Xem thêm [`datasets/README.md`](datasets/README.md).

## 6. Hướng dẫn chạy

Luồng thực nghiệm:

```text
Cài môi trường → Chuẩn bị dữ liệu → Kiểm tra pipeline
    → Overfit / pilot → Chọn cấu hình trên validation → Huấn luyện đầy đủ
    → Sinh ảnh → Đánh giá chất lượng và chi phí → Tổng hợp báo cáo
```

### 6.1. Kiểm tra nhanh

```bash
# Kiểm tra pipeline bằng mô hình giả, không cần checkpoint thật
python scripts/smoke_test_benchmark.py --device cpu

# Kiểm tra đường chạy huấn luyện VAE bằng dữ liệu tổng hợp
python scripts/train_vae.py \
  --config configs/vae/cifar10/base.yaml \
  --smoke --device cpu
```

Smoke test không thay thế thực nghiệm trên dữ liệu thật. Một số kiểm tra có thể bị bỏ qua nếu thiếu thư viện hoặc tài nguyên; cần đọc phần `Chưa kiểm tra được` trong log, không chỉ dòng `PASS`.

### 6.2. Huấn luyện VAE

```bash
python scripts/train_vae.py \
  --config configs/vae/cifar10/base.yaml \
  --stage full \
  --run-name vae_cifar10_full \
  --device cuda
```

Checkpoint nằm tại `outputs/checkpoints/vae/cifar10/vae_cifar10_full/`:

- `best.pt`: trọng số suy luận; chọn theo KID validation khi có đánh giá validation.
- `last.pt`: trạng thái để tiếp tục huấn luyện bằng `--resume`.

Có thể chạy `--stage overfit` để kiểm tra khả năng học tập nhỏ hoặc `--stage tuning` để khảo sát cấu hình. Hãy chuẩn bị ảnh validation tham chiếu trước khi tuning/full; không dùng `--no-val-kid` trong một run cần lựa chọn checkpoint theo giao thức nghiên cứu.

### 6.3. Huấn luyện DCGAN

```bash
python scripts/train_dcgan.py \
  --config configs/dcgan/cifar10/base.yaml \
  --stage full \
  --device cuda
```

Với cấu hình base này, checkpoint được ghi tại `outputs/checkpoints/dcgan/cifar10/base/`, gồm `checkpoint_latest.pt`, `checkpoint_final.pt` và các mốc epoch. Script hỗ trợ `--stage overfit|tuning|full`, `--resume` và `--run_name`.

**Lưu ý:** Script DCGAN lưu checkpoint theo epoch; không tự chọn checkpoint bằng KID như VAE. Cần đánh giá các ứng viên trên validation trước khi dùng tập test để báo cáo cuối. Đường dẫn đầu ra DCGAN được điều khiển bởi phần `logging` trong YAML, không nên suy ra từ quy ước của VAE.

### 6.4. Huấn luyện DDPM

```bash
# Pilot để kiểm tra hội tụ và ước lượng ngân sách
python scripts/train_ddpm.py \
  --config configs/ddpm/cifar10/base.yaml \
  --stage pilot \
  --run-name ddpm_cifar10_pilot \
  --device cuda

# Huấn luyện đầy đủ từ đầu
python scripts/train_ddpm.py \
  --config configs/ddpm/cifar10/base.yaml \
  --stage full \
  --run-name ddpm_cifar10_base \
  --val-reference-dir outputs/reference/cifar10/val \
  --device cuda
```

Checkpoint full nằm tại `outputs/checkpoints/ddpm/cifar10/ddpm_cifar10_base/`. `checkpoint_selected.pt` được chọn theo KID validation khi có các mốc đánh giá; nếu không có, script dùng checkpoint cuối làm fallback. Dùng `checkpoint_latest.pt` với `--resume` khi cần tiếp tục.

Để chạy Fashion-MNIST/CelebA, thay file cấu hình, tên run và đường dẫn tham chiếu tương ứng. Số epoch/bước, batch size, precision và các siêu tham số phải lấy từ YAML của từng mô hình, không giả định ba mô hình dùng cùng cấu trúc cấu hình.

### 6.5. Sinh ảnh

**VAE — 50.000 PNG phục vụ đánh giá chính:**

```bash
python scripts/sample_vae.py \
  --checkpoint outputs/checkpoints/vae/cifar10/vae_cifar10_full/best.pt \
  --num-samples 50000 --batch-size 128 --seed 42 \
  --output-dir outputs/samples/cifar10/vae/vae_cifar10_full \
  --device cuda
```

**DDPM — DDIM 100 bước:**

```bash
python scripts/sample_ddpm.py \
  --checkpoint outputs/checkpoints/ddpm/cifar10/ddpm_cifar10_base/checkpoint_selected.pt \
  --sampler ddim --steps 100 --eta 0 \
  --num-samples 50000 --seed 42 \
  --output-dir outputs/samples/cifar10/ddpm/ddpm_cifar10_base__ddim100 \
  --device cuda
```

Dùng thư mục đầu ra mới/rỗng cho mỗi bộ ảnh đánh giá; giữ `manifest.json` và chỉ đánh giá khi quá trình xuất ảnh đã hoàn tất.

**Lưới ảnh quan sát — dùng chung cho cả ba mô hình:**

```bash
python scripts/render_samples.py \
  --model dcgan \
  --checkpoint outputs/checkpoints/dcgan/cifar10/base/checkpoint_final.pt \
  --dataset cifar10 --run-name dcgan_cifar10_base \
  --num 64 --seed 42 --device cuda
```

`render_samples.py` tạo **lưới ảnh**, không phải bộ 50.000 PNG để tính FID. Repository chưa có script xuất bộ ảnh DCGAN tương đương `sample_vae.py`; khi bổ sung hoặc dùng notebook để xuất, cần tuân thủ định dạng ảnh và manifest của pipeline đánh giá. API sinh ảnh chung là `src.interface.load_model(...).sample(n, seed=...)`.

## 7. Đánh giá và tổng hợp kết quả

### 7.1. Chất lượng ảnh

Sau khi đã xuất đủ ảnh thật tham chiếu và 50.000 ảnh VAE:

```bash
python evaluation/run_quality.py \
  --model vae --dataset cifar10 --run-name vae_cifar10_full \
  --fake outputs/samples/cifar10/vae/vae_cifar10_full \
  --resolution 32 --device cuda
```

Đối với DDPM, sử dụng cùng run name, thư mục ảnh tương ứng và bổ sung `--label ddim100 --sampler ddim --steps 100`. CelebA dùng `--resolution 64`; Fashion-MNIST và CIFAR-10 dùng `32`.

Kết quả được ghi tại `outputs/metrics/quality/`, baseline ảnh thật tại `outputs/metrics/real_baseline/`, và hình nearest-neighbor tại `outputs/figures/`. Nearest-neighbor hỗ trợ khảo sát dấu hiệu học thuộc, không phải bằng chứng bảo đảm mô hình không ghi nhớ dữ liệu.

Để bổ sung FID đặc trưng riêng Fashion-MNIST, huấn luyện CNN trước:

```bash
python src/fashion_mnist_cnn.py --epochs 10 --device cuda
```

Sau đó chạy lại `run_quality.py` với `--dataset fashion_mnist`. Ghi kèm độ chính xác và phiên bản checkpoint CNN khi so sánh chỉ số này.

### 7.2. Tốc độ và chi phí tính toán

```bash
python evaluation/speed.py --spec configs/eval/speed_vae.yaml --device cuda

python evaluation/flops.py \
  --model vae --dataset cifar10 --run-name vae_cifar10_full \
  --checkpoint outputs/checkpoints/vae/cifar10/vae_cifar10_full/best.pt

python evaluation/calibrate.py \
  --model vae --dataset cifar10 \
  --config configs/vae/cifar10/base.yaml --device cuda
```

Trước khi dùng một speed spec, kiểm tra đường dẫn checkpoint và metadata của từng target. Muốn so sánh công bằng, đo các target trong cùng phiên benchmark với cùng GPU, precision, batch size và quy trình warm-up. Khi quy đổi giờ train giữa các GPU, cần calibration tương ứng cho từng mô hình/cấu hình và phần cứng.

### 7.3. Nội suy không gian ẩn

```bash
python scripts/interpolate_vae.py \
  --checkpoint outputs/checkpoints/vae/cifar10/vae_cifar10_full/best.pt \
  --dataset cifar10 --run-name vae_cifar10_full --device cuda

python scripts/interpolate_ddpm.py \
  --checkpoint outputs/checkpoints/ddpm/cifar10/ddpm_cifar10_base/checkpoint_selected.pt \
  --dataset cifar10 --run-name ddpm_cifar10_base \
  --method both --sampling-steps 100 --device cuda
```

Giao thức sử dụng các điểm đầu/cuối cố định để quan sát tính liên tục qua LERP/SLERP. Xem [`evaluation/interpolation_spec.md`](evaluation/interpolation_spec.md) và notebook [`04_interpolation_study.ipynb`](notebooks/04_interpolation_study.ipynb).

**Dữ liệu cần cho interpolation trên local:**

| Trường hợp | Đầu vào cần có |
|---|---|
| VAE mặc định | Checkpoint và ảnh PNG test đã tiền xử lý tại `outputs/reference/<dataset>/test/` |
| VAE với `--prior-only` | Chỉ checkpoint; không cần dữ liệu gốc hoặc ảnh test |
| DDPM | Chỉ checkpoint; nội suy trên nhiễu khởi tạo, không cần đọc dataset |
| DCGAN qua hàm `render_prior_interpolation_grid` trong `evaluation/interpolation.py` | Chỉ checkpoint; nội suy latent prior, không cần đọc dataset |

VAE không tự mở ZIP hay tự đọc ảnh CelebA gốc để tạo nhánh nội suy giữa hai ảnh thật. Nếu chưa có ảnh tham chiếu, chạy `python scripts/export_reference_images.py --dataset celeba --split test` sau khi chuẩn bị dữ liệu local; hoặc truyền `--test-dir` tới thư mục PNG test đã tiền xử lý đúng kích thước. Không trỏ `--test-dir` vào ảnh CelebA gốc chưa crop/resize.

### 7.4. Tổng hợp báo cáo

```bash
python scripts/aggregate_results.py \
  --inputs outputs/metrics \
  --output-dir outputs/metrics/summary \
  --reference-device T4
```

Thay `T4` bằng phần cứng tham chiếu thực tế và chuẩn bị calibration phù hợp; không đổi nhãn phần cứng để che giấu việc thiếu phép đo.

Đầu ra gồm `summary.md`, bảng CSV và hình so sánh. Công cụ có kiểm tra tính nhất quán và cảnh báo khi thiếu kết quả hoặc khác điều kiện đánh giá. Không dùng `--allow-inconsistent` để bỏ qua lỗi trong báo cáo chính.

Tài liệu chi tiết: [`evaluation/README.md`](evaluation/README.md). Sau khi chạy lệnh trên, báo cáo được sinh tại `outputs/metrics/summary/summary.md` (không sửa tay báo cáo được sinh tự động).

## 8. Tái lập thực nghiệm và giới hạn

### Checklist tái lập

- [ ] Lưu commit mã nguồn, file YAML, tên run và seed.
- [ ] Giữ nguyên split dữ liệu và pipeline tiền xử lý giữa các mô hình.
- [ ] Tuning/chọn checkpoint trên validation; không dùng tập test để quyết định cấu hình.
- [ ] Ghi phiên bản Python, PyTorch, torchvision, CUDA, GPU, precision và batch size.
- [ ] Giữ đúng số ảnh, định dạng PNG, cấu hình đánh giá và nhãn sampler.
- [ ] Lưu metadata huấn luyện, kết quả JSON và calibration cần thiết.
- [ ] Kiểm tra cảnh báo tổng hợp trước khi đưa bảng/biểu đồ vào báo cáo.

Có thể lưu môi trường của từng lần chạy:

```bash
python -m pip freeze > environment.freeze.txt
```

`requirements.txt` sử dụng cả phiên bản cố định và ràng buộc tối thiểu; đây **chưa phải lockfile tái lập hoàn toàn**. Cùng seed không bảo đảm kết quả khớp từng bit khi thay đổi GPU, phiên bản thư viện hoặc cấu hình thực thi.

### Giới hạn khi diễn giải kết quả

- Độ lệch chuẩn FID trên các nhóm ảnh sinh không thay thế độ bất định giữa nhiều lần huấn luyện độc lập với các seed khác nhau.
- FID trên đặc trưng Inception có thể hạn chế với ảnh grayscale ngoài miền ImageNet; FID-CNN Fashion-MNIST là phép đo bổ sung, không so trực tiếp trị số với FID-Inception.
- LPIPS diversity không phải chỉ số “càng cao càng tốt” một cách độc lập; cần đối chiếu với ảnh thật và chất lượng ảnh.
- Thời gian chạy và bộ nhớ phụ thuộc phần cứng, precision, batch size và sampler. So sánh cấu hình khác nhau cần nêu rõ điều kiện.
- Tuân thủ điều khoản sử dụng của dữ liệu và checkpoint bên thứ ba; không sử dụng ảnh sinh để mạo danh hoặc xâm phạm quyền riêng tư.

## 9. Tài liệu tham khảo

1. Kingma, D. P., & Welling, M. (2014). *Auto-Encoding Variational Bayes*. ICLR. [arXiv:1312.6114](https://arxiv.org/abs/1312.6114).
2. Radford, A., Metz, L., & Chintala, S. (2016). *Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks*. ICLR. [arXiv:1511.06434](https://arxiv.org/abs/1511.06434).
3. Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models*. NeurIPS. [arXiv:2006.11239](https://arxiv.org/abs/2006.11239).
4. Song, J., Meng, C., & Ermon, S. (2021). *Denoising Diffusion Implicit Models*. ICLR. [arXiv:2010.02502](https://arxiv.org/abs/2010.02502).
5. Heusel, M., et al. (2017). *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium*. NeurIPS. [arXiv:1706.08500](https://arxiv.org/abs/1706.08500).
6. Parmar, G., Zhang, R., & Zhu, J.-Y. (2022). *On Aliased Resizing and Surprising Subtleties in GAN Evaluation*. CVPR. [arXiv:2104.11222](https://arxiv.org/abs/2104.11222).
