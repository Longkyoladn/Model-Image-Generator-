# Datasets

Dự án huấn luyện và đánh giá VAE, DCGAN và DDPM trên cả ba bộ dữ liệu: CelebA, Fashion-MNIST và CIFAR-10.

Dataset không được commit vào repository. Dữ liệu nên được truy cập từ Google Drive, Kaggle Dataset hoặc tự động tải trong runtime Colab/Kaggle khi nguồn chính thức cho phép.


## 1. Thông tin ba Dataset (Đã hoàn thiện bởi Lâm)

| Tiêu chí | CelebA | Fashion-MNIST | CIFAR-10 |
|---|:---:|:---:|:---:|
| **Kích thước đầu vào cuối** | **64×64** | **32×32** *(pad/resize từ 28)* | **32×32** |
| **Số kênh màu** | 3 (RGB) | 1 (Grayscale) | 3 (RGB) |
| **Tập Train** | 162,770 ảnh | 50,000 ảnh | **45,000 ảnh** |
| **Tập Validation** | 19,867 ảnh | 10,000 ảnh | **5,000 ảnh** |
| **Tập Test** | 19,962 ảnh | 10,000 ảnh | **10,000 ảnh** |
| **Tổng số mẫu** | 202,599 ảnh | 70,000 ảnh | 60,000 ảnh |
| **Random Seed Split** | 42 (file txt/csv chuẩn) | 42 (`fashion_mnist_split.json`) | 42 (`cifar10_split.json`) |
| **Miền chuẩn hóa** | `[-1, 1]` | `[-1, 1]` | `[-1, 1]` |
| **Augmentation (Train)** | RandomHorizontalFlip(p=0.5) | RandomHorizontalFlip(p=0.5) | RandomHorizontalFlip(p=0.5) |
| **Điều kiện (Conditional)** | Thuộc tính: "Smiling" (2 lớp: 0/1) | 10 lớp trang phục (0-9) | 10 lớp đối tượng (0-9) |

---

## 2. Chi tiết từng tập dữ liệu & Pipeline Preprocessing

### 2.1. CelebA (CelebFaces Attributes Dataset)
- **Tên đầy đủ**: CelebFaces Attributes Dataset.
- **Nguồn**: [CelebA dataset](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) hoặc Kaggle Dataset `jessicali9530/celeba-dataset`.
- **Nội dung**: Hơn 200.000 ảnh khuôn mặt người nổi tiếng, kèm landmark và các thuộc tính khuôn mặt.
- **Ảnh gốc**: Ảnh màu RGB kích thước 178×218 pixel.
- **Quy trình tiền xử lý**:
  1. `transforms.CenterCrop(140)`: Cắt trung tâm khuôn mặt để loại bỏ nền viền.
  2. `transforms.Resize((64, 64))`: Đưa về kích thước chuẩn 64×64.
  3. `transforms.RandomHorizontalFlip(p=0.5)` (chỉ áp dụng tập train).
  4. `transforms.ToTensor()`: Ánh xạ pixel về $[0.0, 1.0]$.
  5. `transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])`: Chuẩn hóa về `[-1, 1]`.
- **Split**: Dùng split chính thức 162.770 / 19.867 / 19.962 (train / validation / test).
- **Nhãn Conditional**: Thuộc tính `Smiling` (index 31) được nhóm chọn làm nhãn điều kiện chính:
  - `0`: Không cười (Non-smiling)
  - `1`: Đang cười (Smiling)
- **Cấu hình**: [`configs/datasets_config/celeba.yaml`](../configs/datasets_config/celeba.yaml)
- **Lưu ý**: Phải dùng cùng split và cùng preprocessing cho VAE, DCGAN và DDPM.

### 2.2. Fashion-MNIST
- **Nguồn**: [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (Zalando Research).
- **Nội dung**: 70.000 ảnh grayscale thuộc 10 lớp trang phục, gồm 60.000 ảnh train và 10.000 ảnh test gốc.
- **Kích thước gốc**: 28×28, một kênh đen trắng.
- **Quy trình tiền xử lý**:
  1. `transforms.Pad(2)` hoặc `transforms.Resize((32, 32))`: Đưa lên 32×32 (lũy thừa của 2: $32 \to 16 \to 8 \to 4$) theo cấu hình YAML.
  2. `transforms.RandomHorizontalFlip(p=0.5)` (train).
  3. `transforms.ToTensor()` + `transforms.Normalize(mean=[0.5], std=[0.5])` về `[-1, 1]`.
- **Split**: Giữ 10.000 ảnh test chính thức; tách stratified 10.000 ảnh validation từ 60.000 ảnh train → 50.000 / 10.000 / 10.000 (Seed 42).
- **10 lớp trang phục**:
  `0: T-shirt/top`, `1: Trouser`, `2: Pullover`, `3: Dress`, `4: Coat`, `5: Sandal`, `6: Shirt`, `7: Sneaker`, `8: Bag`, `9: Ankle boot`.
- **Khi tính FID**: Ảnh grayscale được lặp thành 3 kênh cho cả ảnh thật và ảnh sinh (xem mục 2.6 của `TASK_ASSIGNMENT.md`).
- **Cấu hình**: [`configs/datasets_config/fashion_mnist.yaml`](../configs/datasets_config/fashion_mnist.yaml)

### 2.3. CIFAR-10
- **Nguồn**: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) (Alex Krizhevsky).
- **Nội dung**: 60.000 ảnh màu thuộc 10 lớp, gồm 50.000 ảnh train và 10.000 ảnh test.
- **Kích thước gốc**: 32×32 pixel, 3 kênh màu RGB.
- **Quy trình tiền xử lý**:
  1. `transforms.RandomHorizontalFlip(p=0.5)` (train).
  2. `transforms.ToTensor()` + `transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])` về `[-1, 1]`.
- **Split**: Giữ 10.000 ảnh test chính thức; tách stratified 5.000 ảnh validation từ 50.000 ảnh train → **45.000 / 5.000 / 10.000** (Seed 42 theo đúng bảng FID mục 2.6 của `TASK_ASSIGNMENT.md`).
- **10 lớp đối tượng**:
  `0: airplane`, `1: automobile`, `2: bird`, `3: cat`, `4: deer`, `5: dog`, `6: frog`, `7: horse`, `8: ship`, `9: truck`.
- **Cấu hình**: [`configs/datasets_config/cifar10.yaml`](../configs/datasets_config/cifar10.yaml)

---

## 3. Quản lý Train / Validation / Test Split cố định

Để đảm bảo kết quả so sánh giữa 3 thành viên (**Lâm - DCGAN**, **Long - VAE**, **Quân - DDPM**) là hoàn toàn công bằng (fair comparison), metadata split được sinh cố định với **Seed 42** và lưu tại:
- `datasets/splits/fashion_mnist_split.json` (50k / 10k / 10k)
- `datasets/splits/cifar10_split.json` (45k / 5k / 10k)
- `datasets/splits/celeba_split.json` (162.770 / 19.867 / 19.962 từ `list_eval_partition`)

Khi gọi `build_dataloader(config_path, split="train"|"val"|"test")`, module sẽ tự động nạp chính xác các chỉ số này.

---

## 4. Hướng dẫn nạp dữ liệu trên Google Colab / Kaggle

### Thư mục Google Drive chung của nhóm (Được tạo bởi Lâm):
- **Link dữ liệu dùng chung**: [Google Drive của nhóm](https://drive.google.com/drive/folders/1yXu8NLNHrcf1Uo7lwAjjSvzEuaZ2vLzx?usp=sharing).
- Notebook 01–03 nhận thư mục chứa file nén qua biến môi trường `DRIVE_DATA_ZIP_DIR`. Nếu không đặt, giữ mặc định cũ: `<DRIVE_PROJECT_ROOT>/Data_Zip`.
- Tên file mặc định: CelebA `archive (2).zip`, CIFAR-10 `cifar-10-python.tar.gz`, Fashion-MNIST `fashion_mnist.zip`. Đây là tên notebook mong đợi, không phải danh sách nội dung Drive đã được xác minh; nếu khác, dùng các biến đường dẫn riêng bên dưới.
- **Chỉ đọc file nén từ Drive**; giải nén/chuẩn bị dữ liệu tại `/content/Model-Image-Generator-/datasets/raw/<dataset>/`. Giữ nguyên checkpoint/output trên Drive, không đổi `DRIVE_PROJECT_ROOT` để chọn nguồn dữ liệu.

---

### Khi chạy trên Google Colab:

#### A. Với Fashion-MNIST và CIFAR-10:
Loader có thể tự tải hai bộ này về máy ảo Colab. Notebook cũng hỗ trợ file nén trên Drive theo cấu hình ở mục B (notebook DDPM hiện yêu cầu ZIP Fashion-MNIST nếu chưa có IDX cục bộ):
```python
from datasets.preprocessing.builder import build_dataloader

# Nạp train loader
train_loader, _ = build_dataloader("configs/datasets_config/fashion_mnist.yaml", split="train", batch_size=64)
# hoặc CIFAR-10
train_loader, _ = build_dataloader("configs/datasets_config/cifar10.yaml", split="train", batch_size=64)
```

#### B. Dùng file nén trên Drive cho notebook 01–03:

**Bước 1:** Thêm lối tắt vào Google Drive (Chỉ làm 1 lần duy nhất, tốn 5 giây):
1. Mở [thư mục dữ liệu chung](https://drive.google.com/drive/folders/1yXu8NLNHrcf1Uo7lwAjjSvzEuaZ2vLzx?usp=sharing) bằng tài khoản dùng cho Colab; tài khoản cần có quyền đọc.
2. Chọn **"Thêm lối tắt vào Drive" (Add shortcut to Drive)** → **My Drive**. Ví dụ đặt tên lối tắt là `Celebs_Zip_Data`; nếu tên hoặc thư mục con khác, dùng đúng đường dẫn hiển thị trong Drive đã mount.

**Bước 2:** Mount Drive ở cell thiết lập notebook, sau đó thêm cell sau **trước cell cấu hình**:
```python
import os
from pathlib import Path

# Thay bằng thư mục thực sự chứa các file nén trong Drive đã mount.
zip_dir = Path("/content/drive/MyDrive/Celebs_Zip_Data")
assert zip_dir.is_dir(), f"Kiểm tra lối tắt và quyền đọc: {zip_dir}"
os.environ["DRIVE_DATA_ZIP_DIR"] = str(zip_dir)

# Nếu tên file hoặc vị trí khác mặc định, đặt riêng file cần dùng:
# os.environ["CELEBA_ARCHIVE_PATH"] = str(zip_dir / "archive (2).zip")
# os.environ["CIFAR10_ARCHIVE_PATH"] = str(zip_dir / "cifar-10-python.tar.gz")
# os.environ["FASHION_MNIST_ARCHIVE_PATH"] = str(zip_dir / "fashion_mnist.zip")
```

Chạy cell cấu hình rồi cell chuẩn bị dữ liệu của notebook. CelebA/Fashion-MNIST được giải nén dưới `/content/Model-Image-Generator-/datasets/raw/`; CIFAR-10 được sao chép archive về đó rồi torchvision giải nén khi nạp loader. Các đường dẫn `raw_dir` mặc định trong YAML khớp vị trí này, không cần sửa sang Drive. Mất runtime thì cần chuẩn bị lại dữ liệu; checkpoint/output vẫn theo cơ chế Drive hiện có (VAE chỉ sao lưu khi bật `BACKUP_TO_DRIVE`).

**Bước 3:** Nạp dữ liệu CelebA sau khi chuẩn bị:
```python
from datasets.preprocessing.builder import build_dataloader

# Nạp dữ liệu CelebA (train / val / test)
train_loader, _ = build_dataloader("configs/datasets_config/celeba.yaml", split="train", batch_size=64)
val_loader, _   = build_dataloader("configs/datasets_config/celeba.yaml", split="val", batch_size=64)
test_loader, _  = build_dataloader("configs/datasets_config/celeba.yaml", split="test", batch_size=64)

for images, labels in train_loader:
    # images shape: [64, 3, 64, 64], labels: [64] (0: không cười, 1: cười)
    ...
```

---

### Khi chạy trên Kaggle:
```python
# Đính kèm trực tiếp Kaggle Dataset (jessicali9530/celeba-dataset)
# Thư mục dữ liệu tự động nằm tại: /kaggle/input/celeba-dataset/
train_loader, _ = build_dataloader("configs/datasets_config/celeba.yaml", split="train", batch_size=64)
```

---

## 4. Xuất thư mục ảnh thật tham chiếu (Reference Real Images - Mục 2.6 & 3.1)

Phục vụ tính **FID sàn (Real-to-Real FID baseline)** và **Cache Inception Statistics** cho Quân (phụ trách evaluation):
* Định dạng: File `.png` uint8 `[0, 255]` (`round(clamp(x) * 255)`).
* Không áp dụng augmentation (`horizontal_flip=False` cho mọi split).
* Kích thước chuẩn: Fashion-MNIST ($32\times32$, 3 kênh RGB lặp), CIFAR-10 ($32\times32$ RGB), CelebA ($64\times64$ RGB CenterCrop 140).

### Lệnh thực thi:
```bash
# Xuất tất cả các dataset và splits (train, val, test)
python scripts/export_reference_images.py

# Xuất riêng từng dataset:
python scripts/export_reference_images.py --dataset fashion_mnist
python scripts/export_reference_images.py --dataset cifar10
python scripts/export_reference_images.py --dataset celeba

# Xuất thử nghiệm nhanh (ví dụ 100 ảnh val của Fashion-MNIST):
python scripts/export_reference_images.py --dataset fashion_mnist --split val --max_samples 100
```
Kết quả được lưu vào `outputs/reference/<dataset>/<split>/` kèm file `metadata.json` và `labels.json` (được cấu hình tự động bỏ qua trong `.gitignore`).
