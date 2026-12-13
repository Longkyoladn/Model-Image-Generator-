# VAE checkpoints

Cấu trúc dùng chung cho training, sampling và evaluation:

```text
outputs/checkpoints/vae/
├── fashion_mnist/
│   └── vae_fashion_mnist_full/
├── cifar10/
│   └── vae_cifar10_full/
└── celeba/
    └── vae_celeba_full/
```

Mỗi run giữ nguyên tên file checkpoint, ảnh và lịch sử loss. Các artifact cũ
đã được chuyển từ `outputs/checkpoints/<dataset>/vae/<run_name>/` sang
`outputs/checkpoints/vae/<dataset>/<run_name>/`, không sửa nội dung trọng số.
Tên run mới vẫn tùy chỉnh bằng `scripts/train_vae.py --run-name ...`.
`--checkpoint-dir` là thư mục gốc, mặc định `outputs/checkpoints`; script tự
thêm `vae/<dataset>/<run_name>/`.

- `best.pt`: checkpoint được chọn theo tiêu chí training/validation hiện có.
- `last.pt`: checkpoint cuối được lưu ở lần train mới; chỉ dùng khi file tồn tại.
- `checkpoint_ep*.pt`: checkpoint định kỳ, giữ nguyên cách lưu hiện tại.
- `loss_history.json`, `recon_ep*.png`, `samples_ep*.png`: lịch sử và ảnh theo dõi.

Các run cũ đang có `best.pt`, không tự tạo hoặc đổi tên thành `last.pt`.
Resume và sampling vẫn nhận đường dẫn file cụ thể; cập nhật đường dẫn cũ
sang cấu trúc trên khi gọi script.

Trong notebook `04_interpolation_study.ipynb`, code được clone vào `/content`;
checkpoint vẫn đọc từ Drive qua `CHECKPOINT_ROOT / 'vae' / DATASET /
VAE_RUN_NAME / VAE_CHECKPOINT_NAME`. Nếu Drive còn giữ cấu trúc cũ, cần chuyển
thư mục trên Drive tương ứng hoặc trỏ đường dẫn checkpoint tới file đang có.
Không chạy training lại chỉ để đổi cấu trúc thư mục.
