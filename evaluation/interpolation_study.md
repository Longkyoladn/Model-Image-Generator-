# Standalone interpolation study

## Metric và output

Đầu vào LPIPS là ảnh float trước khi xuất PNG. Grayscale được lặp thành RGB;
mọi ảnh resize bilinear 64×64 (`align_corners=False`) và chuyển `[0,1] → [-1,1]`
một cách tường minh. LPIPS dùng AlexNet pretrained; không phải random-pair
LPIPS diversity hiện có trong repo.

| Output / metric | Ý nghĩa |
|---|---|
| `frames.csv`: `latent_l2`, `latent_rms` | Norm/RMS latent hoặc noise theo alpha; RMS giúp đọc các chiều khác nhau, không chứng minh các model tương đương |
| `lpips_to_next` | Khoảng cách tới frame kế tiếp; frame cuối để trống |
| `adjacent_lpips_mean/std/max` | Phân bố bước nhảy giữa frame kề nhau; std dùng `ddof=0` |
| `lpips_path_length` | Tổng LPIPS kề nhau |
| `endpoint_lpips` | Khoảng cách ảnh đầu-cuối; đọc cùng smoothness để nhận biết chuỗi ít thay đổi/collapse |
| `start/end_endpoint_max_abs_error` | Sai lệch pixel tối đa so với hai đầu mút render riêng; có thể có nhiễu số học do SLERP/batch size |
| `sampling_wall_seconds` | Wall time có CUDA synchronize: decode, đổi miền và CPU transfer; loại trừ load, tạo latent, LPIPS và xuất file |

## Hướng dẫn chạy

Mở `notebooks/04_interpolation_study.ipynb` trên Colab, kết nối Drive, chỉnh
đường dẫn repo/checkpoint rồi bật `TRUST_CHECKPOINTS` và `RUN_STUDY`.

## Kết quả kiểm tra

Trước khi xóa các file test theo yêu cầu, toàn bộ 19 test CPU tensor/mock và
kiểm tra tĩnh đã đạt, không có test bị skip. Không chạy model thật, GPU,
training hoặc pretrained LPIPS; kết quả này không thay thế kiểm chứng trên Colab.
