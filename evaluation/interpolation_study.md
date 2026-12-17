# Standalone interpolation study

## Ba phương pháp nội suy

Với hai đầu mút độc lập $z_1, z_2 \sim \mathcal{N}(0, I_D)$ và hệ số $\alpha \in [0, 1]$ (10 bước đều), study so sánh 3 quỹ đạo trong `evaluation/interpolation.py` và `evaluation/interpolation_study.py`:

1. **Nội suy tuyến tính (`lerp`)**:
   $$z_{\text{LERP}}(\alpha) = (1 - \alpha)\, z_1 + \alpha\, z_2$$
   Phương sai bị co thành $((1 - \alpha)^2 + \alpha^2) I_D$ (tại $\alpha = 0.5$, RMS tụt còn $\approx 0.707$), dễ rơi khỏi vỏ cầu $\mathcal{N}(0, I_D)$ ở không gian chiều cao như DDPM.

2. **Nội suy cầu (`slerp`)**:
   Với $u_k = z_k / (\|z_k\|_2 + \varepsilon)$ ($k \in \{1, 2\}$) và $\Omega = \arccos(\text{clip}(u_1 \cdot u_2, -1, 1))$:
   $$z_{\text{SLERP}}(\alpha) = \big((1 - \alpha)\|z_1\|_2 + \alpha\|z_2\|_2\big)\,\frac{\sin((1 - \alpha)\Omega)\, u_1 + \sin(\alpha\Omega)\, u_2}{\sin\Omega}$$
   Quay đều hướng trên mặt cầu đơn vị, nội suy tuyến tính bán kính; lùi về `lerp` khi $|\Omega| < \varepsilon$ hoặc $|\sin\Omega| < \varepsilon$.

3. **Nội suy tuyến tính chuẩn hóa phương sai (`normalized_lerp`)**:
   $$z_{\text{Norm-LERP}}(\alpha) = \frac{(1 - \alpha)\, z_1 + \alpha\, z_2}{\sqrt{(1 - \alpha)^2 + \alpha^2}}$$
   Bảo toàn đúng phân phối chuẩn biên $\mathcal{N}(0, I_D)$ (RMS $\approx 1.0$) dọc đường đi khi $z_1, z_2$ độc lập mà không cần hàm lượng giác; tuy nhiên vận tốc góc không đều bằng `slerp`, và không đảm bảo bảo toàn phân phối cho đầu mút có tương quan (ví dụ hậu nghiệm VAE Encoder) hay tự đảm bảo ảnh sắc nét hơn.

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
