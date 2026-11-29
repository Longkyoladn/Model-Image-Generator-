# Model-Image-Generator-
phân tích các mô hình sinh ảnh và so sánh tính hiệu quả của chúng. Đưa ra những cải tiến để tối ưu các mô hình 

## Project structure

```text
configs/                 # Cấu hình huấn luyện và đánh giá
datasets/preprocessing/  # Dữ liệu và pipeline tiền xử lý
src/
  interface.py           # Interface chung cho các mô hình sinh ảnh
  fashion_mnist_cnn.py   # CNN trích xuất đặc trưng Fashion-MNIST
  models/
    gan/                 # Generative Adversarial Networks
    vae/                 # Variational Autoencoders
    ddpm/                # Denoising Diffusion Probabilistic Models
    dummy.py             # Mô hình giả phục vụ kiểm thử pipeline
evaluation/              # FID, diversity và benchmark tốc độ
outputs/
  samples/               # Ảnh sinh ra
  checkpoints/           # Trọng số mô hình
  metrics/               # Kết quả đánh giá
scripts/                 # Script huấn luyện, suy luận và tiện ích
```
