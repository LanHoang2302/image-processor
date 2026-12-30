# Tập kiểm thử ảnh chụp thật (Real-Photo Test Set)

Thư mục này dành riêng cho **ảnh chụp thật có nhãn polygon YOLO Segmentation** chưa từng dùng khi huấn luyện hoặc tinh chỉnh tham số.

## Cấu trúc cần chuẩn bị
```text
data/real_test/
├── images/
│   └── test/        # .jpg / .png / .webp
└── labels/
    └── test/        # .txt định dạng YOLO segmentation (class 0 = coin)
```

## Khuyến nghị chia nhóm tình huống để báo cáo trung thực
1. Nền sạch, ánh sáng tốt, xu đứng riêng.
2. Ánh sáng yếu, phản xạ kim loại hoặc xu cổ tối màu/oxy hóa (ví dụ xu Việt Nam lỗ vuông).
3. Góc chụp nghiêng (ellipse).
4. Xu chạm nhau hoặc chồng lấp nặng.
5. Ảnh âm không có xu (nền gỗ, vải, vật thể tròn giả dạng xu).

## Cách chạy đánh giá riêng
```powershell
python scripts/run_benchmark.py `
  --images data/real_test/images/test `
  --labels data/real_test/labels/test `
  --weights models/coin_yolo11n_seg.pt `
  --export runs/benchmark_real `
  --tag real_test
```
