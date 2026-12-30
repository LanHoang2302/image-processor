# Benchmark tích hợp trên tập tổng hợp

Kết quả chạy lại hai pipeline gốc của GitHub trên 8 ảnh demo từ ZIP (46 đồng xu theo nhãn), dùng các tham số phân đoạn mặc định. Đây là phép thử sanity, không phải đánh giá ảnh thực tế.

| Phương pháp | Pixel IoU | Dice | Instance F1 | MAE | RMSE | Đếm đúng ảnh | Thời gian trung bình (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Otsu + hình dạng | 0.7608 | 0.8327 | 0.8431 | 1.125 | 2.0310 | 5/8 | 3.85 |
| Hough + Watershed | 0.8264 | 0.9032 | 0.9393 | 0.000 | 0.0000 | 8/8 | 26.69 |
| YOLO11n-seg | — | — | — | — | — | — | — |
| YOLO + Hough + Watershed | — | — | — | — | — | — | — |

Chạy bằng Python 3.13.7, OpenCV 4.12.0, NumPy 2.2.6 trên máy local. Kết quả thời gian thay đổi theo thiết bị. Hough + Watershed đếm đúng tất cả ảnh nhưng Instance F1 chưa đạt 1, cho thấy đếm đúng không đảm bảo mặt nạ từng xu đúng hoàn toàn.

YOLO và phương pháp lai chưa được chạy lại với checkpoint thật vì môi trường local thiếu Ultralytics/PyTorch. Otsu là baseline lịch sử ngoài ba phương pháp chính. Không lấy kết quả YOLO cũ trong ZIP ghép vào bảng kết quả đo thời gian ở môi trường mới.

```bash
python scripts/run_benchmark.py --methods hough-watershed
# Khi đã cài requirements-yolo.txt, chạy đủ ba phương pháp:
python scripts/run_benchmark.py
```
