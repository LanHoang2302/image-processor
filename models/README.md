# Trọng số YOLO11n-seg

`coin_yolo11n_seg.pt` là checkpoint phân đoạn lớp coin chuyển nguyên từ ZIP đã cung cấp; không huấn luyện lại trong quá trình tích hợp. `yolo11n-seg.pt` ở thư mục gốc là điểm khởi tạo cho fine-tuning. Dùng file đáng tin cậy; không nạp trọng số do người lạ gửi.

Theo metadata kết quả huấn luyện đã lưu trong ZIP: 10 epoch, imgsz 416, batch 8, device CPU (trên dữ liệu tổng hợp). Cài Ultralytics theo `requirements-yolo.txt`.
