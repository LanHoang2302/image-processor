# Nguồn gốc dataset

Dữ liệu, nhãn và trọng số được lấy từ ZIP `final_DSP (1).zip` do người dùng cung cấp.

- `coin_seg_dataset`: 140 ảnh train, 24 ảnh validation với polygon YOLO segmentation (class `coin`). Theo README của ZIP, ảnh được sinh từ sprite đồng xu (train/val tách sprite) và 14 ảnh hard-negative.
- `coin_sprites`: 75 sprite trích từ dataset [Francesco/coins-1apki](https://huggingface.co/datasets/Francesco/coins-1apki), theo script tạo dữ liệu trong ZIP.
- `hard_negatives`: 14 ảnh nền âm thực tế. ZIP không chứa giấy phép hoặc thông tin nguồn gốc chi tiết của từng ảnh này.
- `demo_coins`: 8 ảnh tổng hợp, dành riêng cho benchmark/sanity check; không dùng train.
- `real_test`: chưa có ảnh thật được gán nhãn độc lập.

Ảnh và nhãn được giữ nguyên; đường dẫn tuyệt đối Windows trong YAML được bỏ để tương thích đa nền tảng. Không sao chép cache hoặc các mô hình ResNet. Các kết quả benchmark cũ trên hai pipeline Hough/Watershed độc lập của ZIP không được xem là kết quả của pipeline gốc GitHub.

Trước khi công bố dataset và trọng số trên repository công khai, người duy trì cần xác nhận quyền phân phối đối với dữ liệu nguồn, sprite, ảnh hard-negative và trọng số. Việc ghi nhận nguồn ở đây không xác nhận giấy phép phân phối.
