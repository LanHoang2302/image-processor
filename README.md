# 🖼️ DSP Image Studio - Trình Chỉnh Sửa & Xử Lý Ảnh Kỹ Thuật Số

## Đếm và tách đồng xu

Chế độ baseline cũ (API `mode=coins`) hỗ trợ **đếm đồng xu rời** trên ảnh chụp từ trên xuống, nền trơn và các đồng xu cách nhau. Ba chế độ đếm xu chính mới được trình bày trong mục YOLO11n-seg bên dưới.

Chế độ này lọc trung vị, phân ngưỡng Otsu rồi dùng màu chiếm đa số ở viền ảnh để xác định nền. Sau khi lọc theo diện tích, chương trình giữ các vùng gần tròn dựa trên độ tròn và tỷ lệ hai cạnh của khung bao. Vật tròn khác cũng có thể được đếm là xu.


Ứng dụng web xử lý và chỉnh sửa ảnh số hoàn chỉnh (Digital Image Processing & DSP Studio) được xây dựng trên nền tảng **FastAPI**, **OpenCV**, **NumPy**, cùng giao diện web hiện đại (Dark Theme) tối ưu cho việc thực hành và ứng dụng các thuật toán xử lý ảnh kinh điển và nâng cao.

---

## 🚀 Hướng Dẫn Khởi Chạy

### Cách 1: Chạy nhanh bằng tệp batch (Khuyên dùng trên Windows)
Click đúp vào tệp:
```text
run.bat
```
Tệp sẽ tự động nhận diện môi trường ảo `venv`, kiểm tra thư viện và khởi động trình duyệt tại: `http://127.0.0.1:8000`

### Cách 2: Chạy lệnh trực tiếp bằng Terminal / PowerShell
```powershell
# Sử dụng môi trường ảo đã được cấu hình sẵn:
.\venv\Scripts\python.exe main.py
```
hoặc kích hoạt môi trường ảo rồi chạy:
```powershell
.\venv\Scripts\activate
python main.py
```

---

## 🌟 Các Tính Năng & Thuật Toán Xử Lý Ảnh Đã Hoàn Thành

### 1. Luồng Làm Việc & Trải Nghiệm Người Dùng (Workflow)
- **Chuỗi chỉnh sửa liên tiếp (Continuous Pipeline)**: Nút `🔄 Tiếp tục sửa kết quả này` cho phép lấy kết quả của bước trước làm đầu vào cho bước tiếp theo (ví dụ: *Nắn thẳng* ➜ *Cắt xén* ➜ *Tăng sáng/Màu* ➜ *Lọc làm nét* ➜ *Phân đoạn*).
- **Hoàn tác & Làm lại (Undo / Redo)**: Hỗ trợ quay lại các bước chỉnh sửa trước đó.
- **Tải ảnh linh hoạt**: Kéo & thả (Drag and drop), dán ảnh trực tiếp từ clipboard (`Ctrl + V`), hoặc chọn nhanh các **Ảnh mẫu có sẵn** (Đồ họa, Tài liệu nghiêng, Phân đoạn đồng xu).
- **So sánh Trước / Sau**:
  - Chế độ **Song song** (Side-by-side).
  - Chế độ **So sánh trượt** (Split comparison slider tương tác trực tiếp).
  - Chế độ **Chỉ xem kết quả** / **Xem ảnh gốc**.
- **Biểu đồ Histogram trực quan**: Vẽ phân bố mức xám (Grayscale) và các kênh màu Đỏ (R), Lục (G), Lam (B) tức thì trên Canvas.
- **Xuất ảnh đa định dạng**: Hỗ trợ tải về ảnh dưới định dạng **PNG** (giữ trong suốt RGBA), **JPG** (chất lượng cao), hoặc **WEBP**.

---

### 2. Tăng Cường Chất Lượng & Màu Sắc (Enhance & Color)
- **Ánh sáng & Tương phản**:
  - Độ sáng (Brightness) & Độ tương phản (Contrast) qua hàm `convertScaleAbs`.
  - Biến đổi phi tuyến **Gamma Correction** ($s = c \cdot r^\gamma$).
  - **Cân bằng lược đồ xám toàn cục (Histogram Equalization)** trên không gian màu YCrCb.
  - **Tương phản thích nghi cục bộ CLAHE** (Contrast Limited Adaptive Histogram Equalization).
- **Màu sắc & Cân bằng trắng**:
  - Điều chỉnh bão hòa (Saturation) và góc xoay sắc độ (Hue Shift) trên không gian màu HSV.
  - Cân bằng trắng tự động bằng thuật toán **Gray-World**.
  - Tinh chỉnh nhiệt độ màu (Warmth: Ấm / Lạnh) và sắc thái (Tint: Lục / Tím).
- **Khử nhiễu & Làm sắc nét**:
  - Lọc khử nhiễu màu **Non-Local Means Denoising** (`fastNlMeansDenoisingColored`).
  - Làm nét ảnh **Unsharp Masking** (kết hợp Gaussian Blur và AddWeighted).
  - Hiệu ứng nổi khối chi tiết **HDR Detail Enhancement** (`detailEnhance`).
  - Phóng to ảnh chất lượng cao **Upscaling** bằng thuật toán nội suy Lanczos 8x8.

---

### 3. Bộ Lọc Không Gian & Miền Tần Số FFT (Filters & DSP Core)
- **Bộ lọc làm mịn trong miền không gian**:
  - **Gaussian Blur**: Làm mờ Gauss với kích thước cửa sổ $k \times k$ và độ lệch chuẩn $\sigma$.
  - **Median Filter**: Lọc trung vị, loại bỏ triệt để nhiễu muối tiêu (salt-and-pepper) mà vẫn bảo toàn biên.
  - **Box Blur**: Lọc trung bình ô.
  - **Bilateral Filter**: Lọc song phương làm mịn bề mặt da/vật thể nhưng giữ sắc nét viền cạnh.
- **Bộ lọc phát hiện biên cạnh (Edge Detection)**:
  - **Canny Edge Detection**: Thuật toán tách biên tối ưu với 2 ngưỡng phân kỳ (hysteresis thresholding).
  - **Sobel Filter**: Đạo hàm bậc nhất theo hướng ngang ($S_x$), hướng dọc ($S_y$) và biên độ gradient ($G = \sqrt{S_x^2 + S_y^2}$).
  - **Laplacian Filter**: Toán tử đạo hàm bậc hai phát hiện biên đẳng hướng.
- **Hiệu ứng phong cách**:
  - Chạm nổi 3D (**Emboss**).
  - Phác thảo chì trắng đen (**Pencil Sketch**) & Phác thảo chì màu.
  - Phong cách tranh vẽ hoạt hình (**Cartoon Stylization**).
  - Ảnh cổ điển (**Sepia**), Đảo màu âm bản (**Negative**), Phân ngưỡng nhị phân (**Binary Threshold**).
- **Bộ lọc trong miền tần số (2D Discrete Fourier Transform - FFT2 / IFFT2)**:
  - Hiển thị trực tiếp **Phổ biên độ 2D Fourier** ($|F(u, v)|$ với log scale và `fftshift`).
  - **Bộ lọc thông thấp (Low-pass Filters)**: Ideal Low-pass, Gaussian Low-pass, Butterworth Low-pass (bậc $n$).
  - **Bộ lọc thông cao (High-pass Filters)**: Ideal High-pass, Gaussian High-pass, Butterworth High-pass.
  - Tùy chỉnh bán kính tần số cắt $D_0$.

---

### 4. Biến Đổi Hình Học & Cắt Ghép (Transform & Geometry)
- **Nắn thẳng tự động**: Phát hiện độ nghiêng trang tài liệu/ảnh chụp bằng biến đổi **Hough Lines Transform** (`HoughLines`) và tự động xoay bù góc.
- **Xoay ảnh**: Xoay góc tự do (-180° đến +180°) tự động mở rộng viền ảnh (bounding box expansion), xoay nhanh 90° CW, 90° CCW, 180°.
- **Lật đối xứng**: Lật ngang (Horizontal Flip), Lật dọc (Vertical Flip).
- **Dịch chuyển**: Dịch tọa độ X, Y theo pixel (`warpAffine`).
- **Biến dạng xiên (Shear / Skew)**: Kéo xiên ảnh theo trục ngang hoặc trục dọc.
- **Cắt xén (Crop)**:
  - Tự động cắt bỏ viền trắng/đen thừa (**Auto-Crop** dựa trên Contour & Otsu).
  - Cắt xén theo tọa độ và kích thước tùy chỉnh ($X, Y, W, H$).
- **Thay đổi kích thước (Resize)**: Thu phóng theo tỉ lệ phần trăm (%) với nội suy diện tích `INTER_AREA` hoặc bậc ba `INTER_CUBIC`.

---

### 5. Phân Đoạn Ảnh & Tách Đối Tượng (Segmentation & Object Cutout)
- **Thuật toán phân đoạn nhị phân**:
  - **Ngưỡng thích nghi Gaussian (Adaptive Gaussian Threshold)** với Block Size và hằng số $C$.
  - **Ngưỡng thích nghi Trung bình (Adaptive Mean Threshold)**.
  - **Ngưỡng toàn cục tự động Otsu (Otsu Threshold)**.
  - **Tách theo dải màu sắc HSV (Color Range)**: Hỗ trợ chọn dải Hue, Saturation, Value hoặc các preset màu (Xanh lá, Xanh dương, Đỏ/Cam, Vàng).
- **Xử lý hình thái học (Morphology)**:
  - Phép Mở (**Open**: Erode ➜ Dilate) khử chấm nhiễu nhỏ.
  - Phép Đóng (**Close**: Dilate ➜ Erode) lấp đầy các khoảng trống rỗng trong vật thể.
  - Phép Co (**Erode**) & Phép Giãn (**Dilate**).
- **Bóc tách vật thể & Xóa phông nền**:
  - Tách nền trong suốt (**Transparent PNG** với kênh Alpha RGBA).
  - Tìm đường bao (**Contours**), tính diện tích (Area), chu vi (Perimeter), tỷ lệ khung hình.
  - Đánh số và vẽ bounding box trực tiếp lên ảnh.
  - **Thư viện cắt rời từng vật thể**: Xuất từng vật thể ra ảnh PNG nền trong suốt riêng biệt kèm nút tải nhanh.

---

## 📁 Cấu Trúc Dự Án

```
image-processor/
│── main.py              # Backend FastAPI, định nghĩa toàn bộ API và giải thuật DSP/OpenCV
│── requirements.txt     # Danh sách thư viện Python phụ thuộc
│── run.bat              # Script khởi động nhanh máy chủ và mở trình duyệt web
│── README.md            # Tài liệu hướng dẫn sử dụng và thuyết minh giải thuật
│
├── static/
│   ├── app.js           # Xử lý tương tác giao diện, gọi API, quản lý lịch sử Undo/Redo
│   ├── style.css        # Thiết kế giao diện Dark Mode hiện đại, responsive
│   └── samples/         # Thư mục chứa các ảnh mẫu thử nghiệm
│       ├── sample_geometric.png
│       ├── sample_document.png
│       └── sample_objects.png
│
└── templates/
    └── index.html       # Giao diện HTML semantic của ứng dụng
```

---

## YOLO11n-seg: phân vùng và đếm đồng xu

Ba thuật toán đếm đồng xu được cung cấp trong giao diện và benchmark chính:

1. **YOLO11n-seg**: dự đoán mask từng instance và đếm trực tiếp.
2. **YOLO + Hough + Watershed**: kết hợp học sâu với xử lý ảnh truyền thống; YOLO tạo mặt nạ vùng ứng viên, Hough phát hiện tâm/vành tròn, Watershed tách các vùng chạm nhau.
3. **Hough + Watershed**: pipeline DSP gốc, dùng Hough tìm vòng tròn rồi marker-controlled Watershed phân đoạn và đo kích thước.

Chế độ cũ Otsu + đặc trưng hình dạng vẫn có thể chạy qua API `mode=coins` hoặc benchmark CLI `--methods otsu`, nhưng không thuộc ba phương pháp so sánh chính.

### Pipeline kết hợp YOLO + Hough + Watershed

- Từ các mask YOLO, lấy hợp vùng ứng viên; không cho phép phát hiện ngoài vùng này.
- Tìm đường tròn Hough trên ảnh, chỉ giữ tâm bên trong mask YOLO và đường tròn có tỷ lệ hỗ trợ mặt nạ từ 55% trở lên. Lọc trùng tâm và đường tròn kết cấu quá nhỏ.
- Gán tâm Hough cho mask YOLO (ghép một-một theo độ sâu trong mask). Mask không có marker phù hợp sử dụng cực đại của distance transform làm marker dự phòng.
- Với từng thành phần liên thông, tính distance transform D; thực hiện marker-controlled Watershed trên địa hình âm -D bằng priority flood 8-lân cận, cố định các lõi marker. Với một marker, toàn bộ thành phần là một basin. Với nhiều marker, các basin lan từ tâm theo thứ tự mức ngập tới ranh giới giữa xu.
- Xuất các mask không chồng lấn, số xu và nguồn marker. Confidence của mỗi vùng lai được kế thừa từ mask YOLO có độ giao lớn nhất, không phải xác suất mới do Watershed sinh ra.

Phương pháp này có thể tách một mask YOLO bị gộp thành nhiều đồng dựa vào các tâm Hough. Nó không thể phát hiện đồng xu hoàn toàn nằm ngoài foreground YOLO. Chất lượng đường biên phụ thuộc chất lượng mask/marker; chưa đánh giá mức cải thiện trên ảnh thật.

### Cài đặt và chạy

Khuyến nghị Python 3.11 trong môi trường ảo sạch. Chỉ dùng một phiên bản OpenCV (không cài đồng thời `opencv-python` và `opencv-python-headless`).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-yolo.txt
python main.py
```

Trên Windows, kích hoạt bằng `.venv\Scripts\activate`. Có thể chỉ cài `requirements.txt` để sử dụng DSP và benchmark truyền thống mà không cài PyTorch. Nếu cần GPU, chọn bản PyTorch tương thích với hệ điều hành/thiết bị. Không dùng các pin PyTorch CPU dành riêng cho Windows trong ZIP trên macOS/Linux.

Mở **http://127.0.0.1:8000**, chọn **Phân đoạn → YOLO11n-seg**, **YOLO + Hough + Watershed** hoặc **Hough + Watershed**, điều chỉnh confidence/IoU, tải ảnh và nhấn Thực hiện Phân Đoạn. Giao diện trả về số xu, confidence theo instance, ảnh đánh dấu, mặt nạ và PNG trong suốt từng xu. Chế độ đo đường kính vật lý vẫn thuộc thuật toán Hough + Watershed.

Mô hình `models/coin_yolo11n_seg.pt` là checkpoint đã huấn luyện được chuyển từ ZIP. Mô hình chỉ được tải khi cần; nếu không có trọng số hoặc chưa cài Ultralytics, API trả lỗi 503 thay vì báo nhầm 0 xu. Chỉ sử dụng trọng số đáng tin cậy; API không nhận đường dẫn trọng số từ người dùng.

### Dataset và huấn luyện

| Dataset | Split | Số ảnh | Mục đích |
|---|---|---:|---|
| `data/coin_seg_dataset` | train | 140 | Huấn luyện YOLO |
| `data/coin_seg_dataset` | val | 24 | Validation |
| `data/demo_coins` | test | 8 | Benchmark tổng hợp (không huấn luyện) |
| `data/real_test` | test | 0 | Nơi dành cho tập ảnh thật độc lập |

Ảnh và nhãn polygon class `0: coin` được chuyển nguyên từ ZIP, chỉ sửa các file YAML chứa đường dẫn tuyệt đối Windows. Xem [nguồn gốc dữ liệu và giới hạn](data/README.md). Kiểm tra dữ liệu và huấn luyện:

```bash
python scripts/audit_dataset.py --data data/coin_seg_dataset/data.yaml
python scripts/train_yolo.py --epochs 50 --imgsz 416 --batch 8 --device cpu
```

`train_yolo.py` sử dụng `yolo11n-seg.pt` làm trọng số khởi tạo và xuất checkpoint tốt nhất tại `models/coin_yolo11n_seg.pt`. Dùng `--export models/coin_experiment.pt` để tránh ghi đè checkpoint đã cung cấp. Script `build_and_train_coin_yolo.py --skip-train` cho phép sinh lại dữ liệu từ sprite/ảnh âm; dữ liệu mới mặc định nằm ở `data/coin_seg_generated`, không ghi đè dataset đã đóng gói.

### Benchmark và kiểm thử tự động

Benchmark đo **Pixel IoU, Dice, Instance Precision/Recall/F1, MAE, RMSE, exact-count accuracy và thời gian xử lý/FPS** trên cùng một tập ảnh/nhãn. Ba phương pháp đều dùng pipeline thực tế của ứng dụng, trên cùng tập nhãn ảnh; YOLO và phương pháp kết hợp dùng cùng checkpoint, ngưỡng confidence và IoU. Không tính thời gian truyền dữ liệu PNG/base64 qua trình duyệt vào thời gian suy luận.

```bash
# Benchmark cả 3 phương pháp; CSV/JSON được xuất ra runs/benchmark/
python scripts/run_benchmark.py

# Chạy khi chỉ cài thư viện DSP (chưa cài YOLO)
python scripts/run_benchmark.py --methods hough-watershed
# Baseline Otsu cũ nếu muốn đánh giá thêm:
python scripts/run_benchmark.py --methods otsu

# Test tự động
python -m unittest discover -s tests -v
```

Có nút **Chạy benchmark** trong tab Phân đoạn; nút này chạy trên 8 ảnh demo có nhãn và hiển thị kết quả ngay trên giao diện. Nếu YOLO không khả dụng, bảng vẫn hiển thị Hough + Watershed; hai phương pháp cần YOLO được đánh dấu không khả dụng. CLI trả mã lỗi nếu một phương pháp được yêu cầu không chạy được.

Workflow `.github/workflows/dsp-tests.yml` thực hiện audit dataset, test và chạy benchmark ba phương pháp trên CPU khi push/pull request; các kết quả CSV/JSON được tải dưới dạng artifact.

**Lưu ý thực nghiệm:** ảnh train/validation và 8 ảnh demo đều là tổng hợp. Chưa có bộ test ảnh chụp thật có nhãn độc lập. Không dùng kết quả demo để tuyên bố độ chính xác trên mọi ảnh thật.

### Module mới

```text
src/yolo_seg.py            # Inference, xử lý và lọc instance mask
src/hybrid_coin.py         # YOLO-guided Hough, marker-controlled Watershed
src/evaluation.py          # Metric, Hungarian matching, xuất CSV/JSON
src/benchmark.py           # Benchmark 3 pipeline của ứng dụng
scripts/train_yolo.py      # Fine-tune YOLO11n-seg
scripts/audit_dataset.py   # Audit ảnh, nhãn và polygon
scripts/run_benchmark.py   # CLI benchmark
data/                      # Dataset, nhãn và nguồn sinh dữ liệu
models/                    # Trọng số đã fine-tune
tests/                     # Unit tests và integration tests
.github/workflows/         # CI tự động
```
