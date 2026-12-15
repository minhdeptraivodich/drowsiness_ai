# Cảnh báo nhắm mắt kéo dài qua webcam

Dlib định vị hai mắt trên khuôn mặt lớn nhất trong khung hình. ResNet18 ước tính xác suất nhắm của từng mắt. Khi cả hai xác suất vượt 40% trong 5 khung hình liên tiếp, chương trình hiện cảnh báo và phát âm thanh trên Windows. Bộ đếm trở về 0 khi mất khuôn mặt hoặc một mắt không vượt ngưỡng.

**Dùng thử với mô hình có sẵn.** Kho mã chứa [trọng số ResNet18](models/resnet18/eye_state.pth). Lần chạy đầu cần Internet để tải mô hình 68 điểm khuôn mặt của Dlib (64 MB). Chương trình kiểm tra SHA-256, giải nén và lưu tệp cho các lần sau. Không cần tải bộ ảnh MRL để chạy thử.

Đây là bản thử nghiệm phục vụ học tập. Số khung hình không tương ứng với một thời gian cố định. Ánh sáng, kính, góc mặt và chớp mắt có thể gây báo sai. Không dựa vào chương trình để quyết định có thể tiếp tục lái xe hay không.

## Chạy trên Windows 64-bit với Python 3.13

Mở PowerShell. Nếu dùng **Code → Download ZIP**, giải nén và mở PowerShell tại thư mục có `realtime_detect.py`, rồi bỏ qua hai lệnh Git.

```powershell
git clone https://github.com/minhdeptraivodich/drowsiness_ai.git
cd drowsiness_ai
```

Tạo môi trường riêng và cài thư viện một lần. Gói `dlib-bin` cung cấp module `dlib` biên dịch sẵn. Nếu dùng nhiều bản Python, có thể thay `python` ở lệnh đầu bằng `py -3.13`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
```

### Thử bằng ảnh có sẵn

```powershell
.\.venv\Scripts\python.exe realtime_detect.py --image assets/bright_open.png
```

Khi tìm thấy mặt, PowerShell hiện `L-Close` và `R-Close` cho hai mắt. Thay đường dẫn bằng ảnh khác để thử. Chế độ ảnh đơn không phát còi.

### Bật webcam

```powershell
.\.venv\Scripts\python.exe realtime_detect.py
```

Nhấn **Q** trong cửa sổ webcam để thoát. Nếu camera đang bận, đóng ứng dụng khác, kiểm tra quyền camera của Windows hoặc thêm `--camera 1`. Dùng `--check-camera` để xử lý một khung hình rồi thoát. Chương trình xử lý cục bộ và không lưu video.

- Đặt `alarm.wav` cạnh script để thay tiếng bíp mặc định của Windows.
- Thử `--closed-threshold 0.6 --consec-frames 10` nếu hay báo khi chớp mắt.
- Nếu tải Dlib thất bại, [tải tệp .bz2](https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2), giải nén thành `shape_predictor_68_face_landmarks.dat` cạnh script rồi chạy lại. Xem [điều kiện sử dụng mô hình và dữ liệu iBUG](https://github.com/davisking/dlib-models) trước khi sử dụng thương mại.
- Kiểm tra mô hình và logic đếm ngoại tuyến bằng `.\.venv\Scripts\python.exe -m unittest -v`.

## Huấn luyện lại (tùy chọn)

Tải [MRL Eye Dataset](https://mrl.cs.vsb.cz/eyedataset.html) theo điều kiện của tác giả. Các lệnh dưới đây đọc trực tiếp [bản ZIP năm 2018](https://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip) và lưu kết quả vào tệp riêng. Lần đầu TorchVision cần tải trọng số ImageNet.

```powershell
New-Item -ItemType Directory -Force data
curl.exe -fL --retry 3 https://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip -o data/mrl.zip
.\.venv\Scripts\python.exe train.py --archive data/mrl.zip --epochs 1 --batch-size 64 --input-size 64 --output models/resnet18/new.pth
.\.venv\Scripts\python.exe realtime_detect.py --model models/resnet18/new.pth
```

Với dữ liệu đã giải nén, dùng `prepare_mrl_dataset.py --raw-dir "duong_dan_MRL"` rồi chạy lệnh huấn luyện ở trên sau khi bỏ `--archive data/mrl.zip`. Giữ nguyên tên ảnh gốc. Cả hai cách đều chia theo người với seed 42.

## Đánh giá mô hình đi kèm

ResNet18 được tinh chỉnh trên ảnh mắt 64 × 64, chuẩn hóa theo ImageNet. Trong 84.898 ảnh từ 37 người, tập huấn luyện có 69.872 ảnh của 25 người, tập validation có 4.510 ảnh của 5 người và tập test có 10.516 ảnh của 7 người khác.

Sau 1 epoch trên CPU, accuracy đạt **96,78% trên validation** và **97,58% trên test** (10.261 dự đoán đúng). Với lớp nhắm mắt, precision đạt **98,54%**, recall **98,49%** và F1 **98,52%**.

| Nhãn thật trên tập test | Dự đoán mở | Dự đoán nhắm |
| --- | ---: | ---: |
| Mở | 1.795 | 125 |
| Nhắm | 130 | 8.466 |

Để kiểm tra lại trên tập test sau khi tải ZIP, chạy lệnh sau.

```powershell
.\.venv\Scripts\python.exe train.py --archive data/mrl.zip --evaluate models/resnet18/eye_state.pth
```

Các chỉ số đo phân loại từng ảnh mắt trên MRL. Độ chính xác cảnh báo ngủ gật qua webcam và độ trễ từ lúc nhắm mắt đến khi phát còi cần thử nghiệm riêng.

## Ảnh minh họa từ báo cáo gốc

Bản dựng lại dựa trên báo cáo về cảnh báo ngủ gật. Các ảnh dưới đây được trích từ báo cáo và có sẵn chữ hiển thị của chương trình ban đầu.

| Ánh sáng | Mở mắt | Nhắm mắt |
| --- | --- | --- |
| Đủ sáng | ![Mở mắt](assets/bright_open.png) | ![Nhắm mắt](assets/bright_drowsy.png) |
| Yếu | ![Mở mắt](assets/lowlight_open.png) | ![Nhắm mắt](assets/lowlight_drowsy.png) |
