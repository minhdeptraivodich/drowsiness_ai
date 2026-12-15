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

ResNet18 được tinh chỉnh trong 1 epoch trên CPU với ảnh mắt 64 × 64, chuẩn hóa theo ImageNet. Mỗi người chỉ xuất hiện trong một tập. Mô hình phân loại đúng **10.261/10.516 ảnh test (97,58%)**.

| Tập MRL | Số người | Số ảnh | Accuracy | Loss |
| --- | ---: | ---: | ---: | ---: |
| Train | 25 | 69.872 | 98,25% | 0,04794 |
| Validation | 5 | 4.510 | 96,78% | 0,07868 |
| Test | 7 | 10.516 | 97,58% | 0,07059 |

![Accuracy tăng từ 92,47% lên 98,25% và loss giảm từ 0,17972 xuống 0,04794](results/training.svg)

Biểu đồ thể hiện giá trị tích lũy từ đầu epoch, ghi mỗi 50 bước và tại bước cuối (1.092). [Tải dữ liệu CSV](results/training.csv) · [Xem nhật ký huấn luyện](results/training.log)

### Kết quả trên tập test

Với lớp nhắm mắt, precision đạt **98,54%**, recall **98,49%** và F1 **98,52%**.

| Nhãn thật trên tập test | Dự đoán mở | Dự đoán nhắm |
| --- | ---: | ---: |
| Mở | 1.795 | 125 |
| Nhắm | 130 | 8.466 |

Để kiểm tra lại trên tập test sau khi tải ZIP, chạy lệnh sau.

```powershell
.\.venv\Scripts\python.exe train.py --archive data/mrl.zip --evaluate models/resnet18/eye_state.pth
```

Các chỉ số đo phân loại từng ảnh mắt trên MRL. Độ chính xác cảnh báo ngủ gật qua webcam và độ trễ từ lúc nhắm mắt đến khi phát còi cần thử nghiệm riêng.

## Thử mô hình mới trên 4 ảnh từ báo cáo

Bảng dưới ghi xác suất nhắm của từng mắt khi chạy lại bằng mô hình trong kho. Các con số in sẵn trên ảnh thuộc lần chạy trong báo cáo gốc.

| Ảnh | Mắt trái | Mắt phải | Dự đoán ở ngưỡng 40% |
| --- | ---: | ---: | --- |
| [Đủ sáng, mở mắt](assets/bright_open.png) | 3% | 1% | Mở |
| [Đủ sáng, nhắm mắt](assets/bright_drowsy.png) | 79% | 57% | Nhắm |
| [Thiếu sáng, mở mắt](assets/lowlight_open.png) | 23% | 26% | Mở |
| [Thiếu sáng, nhắm mắt](assets/lowlight_drowsy.png) | 93% | 88% | Nhắm |

Khi lặp ảnh nhắm mắt đủ sáng 5 lần liên tiếp, chương trình gọi hàm cảnh báo một lần trong thử nghiệm mô phỏng. Webcam đọc được một khung hình nhưng không tìm thấy khuôn mặt, nên chưa xác minh được cảnh báo trực tiếp trên người thật.

| Ánh sáng | Mở mắt | Nhắm mắt |
| --- | --- | --- |
| Đủ sáng | ![Mở mắt](assets/bright_open.png) | ![Nhắm mắt](assets/bright_drowsy.png) |
| Yếu | ![Mở mắt](assets/lowlight_open.png) | ![Nhắm mắt](assets/lowlight_drowsy.png) |
