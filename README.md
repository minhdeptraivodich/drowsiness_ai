# Hệ thống Cảnh báo Ngủ gật AI (Dlib + ResNet18)

Bộ mã nguồn hoàn chỉnh cho **Hệ thống giám sát và cảnh báo ngủ gật AI** sử dụng **MRL Eye Dataset + ResNet18 + Dlib 68 Landmarks**.

## Kết quả nhận diện thực tế

| Điều kiện ánh sáng | Trạng thái Mở mắt | Trạng thái Nhắm mắt (Cảnh báo ngủ gật) |
| --- | --- | --- |
| **Môi trường đủ sáng** | ![Mở mắt - đủ sáng](assets/bright_open.png) | ![Cảnh báo ngủ gật - đủ sáng](assets/bright_drowsy.png) |
| **Môi trường ánh sáng kém** | ![Mở mắt - ánh sáng kém](assets/lowlight_open.png) | ![Cảnh báo ngủ gật - ánh sáng kém](assets/lowlight_drowsy.png) |

## Cấu trúc thư mục

- `dataset.py` — Lớp `EyeStateDataset` chuẩn hóa nhãn (`open = 0`, `closed = 1`) và kiểm tra dữ liệu.
- `prepare_mrl_dataset.py` — Đọc tập dữ liệu thô MRL Eye Dataset và chia `train/val/test` theo đối tượng (*Subject-based split*).
- `model.py` — Khởi tạo mạng `ResNet18` (2 lớp ngõ ra) và lưu/tải checkpoint kèm metadata (`input_size`, `class_to_idx`, `normalization_mean`, `normalization_std`).
- `train.py` — Huấn luyện và đánh giá mô hình, xuất checkpoint ra `models/resnet18/eye_state.pth`.
- `realtime_detect.py` — Giám sát webcam thời gian thực: cắt vùng mắt hình vuông (`margin_ratio=1.0`), chuyển ảnh xám 3 kênh chống domain shift, hiển thị xác suất Softmax và phát cảnh báo âm thanh đa luồng (`pygame` hoặc `winsound`).
- `assets/` — Ảnh chụp màn hình kết quả nhận diện thực tế trong môi trường đủ sáng và ánh sáng kém.

## Hướng dẫn chạy

### 1. Cài đặt thư viện
```bash
pip install -r requirements.txt
```
*(Nếu dùng Windows và gặp lỗi biên dịch `dlib`, nên dùng Python 3.11 và cài wheel dựng sẵn của `dlib`.)*

### 2. Chuẩn bị dữ liệu MRL Eye Dataset
Tải bộ dữ liệu từ: https://mrl.cs.vsb.cz/eyedataset.html, giải nén và chạy:
```bash
python prepare_mrl_dataset.py --raw-dir <duong_dan_thu_muc_MRL_goc>
```
Lệnh sẽ tạo cấu trúc `data/mrl/{train,val,test}/{open,closed}`.

### 3. Huấn luyện mô hình ResNet18
```bash
python train.py --epochs 1 --batch-size 32
```
Checkpoint sau khi huấn luyện được lưu tại `models/resnet18/eye_state.pth`.

### 4. Chạy nhận diện ngủ gật thời gian thực
Tải tệp `shape_predictor_68_face_landmarks.dat` (mô hình 68 điểm khuôn mặt của Dlib) đặt vào thư mục dự án (tùy chọn thêm file âm thanh `alarm.wav`), rồi chạy:
```bash
python realtime_detect.py
```
Nhấn phím `q` để thoát.
