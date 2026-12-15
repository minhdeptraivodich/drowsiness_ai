"""Real-time driver drowsiness detection using Dlib 68 landmarks + ResNet18.

Implements the pipeline described in Chapters 4 and 5:
- Webcam capture with cv2.CAP_DSHOW on Windows for low latency
- Dlib HOG face detector + 68-point facial landmark extractor
- Square eye cropping around eye center (prevents aspect-ratio distortion)
- Grayscale -> 3-channel RGB conversion (prevents color domain shift vs MRL dataset)
- Dynamic checkpoint metadata loading (input_size, class_to_idx, mean, std)
- Softmax closed-eye probability display + consecutive-frame alert logic
- Non-blocking alarm via pygame (alarm.wav) with winsound.Beep fallback
"""

from __future__ import annotations

import argparse
import platform
import threading
import time
from pathlib import Path

import cv2
import dlib
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

from model import DEFAULT_INPUT_SIZE, IMAGENET_MEAN, IMAGENET_STD, load_checkpoint

try:
    import pygame
except ImportError:
    pygame = None

try:
    import winsound
except ImportError:
    winsound = None

RIGHT_EYE_POINTS = slice(36, 42)
LEFT_EYE_POINTS = slice(42, 48)


class AlarmPlayer:
    """Asynchronous alarm controller using pygame.mixer or winsound fallback."""

    def __init__(self, alarm_wav: Path | None = None) -> None:
        self._active = False
        self._use_pygame = False
        self._sound = None
        self._beep_stop = threading.Event()
        self._beep_thread: threading.Thread | None = None

        if pygame is not None and alarm_wav is not None and alarm_wav.is_file():
            try:
                pygame.mixer.init()
                self._sound = pygame.mixer.Sound(str(alarm_wav))
                self._use_pygame = True
            except Exception as exc:
                print(f"[WARN] Could not initialize pygame audio ({exc}); using Beep fallback.")

    def _beep_loop(self) -> None:
        while not self._beep_stop.is_set():
            if winsound is not None:
                winsound.Beep(2500, 300)
            time.sleep(0.15)

    def start(self) -> None:
        if self._active:
            return
        self._active = True
        if self._use_pygame and self._sound is not None:
            self._sound.play(loops=-1)
        elif winsound is not None:
            self._beep_stop.clear()
            self._beep_thread = threading.Thread(target=self._beep_loop, daemon=True)
            self._beep_thread.start()

    def stop(self) -> None:
        if not self._active:
            return
        self._active = False
        if self._use_pygame and self._sound is not None:
            self._sound.stop()
        else:
            self._beep_stop.set()

    def close(self) -> None:
        self.stop()
        if self._use_pygame and pygame is not None:
            pygame.mixer.quit()


def crop_eye(
    frame: np.ndarray,
    eye_points: np.ndarray,
    margin_ratio: float = 1.0,
) -> np.ndarray:
    """Crop a square region centered on the eye to avoid aspect-ratio distortion."""
    x_min = int(np.min(eye_points[:, 0]))
    x_max = int(np.max(eye_points[:, 0]))
    y_min = int(np.min(eye_points[:, 1]))
    y_max = int(np.max(eye_points[:, 1]))

    cx = (x_min + x_max) / 2.0
    cy = (y_min + y_max) / 2.0
    eye_w = max(1, x_max - x_min)
    eye_h = max(1, y_max - y_min)
    side = max(eye_w, eye_h) * (1.0 + margin_ratio)
    half = int(round(side / 2.0))

    h, w = frame.shape[:2]
    crop_y1 = max(0, int(round(cy)) - half)
    crop_y2 = min(h, int(round(cy)) + half)
    crop_x1 = max(0, int(round(cx)) - half)
    crop_x2 = min(w, int(round(cx)) + half)
    return frame[crop_y1:crop_y2, crop_x1:crop_x2]


def preprocess_eye_for_mrl(eye_img: np.ndarray) -> np.ndarray:
    """Convert BGR eye crop to grayscale and replicate to 3 RGB channels (matches MRL domain)."""
    if eye_img.ndim == 3 and eye_img.shape[2] == 3:
        gray = cv2.cvtColor(eye_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = eye_img
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def predict_closed_probability(
    eye_img: np.ndarray,
    model: torch.nn.Module,
    transform: transforms.Compose,
    closed_idx: int,
    device: torch.device,
) -> float:
    """Return softmax probability that the cropped eye is closed (0.0 .. 1.0)."""
    if eye_img.size == 0:
        return 0.0

    rgb_gray = preprocess_eye_for_mrl(eye_img)
    input_tensor = transform(rgb_gray).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1)[0]
    return float(probs[closed_idx].item())


def closed_count(previous: int, left: float, right: float, threshold: float) -> int:
    return previous + 1 if left > threshold and right > threshold else 0


def resolve_default_model_path(base_dir: Path) -> Path:
    candidates = [
        base_dir / "models" / "resnet18" / "eye_state.pth",
        base_dir / "eye_model.pth",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Real-time AI drowsiness detection via webcam."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=resolve_default_model_path(base_dir),
        help="Path to ResNet18 checkpoint (.pth).",
    )
    parser.add_argument(
        "--landmarks",
        type=Path,
        default=base_dir / "shape_predictor_68_face_landmarks.dat",
        help="Path to dlib 68 facial landmarks .dat file.",
    )
    parser.add_argument(
        "--alarm",
        type=Path,
        default=base_dir / "alarm.wav",
        help="Optional path to alarm.wav for pygame audio alert.",
    )
    parser.add_argument("--image", type=Path, help="Check a single image without opening a webcam")
    parser.add_argument("--check-camera", action="store_true", help="Read and process one frame without storing it")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument(
        "--closed-threshold",
        type=float,
        default=0.40,
        help="Softmax probability threshold to consider an eye closed (default: 0.40).",
    )
    parser.add_argument(
        "--consec-frames",
        type=int,
        default=5,
        help="Consecutive closed-eye frames required to trigger alert (default: 5).",
    )
    parser.add_argument("--margin-ratio", type=float, default=1.0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if args.consec_frames < 1 or not 0 <= args.closed_threshold <= 1:
        parser.error("Expected a positive frame count and a threshold in [0, 1]")
    if not args.model.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {args.model}\n"
            "Run train.py first or pass --model <path-to-checkpoint.pth>."
        )
    from landmarks import ensure_landmarks
    ensure_landmarks(args.landmarks)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    print(f"[INFO] Dang tai mo hinh tu {args.model} ...")
    model, checkpoint = load_checkpoint(args.model, device=device)

    input_size = int(checkpoint.get("input_size", DEFAULT_INPUT_SIZE))
    class_to_idx = checkpoint.get("class_to_idx", {"open": 0, "closed": 1})
    idx_to_class = {int(v): k for k, v in class_to_idx.items()}
    closed_idx = int(class_to_idx.get("closed", 1))
    mean = checkpoint.get("normalization_mean", IMAGENET_MEAN)
    std = checkpoint.get("normalization_std", IMAGENET_STD)

    print(
        f"[INFO] Thong so Model: Size={input_size}x{input_size}, "
        f"Classes={idx_to_class}"
    )

    transform = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(args.landmarks))
    alarm = AlarmPlayer(args.alarm)

    cap = None
    if args.image is None:
        if platform.system() == "Windows":
            cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
        if cap is None or not cap.isOpened():
            cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            alarm.close()
            raise RuntimeError(f"Could not open camera index {args.camera}")

    counter = 0
    if not args.image and not args.check_camera:
        print("[INFO] Press q to exit.")

    try:
        while True:
            if args.image:
                frame = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError(f"Invalid image: {args.image}")
            else:
                ret, frame = cap.read()
                if not ret:
                    raise RuntimeError("Camera returned no frame")

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = np.ascontiguousarray(gray, dtype=np.uint8)
            faces = detector(gray, 0)

            drowsy_now = False
            status_text = "No face detected"

            if len(faces) > 0:
                face = max(faces, key=lambda r: r.width() * r.height())
                shape = predictor(gray, face)
                coords = np.array(
                    [(shape.part(i).x, shape.part(i).y) for i in range(68)],
                    dtype=np.int32,
                )

                right_eye_pts = coords[RIGHT_EYE_POINTS]
                left_eye_pts = coords[LEFT_EYE_POINTS]

                right_crop = crop_eye(frame, right_eye_pts, margin_ratio=args.margin_ratio)
                left_crop = crop_eye(frame, left_eye_pts, margin_ratio=args.margin_ratio)

                p_left_closed = predict_closed_probability(
                    left_crop, model, transform, closed_idx, device
                )
                p_right_closed = predict_closed_probability(
                    right_crop, model, transform, closed_idx, device
                )

                counter = closed_count(
                    counter, p_left_closed, p_right_closed, args.closed_threshold
                )
                drowsy_now = counter >= args.consec_frames

                cv2.polylines(frame, [cv2.convexHull(left_eye_pts)], True, (0, 255, 0), 1)
                cv2.polylines(frame, [cv2.convexHull(right_eye_pts)], True, (0, 255, 0), 1)

                status_text = (
                    f"L-Close: {p_left_closed * 100:.0f}% | "
                    f"R-Close: {p_right_closed * 100:.0f}% | "
                    f"Frames: {counter}/{args.consec_frames}"
                )
            else:
                counter = 0

            if args.image or args.check_camera:
                print(status_text)
                break

            if drowsy_now:
                alarm.start()
                cv2.putText(
                    frame,
                    "CANH BAO NGU GAT!",
                    (40, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 0, 255),
                    3,
                )
            else:
                alarm.stop()

            cv2.putText(
                frame,
                status_text,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255) if not drowsy_now else (0, 0, 255),
                2,
            )

            cv2.imshow("AI Drowsiness Detection (ResNet18 + Dlib)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        alarm.close()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
