"""攝影機 → YOLO → Tracker → Store 的偵測迴圈。

YOLO 的推論設定沿用 YOLO/detect.py（imgsz、conf、rect、CUDA 時用 FP16），
權重直接讀模型組訓練好的 YOLO/runs/nano640/weights/best.pt。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from store import Store
from tracker import ITEMS, ZONES, Detection, Tracker


@dataclass
class CameraStatus:
    state: str = 'starting'  # starting / running / finished / error
    fps: float = 0.0
    frames: int = 0
    error: str | None = None

    def as_dict(self) -> dict:
        return {'state': self.state, 'fps': round(self.fps, 1), 'frames': self.frames, 'error': self.error}


class Detector:
    def __init__(self, weights: Path, *, imgsz: int = 640, conf: float = 0.25, device: str | None = None) -> None:
        import torch
        from ultralytics import YOLO

        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f'找不到模型權重：{weights}')
        self.model = YOLO(str(weights))
        names = self.model.names
        if isinstance(names, dict):
            names = [names[i] for i in range(len(names))]
        if tuple(names) != ITEMS:
            raise ValueError(f'模型類別 {list(names)} 和系統預期的 {list(ITEMS)} 不同，請確認權重檔。')
        cuda = torch.cuda.is_available()
        self.device = device if device is not None else ('0' if cuda else 'cpu')
        self.options = dict(imgsz=imgsz, conf=conf, device=self.device, rect=True, verbose=False)
        if cuda and self.device not in ('cpu', 'mps'):
            # GPU 用 FP16。新版 ultralytics 改用 quantize，舊版用 half；CPU 不傳，避免每張畫面印警告。
            from ultralytics.cfg import DEFAULT_CFG_DICT

            if 'quantize' in DEFAULT_CFG_DICT:
                self.options['quantize'] = 16
            else:
                self.options['half'] = True

    def detect(self, frame):
        result = self.model.predict(frame, **self.options)[0]
        detections = [
            Detection(result.names[int(cls)], float(score), (x1, y1, x2, y2))
            for x1, y1, x2, y2, score, cls in result.boxes.data.cpu().tolist()
        ]
        return detections, result


def open_source(source: str, *, width: int, height: int):
    """source 是數字就開攝影機（0 是內建鏡頭），否則當成影片檔路徑。"""
    import cv2

    is_camera = source.isdigit()
    cap = cv2.VideoCapture(int(source) if is_camera else source)
    if is_camera:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        if is_camera:
            raise RuntimeError(
                f'無法開啟攝影機 {source}。請確認沒有其他程式正在使用鏡頭；'
                'macOS 需在「系統設定 > 隱私權與安全性 > 相機」允許執行這個指令的 App'
                '（終端機、VS Code 等）使用相機，允許後重新執行。'
            )
        raise RuntimeError(f'無法開啟影片：{source}')
    return cap, is_camera


def run_camera(
    detector: Detector,
    cap,
    is_camera: bool,
    tracker: Tracker,
    store: Store,
    status: CameraStatus,
    stop: threading.Event,
    *,
    show: bool = False,
) -> None:
    import cv2

    logged_zone: dict[str, str] = {}
    failures = 0
    last = time.perf_counter()
    status.state = 'running'
    try:
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                if not is_camera:
                    status.state = 'finished'
                    return
                failures += 1
                if failures > 50:  # 約數秒都讀不到畫面：鏡頭被拔掉或被其他程式占用
                    raise RuntimeError('攝影機持續讀不到畫面')
                time.sleep(0.1)
                continue
            failures = 0
            if status.frames == 0:
                print(f'畫面尺寸：{frame.shape[1]}x{frame.shape[0]}')

            detections, result = detector.detect(frame)
            now = datetime.now().astimezone()
            for sighting in tracker.update(detections, frame.shape[1], now):
                store.save(sighting, frame)
                if logged_zone.get(sighting.item) != sighting.zone:
                    logged_zone[sighting.item] = sighting.zone
                    print(f'{now:%H:%M:%S}  {sighting.item:<8} {sighting.zone:<6} conf={sighting.confidence:.2f}')

            tick = time.perf_counter()
            rate = 1 / max(tick - last, 1e-6)
            last = tick
            status.fps = rate if status.frames < 2 else 0.9 * status.fps + 0.1 * rate
            status.frames += 1

            if show:
                view = result.plot()
                h, w = view.shape[:2]
                for i in (1, 2):  # 左／中／右分界線
                    cv2.line(view, (w * i // 3, 0), (w * i // 3, h), (200, 200, 200), 1)
                for i, zone in enumerate(ZONES):
                    cv2.putText(view, zone, (w * i // 3 + 10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
                cv2.putText(view, f'FPS {status.fps:.1f}', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.imshow('Smart Item Locator (q to quit)', view)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    stop.set()
    except Exception as exc:
        status.state = 'error'
        status.error = str(exc)
        raise
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()
    status.state = 'finished'
