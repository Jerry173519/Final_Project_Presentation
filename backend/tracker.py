"""把每張畫面的 YOLO 偵測結果，轉成「物品最後出現在哪裡」的紀錄。

這個檔案只有判斷邏輯，不需要攝影機、模型或資料庫，可以單獨測試。

規則（對應系統提案第 7、13 頁）：
- 物品框的中心點落在畫面寬度的左 1/3、中 1/3、右 1/3，分別記成 left / center / right。
- 同一物品要在同一區域「連續」偵測到 confirm_frames 張畫面才算數，避免一閃而過的誤判。
  中間偶爾漏掉 grace_frames 張以內不算中斷，因為 YOLO 對同一物品的偵測常會時有時無。
- 確認後，區域改變時立刻存一筆；同一區域則每 save_interval 秒更新一次時間與截圖。
- 同一張畫面裡有多個同類物品（例如兩支遙控器）時，只取信心分數最高的那個。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

# 順序與 YOLO 訓練時的類別編號一致（YOLO/config.yaml）。
ITEMS: tuple[str, ...] = ('phone', 'key', 'remote', 'glasses', 'wallet')
ZONES: tuple[str, ...] = ('left', 'center', 'right')


@dataclass(frozen=True)
class Detection:
    item: str
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2（像素）

    @property
    def center_x(self) -> float:
        return (self.bbox[0] + self.bbox[2]) / 2


@dataclass(frozen=True)
class Sighting:
    """一筆要寫進資料庫的「最後出現」紀錄。"""

    item: str
    zone: str
    confidence: float
    bbox: tuple[float, float, float, float]
    seen_at: datetime


def zone_of(center_x: float, frame_width: int) -> str:
    if frame_width <= 0:
        raise ValueError('frame_width must be positive')
    ratio = min(max(center_x / frame_width, 0.0), 1.0)
    if ratio < 1 / 3:
        return 'left'
    if ratio < 2 / 3:
        return 'center'
    return 'right'


@dataclass
class _ItemState:
    zone: str | None = None
    streak: int = 0
    missed: int = 0
    saved_zone: str | None = None
    saved_at: datetime | None = None


class Tracker:
    def __init__(
        self,
        items: tuple[str, ...] = ITEMS,
        *,
        confirm_frames: int = 3,
        grace_frames: int = 2,
        save_interval: float = 2.0,
    ) -> None:
        if confirm_frames < 1:
            raise ValueError('confirm_frames must be at least 1')
        if grace_frames < 0 or save_interval < 0:
            raise ValueError('grace_frames and save_interval must not be negative')
        self.items = items
        self.confirm_frames = confirm_frames
        self.grace_frames = grace_frames
        self.save_interval = save_interval
        self._states = {item: _ItemState() for item in items}

    def update(
        self,
        detections: list[Detection],
        frame_width: int,
        now: datetime,
    ) -> list[Sighting]:
        best: dict[str, Detection] = {}
        for det in detections:
            if det.item in self._states and (
                det.item not in best or det.confidence > best[det.item].confidence
            ):
                best[det.item] = det

        sightings: list[Sighting] = []
        for item, state in self._states.items():
            det = best.get(item)
            if det is None:
                state.missed += 1
                if state.missed > self.grace_frames:
                    state.zone = None
                    state.streak = 0
                continue

            state.missed = 0
            zone = zone_of(det.center_x, frame_width)
            if zone == state.zone:
                state.streak += 1
            else:
                state.zone = zone
                state.streak = 1
            if state.streak < self.confirm_frames:
                continue

            due = (
                state.saved_at is None
                or state.saved_zone != zone
                or (now - state.saved_at).total_seconds() >= self.save_interval
            )
            if due:
                state.saved_zone = zone
                state.saved_at = now
                sightings.append(Sighting(item, zone, det.confidence, det.bbox, now))
        return sightings
