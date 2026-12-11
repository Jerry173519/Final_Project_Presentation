"""SQLite 紀錄與截圖存放。

每種物品只保留一筆「最後出現」紀錄（item 為主鍵），截圖也只保留最新一張，
所以長時間執行也不會讓資料庫或硬碟一直變大。

截圖檔名帶有時間（例如 glasses_20261201T143005123456.jpg），
這樣網址每次都不同，手機瀏覽器不會顯示快取的舊圖；
Windows 上也不會因為舊檔正被讀取而無法覆寫。
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np

from tracker import Sighting

_SCHEMA = """
CREATE TABLE IF NOT EXISTS last_seen (
    item       TEXT PRIMARY KEY,
    seen_at    TEXT NOT NULL,   -- ISO 8601，含時區
    zone       TEXT NOT NULL,   -- left / center / right
    confidence REAL NOT NULL,
    bbox       TEXT NOT NULL,   -- JSON [x1, y1, x2, y2]
    snapshot   TEXT NOT NULL    -- snapshots/ 底下的檔名
)
"""


class Store:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.snapshot_dir = self.data_dir / 'snapshots'
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / 'locator.db'
        self._write_lock = threading.Lock()
        with self._connect() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute(_SCHEMA)
        self.remove_orphan_snapshots()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # 每次操作開新連線並在用完後關閉：攝影機執行緒寫入、網頁伺服器讀取，彼此不共用連線。
        db = sqlite3.connect(self.db_path, timeout=5)
        db.row_factory = sqlite3.Row
        try:
            with db:  # 成功就 commit，出錯就 rollback
                yield db
        finally:
            db.close()

    def save(self, sighting: Sighting, frame: np.ndarray, *, max_width: int = 1280) -> str:
        """存截圖並更新該物品的最後紀錄，回傳截圖檔名。"""
        name = f'{sighting.item}_{sighting.seen_at.strftime("%Y%m%dT%H%M%S%f")}.jpg'
        with self._write_lock:
            _write_snapshot(self.snapshot_dir / name, frame, sighting.bbox, max_width)
            with self._connect() as db:
                old = db.execute(
                    'SELECT snapshot FROM last_seen WHERE item = ?', (sighting.item,)
                ).fetchone()
                db.execute(
                    'INSERT OR REPLACE INTO last_seen '
                    '(item, seen_at, zone, confidence, bbox, snapshot) VALUES (?, ?, ?, ?, ?, ?)',
                    (
                        sighting.item,
                        sighting.seen_at.isoformat(timespec='seconds'),
                        sighting.zone,
                        float(sighting.confidence),
                        json.dumps([round(v, 1) for v in sighting.bbox]),
                        name,
                    ),
                )
            if old and old['snapshot'] != name:
                _remove_quietly(self.snapshot_dir / old['snapshot'])
        return name

    def latest(self, item: str) -> dict | None:
        with self._connect() as db:
            row = db.execute('SELECT * FROM last_seen WHERE item = ?', (item,)).fetchone()
        if row is None:
            return None
        return {
            'item': row['item'],
            'seen_at': datetime.fromisoformat(row['seen_at']),
            'zone': row['zone'],
            'confidence': row['confidence'],
            'bbox': json.loads(row['bbox']),
            'snapshot': row['snapshot'],
        }

    def clear(self) -> None:
        with self._write_lock:
            with self._connect() as db:
                db.execute('DELETE FROM last_seen')
            self.remove_orphan_snapshots()

    def remove_orphan_snapshots(self) -> None:
        """刪掉資料庫沒有用到的截圖（例如上次被 Windows 鎖住而沒刪成功的舊檔）。"""
        with self._connect() as db:
            used = {row['snapshot'] for row in db.execute('SELECT snapshot FROM last_seen')}
        for path in self.snapshot_dir.glob('*.jpg'):
            if path.name not in used:
                _remove_quietly(path)


def _write_snapshot(path: Path, frame: np.ndarray, bbox, max_width: int) -> None:
    import cv2

    view = frame.copy()
    height, width = view.shape[:2]
    # 框往外放大一些：小物品在整個畫面裡很小，緊貼的框不容易看到。
    x1, y1, x2, y2 = bbox
    pad_x = (x2 - x1) * 0.2 + 10
    pad_y = (y2 - y1) * 0.2 + 10
    x1, y1 = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
    x2, y2 = min(width - 1, int(x2 + pad_x)), min(height - 1, int(y2 + pad_y))
    thickness = max(4, width // 110)  # 縮到手機畫面上仍看得清楚
    # 深色外框＋亮綠內框：在深色或淺色桌面上都看得清楚。
    cv2.rectangle(view, (x1, y1), (x2, y2), (20, 20, 20), thickness + 4)
    cv2.rectangle(view, (x1, y1), (x2, y2), (90, 220, 120), thickness)
    if view.shape[1] > max_width:
        scale = max_width / view.shape[1]
        view = cv2.resize(view, (max_width, round(view.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode('.jpg', view, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError(f'Cannot encode snapshot: {path.name}')
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(encoded.tobytes())
    tmp.replace(path)


def _remove_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass  # Windows 上檔案可能正被讀取；下次啟動時會再清一次。
