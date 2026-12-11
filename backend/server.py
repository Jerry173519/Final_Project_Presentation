"""安心找物後端：攝影機偵測、查詢 API，並提供 Flutter 網頁。

在 smart_item_locator 資料夾執行：
    python backend/server.py                  開內建攝影機（預設 0 號）
    python backend/server.py --show           另外開視窗顯示辨識框與左／中／右分界線
    python backend/server.py --source demo.mp4  用影片檔代替攝影機
    python backend/server.py --no-camera      只提供查詢，不開鏡頭（開發前端用）

手機與筆電連同一個 Wi-Fi，用手機開啟啟動時印出的 http://<筆電IP>:8000 即可。
"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from camera import CameraStatus
from store import Store
from tracker import ITEMS, ZONES, Tracker

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent
DEFAULT_WEIGHTS = PROJECT_DIR / 'YOLO' / 'runs' / 'nano640' / 'weights' / 'best.pt'
DEFAULT_WEB_DIR = PROJECT_DIR / 'build' / 'web'
DEFAULT_DATA_DIR = BACKEND_DIR / 'data'
DEFAULT_ZONE_LABELS = ('畫面左側', '畫面中間', '畫面右側')

_MISSING_WEB = """<!doctype html><meta charset="utf-8"><title>安心找物</title>
<p>後端已啟動，但還沒有前端網頁。請在 smart_item_locator 資料夾執行
<code>flutter build web --no-web-resources-cdn</code>，再重新啟動後端。</p>
<p>查詢 API：<a href="/api/items/glasses/latest">/api/items/glasses/latest</a></p>"""


def create_app(
    store: Store,
    *,
    status: CameraStatus | None = None,
    web_dir: Path | None = None,
    zone_labels: tuple[str, str, str] = DEFAULT_ZONE_LABELS,
) -> FastAPI:
    app = FastAPI(title='Smart Item Locator', docs_url='/api/docs', openapi_url='/api/openapi.json', redoc_url=None)
    # `flutter run -d chrome` 開發時，網頁和 API 在不同 port，需要允許跨來源讀取。
    # API 只提供讀取，不收任何寫入。
    app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['GET'])
    labels = dict(zip(ZONES, zone_labels))

    @app.middleware('http')
    async def no_store_for_api(request: Request, call_next):
        response = await call_next(request)
        if request.url.path.startswith('/api/'):
            response.headers['Cache-Control'] = 'no-store'  # 每次查詢都拿最新紀錄
        return response

    @app.get('/api/health')
    def health() -> dict:
        camera = status.as_dict() if status else {'state': 'disabled'}
        return {'ok': True, 'camera': camera, 'items': list(ITEMS)}

    @app.get('/api/items/{item}/latest')
    def latest(item: str) -> dict:
        if item not in ITEMS:
            # 不能回成「查無紀錄」，否則前端打錯網址也會被當成沒看到物品。
            raise HTTPException(status_code=404, detail=f'unknown item: {item}')
        record = store.latest(item)
        if record is None:
            return {'found': False, 'item': item}
        return {
            'found': True,
            'item': item,
            'last_seen': record['seen_at'].isoformat(timespec='seconds'),
            'zone': record['zone'],
            'location': labels.get(record['zone'], record['zone']),
            'confidence': round(record['confidence'], 3),
            'image_url': f'/snapshots/{record["snapshot"]}',
        }

    app.mount('/snapshots', StaticFiles(directory=store.snapshot_dir), name='snapshots')
    if web_dir is not None and (web_dir / 'index.html').is_file():
        app.mount('/', StaticFiles(directory=web_dir, html=True), name='web')
    else:

        @app.get('/', response_class=HTMLResponse)
        def missing_web() -> str:
            return _MISSING_WEB

    return app


def lan_address() -> str | None:
    """找出筆電在區域網路上的 IP（UDP connect 不會真的送出封包）。"""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(('10.255.255.255', 1))
        return sock.getsockname()[0]
    except OSError:
        return None
    finally:
        sock.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description='安心找物後端：攝影機偵測＋查詢 API')
    p.add_argument('--source', default='0', help='攝影機編號（0 為內建鏡頭）或影片檔路徑')
    p.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument('--imgsz', type=int, default=640)
    # 比 webcam.py 的 0.25 高：記錯位置比沒更新更容易誤導使用者。物品常偵測不到時可調低。
    p.add_argument('--conf', type=float, default=0.4, help='YOLO 信心門檻，低於此值不記錄')
    p.add_argument('--device', help='預設有 CUDA 用 0，否則 cpu；Mac 可試 mps')
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--confirm-frames', type=int, default=3, help='同一區域連續偵測幾張才記錄')
    p.add_argument('--save-interval', type=float, default=2.0, help='物品留在原處時，每幾秒更新一次紀錄')
    p.add_argument('--zone-labels', default=','.join(DEFAULT_ZONE_LABELS), help='左,中,右 三區在 App 上顯示的名稱')
    p.add_argument('--data-dir', type=Path, default=DEFAULT_DATA_DIR, help='SQLite 與截圖存放位置')
    p.add_argument('--web-dir', type=Path, default=DEFAULT_WEB_DIR, help='flutter build web 的輸出資料夾')
    p.add_argument('--host', default='0.0.0.0')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--show', action='store_true', help='開視窗顯示辨識框')
    p.add_argument('--no-camera', action='store_true', help='不開鏡頭，只提供查詢')
    p.add_argument('--reset', action='store_true', help='啟動前清除所有舊紀錄')
    args = p.parse_args(argv)
    labels = tuple(label.strip() for label in args.zone_labels.split(','))
    if len(labels) != 3 or not all(labels):
        p.error('--zone-labels 需要剛好三個名稱，以逗號分隔，例如 桌面左側,桌面中間,桌面右側')
    args.zone_labels = labels
    return args


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    # 輸出導到檔案或 VS Code 時也立刻顯示；Windows 主控台遇到無法顯示的字元時用 ? 代替。
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(line_buffering=True, errors='replace')
    args = parse_args(argv)
    store = Store(args.data_dir)
    if args.reset:
        store.clear()
        print('已清除舊紀錄。')

    status = None if args.no_camera else CameraStatus()
    # 先啟動網頁：就算鏡頭或模型出問題，網頁和既有紀錄仍然可以開啟，錯誤原因也看得到。
    app = create_app(store, status=status, web_dir=args.web_dir, zone_labels=args.zone_labels)
    server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, log_level='warning'))
    thread = threading.Thread(target=server.run, name='api-server', daemon=True)
    thread.start()
    while not server.started and thread.is_alive():
        time.sleep(0.05)
    if not server.started:
        print(f'網頁伺服器無法啟動，port {args.port} 可能已被占用（是否已經開著另一個 server.py？）。', file=sys.stderr)
        return 1

    if not (args.web_dir / 'index.html').is_file():
        print(f'注意：找不到前端網頁 {args.web_dir}，請先執行 flutter build web --no-web-resources-cdn')
    print(f'本機開啟：http://localhost:{args.port}')
    if args.host in ('127.0.0.1', 'localhost', '::1'):
        print('目前只有這台電腦能開啟（--host 127.0.0.1），手機無法連線。')
    elif ip := lan_address():
        print(f'手機開啟：http://{ip}:{args.port}（手機與筆電需連同一個 Wi-Fi）')
    print('這個視窗要一直開著，網頁才打得開。按 Ctrl+C 結束。' + (' 在辨識視窗按 q 也可以結束。' if args.show else ''))

    stop = threading.Event()
    try:
        if status is not None:
            _run_detection(args, store, status, stop)
        while thread.is_alive() and not stop.is_set():
            thread.join(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.should_exit = True
        thread.join(timeout=5)
    print('已結束。')
    return 0


def _run_detection(args: argparse.Namespace, store: Store, status: CameraStatus, stop: threading.Event) -> None:
    """載入模型、開鏡頭並持續偵測。失敗時只印出原因，網頁與查詢照常提供。"""
    from camera import Detector, open_source, run_camera

    print(f'載入模型：{args.weights}')
    try:
        detector = Detector(args.weights, imgsz=args.imgsz, conf=args.conf, device=args.device)
        cap, is_camera = open_source(args.source, width=args.width, height=args.height)
    except (OSError, RuntimeError, ValueError) as exc:
        status.state = 'error'
        status.error = str(exc)
        print(f'\n攝影機或模型啟動失敗：{exc}', file=sys.stderr)
        print('網頁仍可開啟，但不會產生新紀錄。修正後按 Ctrl+C，再重新執行。', file=sys.stderr)
        return
    print(f'裝置：{detector.device}；畫面來源：{args.source}')
    tracker = Tracker(confirm_frames=args.confirm_frames, save_interval=args.save_interval)
    try:
        run_camera(detector, cap, is_camera, tracker, store, status, stop, show=args.show)
    except RuntimeError as exc:
        print(f'攝影機停止：{exc}。查詢功能仍可使用，只是不會再更新紀錄。', file=sys.stderr)
    if status.state == 'finished' and not stop.is_set():
        print('影片已播完，查詢功能繼續提供，按 Ctrl+C 結束。')


if __name__ == '__main__':
    sys.exit(main())
