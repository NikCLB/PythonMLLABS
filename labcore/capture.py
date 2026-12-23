"""Capture a dedicated local dashboard, never the user's desktop."""

import csv
import os
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import sync_playwright


def encoder(file, fps):
    return subprocess.Popen(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-y",
            "-f",
            "image2pipe",
            "-framerate",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(file),
        ],
        stdin=subprocess.PIPE,
    )


def browser(p):
    return p.chromium.launch(
        executable_path=os.getenv(
            "CHROME", "C:/Program Files/Google/Chrome/Application/chrome.exe"
        ),
        headless=True,
    )


style = """<meta charset=utf-8><style>
*{box-sizing:border-box}body{background:#101e31;color:#edf6ff;font:24px Segoe UI;margin:46px 62px}
header{color:#55d6bb;letter-spacing:3px;font-weight:600}h1{font-size:44px;margin:22px 0}section{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px}article{background:#1b304a;padding:20px;border-radius:8px;color:#adc3da}b{display:block;color:white;font-size:36px}small{color:#94acc9}footer{margin-top:20px;color:#67d7bf}svg{background:#16293f;margin-top:14px} </style>"""


def capture():
    path = Path("reports/LAB8/telemetry.csv")
    target = Path("videos")
    target.mkdir(exist_ok=True)
    with sync_playwright() as pw:
        b = browser(pw)
        page = b.new_page(viewport={"width": 1280, "height": 720})
        video = encoder(target / "load_x20.mp4", 20)
        seen = 0
        while True:
            if not path.exists():
                time.sleep(1)
                continue
            with path.open() as f:
                rows = list(csv.DictReader(f))
            if len(rows) > seen:
                r = rows[-1]
                seen = len(rows)
                fields = [
                    ("Запросы", "requests"),
                    ("Ответы HTTP 200", "ok"),
                    ("p95, мс", "p95"),
                    ("CPU, %", "cpu"),
                    ("Память, %", "ram"),
                    ("PSI радиуса", "psi"),
                ]
                cards = "".join(
                    f"<article>{k}<b>{float(r[v]):.3f}</b></article>" for k, v in fields
                )
                graphic = ""
                for key, color in [("cpu", "#52d7bb"), ("ram", "#f9bb65")]:
                    points = " ".join(
                        f"{i * 9},{130 - float(z[key]) * 1.2}"
                        for i, z in enumerate(rows[-128:])
                    )
                    graphic += f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>'
                page.set_content(
                    style
                    + f"""<header>03 / ЛР 8 &nbsp; • &nbsp; НАГРУЗКА &nbsp; ×20</header><h1>{r["stage"]} &nbsp; / &nbsp; {float(r["elapsed"]):.0f} с</h1><section>{cards}</section><svg width="1156" height="138">{graphic}</svg><footer>CPU — зелёный &nbsp; / &nbsp; RAM — жёлтый &nbsp; • &nbsp; Отказы {float(r["reject"]):.2%} &nbsp; • &nbsp; {r["rps"]} RPS</footer><small>POST /predict &nbsp; → &nbsp; reports/LAB8/telemetry.csv</small>"""
                )
                video.stdin.write(page.screenshot(type="jpeg", quality=92))
            if seen >= 3299 or (
                seen
                and rows[-1]["stage"] == "rollback"
                and float(rows[-1]["elapsed"]) >= 599
            ):
                break
            time.sleep(0.3)
        video.stdin.close()
        assert video.wait() == 0
        b.close()


if __name__ == "__main__":
    capture()
