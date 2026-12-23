"""Capture live screenshots of the running FRAUDSCOPE Streamlit Workbench (Tab 1 & Tab 2).

Starts Streamlit headlessly on a local port, drives Headless Chrome over CDP to capture
Tab 1 (Benchmarks) and Tab 2 (Live Alert Inspector with TreeSHAP Waterfall & Precedents),
composes a crisp 2-panel figure at docs/figures/fig10_streamlit_workbench.png, and stops
both processes cleanly.
"""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import websocket

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fraudscope.config import DOCS_DIR  # noqa: E402

FIG_DIR = DOCS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _wait_http(url: str, timeout: float = 30.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for {url}")


def _cdp_call(ws, msg_id: int, method: str, params: dict | None = None) -> dict:
    payload = {"id": msg_id, "method": method, "params": params or {}}
    ws.send(json.dumps(payload))
    while True:
        raw = ws.recv()
        data = json.loads(raw)
        if data.get("id") == msg_id:
            return data


def _compose_two_panel(img1_path: Path, img2_path: Path, out_path: Path) -> None:
    im1 = Image.open(img1_path).convert("RGB")
    im2 = Image.open(img2_path).convert("RGB")

    # Normalize width to 1360px
    target_w = 1360
    im1 = im1.resize((target_w, int(im1.height * target_w / im1.width)), Image.Resampling.LANCZOS)
    im2 = im2.resize((target_w, int(im2.height * target_w / im2.width)), Image.Resampling.LANCZOS)

    pad = 24
    hdr_h = 38
    total_h = pad + hdr_h + im1.height + pad + hdr_h + im2.height + pad
    canvas = Image.new("RGB", (target_w + 2 * pad, total_h), "#FFFFFF")
    draw = ImageDraw.Draw(canvas)
    font = None
    for font_path in (r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\arial.ttf"):
        if Path(font_path).exists():
            font = ImageFont.truetype(font_path, 16)
            break

    # Panel (a)
    y1 = pad
    draw.rectangle([pad, y1, pad + target_w, y1 + hdr_h], fill="#0F294A")
    draw.text(
        (pad + 14, y1 + 9),
        "(a) Live Streamlit Workbench | Tab 1: PaySim 6.36M, 15k Multi-Typology & RQ2 Retrieval Benchmarks",
        fill="#FFFFFF",
        font=font,
    )
    canvas.paste(im1, (pad, y1 + hdr_h))
    draw.rectangle([pad, y1, pad + target_w, y1 + hdr_h + im1.height], outline="#CBD5E1", width=2)

    # Panel (b)
    y2 = y1 + hdr_h + im1.height + pad
    draw.rectangle([pad, y2, pad + target_w, y2 + hdr_h], fill="#0D7377")
    draw.text(
        (pad + 14, y2 + 9),
        "(b) Live Streamlit Workbench | Tab 2: Live ATO Fraud Alert Inspector (Calibrated ML, TreeSHAP Waterfall & Precedents)",
        fill="#FFFFFF",
        font=font,
    )
    canvas.paste(im2, (pad, y2 + hdr_h))
    draw.rectangle([pad, y2, pad + target_w, y2 + hdr_h + im2.height], outline="#CBD5E1", width=2)

    canvas.save(out_path, format="PNG", optimize=True)


def capture() -> Path:
    st_port = 8512
    cdp_port = 9229
    st_exe = Path(r"C:\Users\Subhash\anaconda3\Scripts\streamlit.exe")
    chrome_exe = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    if not chrome_exe.exists():
        chrome_exe = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

    st_proc = subprocess.Popen(
        [
            str(st_exe),
            "run",
            str(_PROJECT_ROOT / "fraudscope" / "demo" / "midsem_app.py"),
            "--server.port",
            str(st_port),
            "--server.headless",
            "true",
            "--theme.base",
            "light",
        ],
        cwd=str(_PROJECT_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    ch_proc = None
    tmp1 = FIG_DIR / "_tmp_st_tab1.png"
    tmp2 = FIG_DIR / "_tmp_st_tab2.png"
    out_path = FIG_DIR / "fig10_streamlit_workbench.png"

    try:
        _wait_http(f"http://127.0.0.1:{st_port}/_stcore/health", timeout=35.0)
        ch_proc = subprocess.Popen(
            [
                str(chrome_exe),
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                f"--remote-debugging-port={cdp_port}",
                "--window-size=1440,920",
                f"http://127.0.0.1:{st_port}/?typology=ATO",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        _wait_http(f"http://127.0.0.1:{cdp_port}/json", timeout=20.0)
        time.sleep(2.0)

        with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json", timeout=5) as r:
            targets = json.loads(r.read().decode("utf-8"))
        page_target = next(t for t in targets if t.get("type") == "page")
        ws = websocket.create_connection(page_target["webSocketDebuggerUrl"], timeout=20)

        try:
            _cdp_call(ws, 1, "Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 900, "deviceScaleFactor": 1.5, "mobile": False})
            # Wait for Streamlit tables to finish loading
            for _ in range(30):
                res = _cdp_call(ws, 2, "Runtime.evaluate", {"expression": "document.querySelectorAll('[data-testid=\"stDataFrame\"]').length", "returnByValue": True})
                if res.get("result", {}).get("result", {}).get("value", 0) >= 3:
                    break
                time.sleep(1.0)
            time.sleep(2.0)

            shot1 = _cdp_call(ws, 3, "Page.captureScreenshot", {"format": "png"})
            tmp1.write_bytes(base64.b64decode(shot1["result"]["data"]))

            # Click Tab 2 ("2. Live Alert Inspector")
            _cdp_call(
                ws,
                4,
                "Runtime.evaluate",
                {
                    "expression": (
                        "(() => { const tabs = Array.from(document.querySelectorAll('button[role=\"tab\"]')); "
                        "if (tabs.length > 1) { tabs[1].click(); return true; } return false; })()"
                    ),
                    "returnByValue": True,
                },
            )
            # Wait for ATO alert metrics & TreeSHAP chart to render in Tab 2
            for _ in range(25):
                res = _cdp_call(
                    ws,
                    5,
                    "Runtime.evaluate",
                    {"expression": "document.querySelectorAll('.js-plotly-plot').length >= 2 && document.body.innerText.includes('Class: ATO')", "returnByValue": True},
                )
                if res.get("result", {}).get("result", {}).get("value", False):
                    break
                time.sleep(1.0)
            time.sleep(2.0)

            shot2 = _cdp_call(ws, 6, "Page.captureScreenshot", {"format": "png"})
            tmp2.write_bytes(base64.b64decode(shot2["result"]["data"]))
        finally:
            ws.close()

        _compose_two_panel(tmp1, tmp2, out_path)
    finally:
        for proc in (ch_proc, st_proc):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        for tmp in (tmp1, tmp2):
            if tmp.exists():
                tmp.unlink()

    print(f"Captured live Streamlit workbench figure: {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


if __name__ == "__main__":
    capture()
