#!/usr/bin/env python3
"""Playwright real-browser UI verification + crisp screenshots + animated demo GIF."""
from __future__ import annotations

import io
import sys
import time
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "https://127.0.0.1:8099/"
OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "media"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def wait_turn_complete(page, prev_meta_count: int, frames: list[tuple[Image.Image, int]], timeout_s: float = 45.0) -> None:
    """Capture live animation frames while waiting for assistant turn_metrics to appear."""
    deadline = time.monotonic() + timeout_s
    last_cap = 0.0
    while time.monotonic() < deadline:
        now = time.monotonic()
        if now - last_cap >= 0.45:
            raw = page.screenshot(type="png")
            frames.append((Image.open(io.BytesIO(raw)).convert("RGB"), 320))
            last_cap = now
        done_count = page.evaluate(
            """() => Array.from(document.querySelectorAll('.msg.assistant .msg-meta'))
                        .filter(el => el.textContent && el.textContent.includes('LLM')).length"""
        )
        if done_count > prev_meta_count:
            time.sleep(0.5)
            raw = page.screenshot(type="png")
            frames.append((Image.open(io.BytesIO(raw)).convert("RGB"), 1600))
            return
        time.sleep(0.15)
    raise TimeoutError("Timed out waiting for assistant turn to finish in browser UI")


def save_gif(frames: list[tuple[Image.Image, int]], out_path: Path, width: int = 1120) -> None:
    if not frames:
        return
    resized: list[Image.Image] = []
    durations: list[int] = []
    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
    adaptive = getattr(getattr(Image, "Palette", Image), "ADAPTIVE")
    for img, dur in frames:
        h = int(round(img.height * width / img.width))
        im = img.resize((width, h), resample).convert("P", palette=adaptive, colors=192)
        resized.append(im)
        durations.append(dur)
    resized[0].save(
        out_path,
        save_all=True,
        append_images=resized[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Saved GIF: {out_path} ({len(resized)} frames, {out_path.stat().st_size / 1024:.1f} KB)", flush=True)


def main() -> None:
    console_errors: list[str] = []
    page_errors: list[str] = []
    gif_frames: list[tuple[Image.Image, int]] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1440, "height": 900},
            ignore_https_errors=True,
        )
        page = context.new_page()
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: page_errors.append(str(e)))

        page.goto(URL, wait_until="networkidle", timeout=30000)
        page.wait_for_function(
            "() => document.getElementById('connStatus').textContent.includes('已连接') && document.getElementById('llmChip').classList.contains('on')",
            timeout=15000,
        )
        # Ensure clean home state before screenshots
        page.click("#resetHomeBtn")
        time.sleep(0.5)

        # Screenshot 1: Clean overview
        s1 = OUT_DIR / "01-overview.png"
        page.screenshot(path=str(s1))
        gif_frames.append((Image.open(s1).convert("RGB"), 1200))
        print(f"Captured {s1.name}", flush=True)

        # Turn 1 (Female voice): Multi-device smart home control
        page.fill("#textInput", "把客厅空调打开调到24度，再把客厅灯调成暖光亮度40%")
        page.click("#sendTextBtn")
        wait_turn_complete(page, 0, gif_frames)
        s2 = OUT_DIR / "02-smarthome-control.png"
        page.screenshot(path=str(s2))
        print(f"Captured {s2.name}", flush=True)

        # Turn 2 (Switch to Male voice): Cinema scene
        page.click("#voiceMaleBtn")
        time.sleep(0.25)
        page.fill("#textInput", "帮我开启影院模式")
        page.click("#sendTextBtn")
        wait_turn_complete(page, 1, gif_frames)

        # Turn 3: Reminder + Casual Chat
        page.fill("#textInput", "提醒我明天上午十点给客户演示新产品")
        page.click("#sendTextBtn")
        wait_turn_complete(page, 2, gif_frames)

        page.click("#voiceFemaleBtn")
        time.sleep(0.2)
        page.fill("#textInput", "为什么天空是蓝色的？用两句话通俗解释")
        page.click("#sendTextBtn")
        wait_turn_complete(page, 3, gif_frames)
        s3 = OUT_DIR / "03-chat-and-reminders.png"
        page.screenshot(path=str(s3))
        print(f"Captured {s3.name}", flush=True)

        # Switch to Wake-Word mode & show 8860 Device Monitor tab
        page.click("#modeWakeBtn")
        time.sleep(0.25)
        page.click("#tabDevice")
        time.sleep(0.4)
        s4 = OUT_DIR / "04-device-monitor.png"
        page.screenshot(path=str(s4))
        gif_frames.append((Image.open(s4).convert("RGB"), 1600))
        print(f"Captured {s4.name}", flush=True)

        # Switch back to Smart Home tab & reset home clean for morning demo
        page.click("#tabHome")
        page.click("#modeContinuousBtn")
        page.click("#resetHomeBtn")
        time.sleep(0.4)
        browser.close()

    save_gif(gif_frames, OUT_DIR / "demo.gif", width=1120)

    print("Console errors:", console_errors)
    print("Page errors:", page_errors)
    assert not console_errors, f"Console errors found: {console_errors}"
    assert not page_errors, f"Page errors found: {page_errors}"
    print("PLAYWRIGHT_UI_VERIFICATION_PASS")


if __name__ == "__main__":
    main()
