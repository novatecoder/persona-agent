#!/usr/bin/env python
"""persona-agent devui 브라우저 시연 드라이버 — 헤드리스 Playwright.

로컬 devui(localhost:8800)를 헤드리스 크롬으로 띄워 사전 정의 대화를 자동 입력하고,
그 세션을 webm 영상으로 녹화하며 핵심 순간에 스크린샷을 남긴다. 카톡풍 말풍선과
우측 감정/페르소나 게이지가 매 턴 갱신되는 모습이 그대로 캡처된다.

전제: devui 서버가 시드된 데모 위키로 8800에서 실행 중 + vLLM 기동.
실행: `uv run python demo-assets/play_demo.py`
산출: `demo-assets/rec/*.webm`(영상), `demo-assets/shots/*.png`(스샷).
"""

import asyncio
import os
from pathlib import Path

from playwright.async_api import async_playwright

_HERE = Path(__file__).resolve().parent
_REC = _HERE / "rec"
_SHOTS = _HERE / "shots"
_URL = os.environ.get("DEVUI_URL", "http://localhost:8800")
_PACE_MS = int(os.environ.get("PLAY_PACE_MS", "1600"))
_RESP_TIMEOUT_MS = 180_000

# (사용자 입력, 스샷 파일명 | None) — 터미널 데모와 동일 시나리오.
_SCRIPT: list[tuple[str, str | None]] = [
    ("안녕", None),
    ("너는 나비야", "02_naming.png"),
    ("앞으로 반말로 편하게 말해줘", None),
    ("나 오늘 발표 완전 망쳤어... 진짜 최악이야", None),
    ("위로도 안 되네. 너 진짜 별로다", "03_emotion_down.png"),
    ("아니 미안, 그래도 네가 있어서 좀 나아졌어. 고마워", "04_emotion_up.png"),
    ("저번에 내 커피 취향 얘기한 거 기억나?", "05_memory.png"),
    ("파이썬으로 피보나치 수열 함수 하나 짜줄래?", "06_delegate.png"),
]


async def _send_turn(page, text: str) -> None:
    """한 턴 입력을 보내고 새 응답 말풍선이 나타날 때까지 기다린 뒤 페이스만큼 쉰다."""
    before = await page.locator(".bubble.theirs").count()
    await page.fill("#input", text)
    await page.click("#send")
    await page.wait_for_function(
        f"document.querySelectorAll('.bubble.theirs').length > {before}",
        timeout=_RESP_TIMEOUT_MS,
    )
    await page.wait_for_timeout(_PACE_MS)


async def _run() -> None:
    """헤드리스 브라우저로 시나리오를 재생·녹화하고 스샷을 남긴다."""
    _REC.mkdir(parents=True, exist_ok=True)
    _SHOTS.mkdir(parents=True, exist_ok=True)

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True, args=["--force-device-scale-factor=2"])
        context = await browser.new_context(
            viewport={"width": 1440, "height": 924},
            device_scale_factor=2,  # 레티나급 선명도 — 스샷은 2880x1848
            record_video_dir=str(_REC),
            record_video_size={"width": 1440, "height": 924},
        )
        page = await context.new_page()
        await page.goto(_URL)

        # 깨끗한 시작 — 세션 리셋 후 초기 화면 스샷.
        await page.click("#reset-btn")
        await page.wait_for_timeout(600)
        await page.screenshot(path=str(_SHOTS / "01_start.png"))

        for text, shot in _SCRIPT:
            await _send_turn(page, text)
            if shot:
                await page.screenshot(path=str(_SHOTS / shot))

        await page.wait_for_timeout(1000)
        video = page.video
        await context.close()  # 영상 파일 flush
        await browser.close()
        if video is not None:
            print(f"영상: {await video.path()}")
    print(f"스샷: {_SHOTS}")


if __name__ == "__main__":
    asyncio.run(_run())
