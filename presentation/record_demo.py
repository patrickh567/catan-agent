"""Record the app in use, as a person would use it: python presentation/record_demo.py [--offline]

Starts the app (catan_agent.play) mid-game, 2 vs 2 with White, an LLM agent, as your teammate: seed 9, bots play
every seat until turn 40, and you (Red) take over on turn 43 (they played 42), after a roll of 9, able to build a
settlement or the road that would give you the longest road. White's check-ins are off, so you speak first.
Headless Chrome opens the page and this script uses it like a person: the pointer moves to the chat box, types
MESSAGE, waits for White's answer (its marks on the board and a Confirm card), looks at White's mark on the board,
then presses Confirm, and the moves are played. Chrome's screencast frames are joined by ffmpeg into
presentation/demo-recording.mp4 (1920x1080, 30 fps), with the wait while White thinks sped up to WAIT seconds.

Each take calls the model for White's answer (a few cents); --offline uses the app's free offline stand-ins, to
try the script. White's answer differs from take to take: the video in the repo is the take in which it chose
the road (the longest road, 2 points) over the settlement (1 point). Needs Playwright (pip install playwright) and
Google Chrome.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import bisect
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.async_api import Page, async_playwright
from playwright.async_api import TimeoutError as PlaywrightTimeout

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from build import program, seconds  # noqa: E402  (finding ffmpeg, and a video's length)

VIDEO = HERE / "demo-recording.mp4"
WORK = HERE / "out" / "demo-frames"  # the frames and the app's log, deleted after a good take (not in /tmp: the
#                                      snap ffmpeg can't read it)
SEED, FROM_TURN = 9, 40
PORT = 8510
SIZE = {"width": 1920, "height": 1080}
FPS = 30
# What you type. "Set it up" is wording the app takes as asking White to propose moves (partner.ACT_REQUEST).
MESSAGE = "What gets me the most points this turn? Set it up for me."
WAIT = 2.5  # seconds of White thinking kept in the video, sped up from however long it took
REPLY_TIMEOUT = 120  # seconds to wait for White's answer

# The pointer: headless Chrome draws none, so the page gets one that follows the mouse, and a ring on each click.
POINTER = """
(() => {
  const install = () => {
    if (document.getElementById("rec-pointer")) return;
    const pointer = document.createElement("div");
    pointer.id = "rec-pointer";
    pointer.innerHTML = '<svg width="30" height="30" viewBox="0 0 30 30">' +
      '<path d="M4 2 L4 24 L9.6 18.8 L13.6 27.6 L17.6 25.9 L13.7 17.2 L21.4 17.2 Z" fill="#fff" stroke="#111827" ' +
      'stroke-width="1.8" stroke-linejoin="round"/></svg>';
    Object.assign(pointer.style, {position: "fixed", left: "-60px", top: "-60px", margin: "-2px 0 0 -4px",
      zIndex: "2147483647", pointerEvents: "none", filter: "drop-shadow(0 2px 3px rgba(0, 0, 0, .5))"});
    document.body.appendChild(pointer);
    document.addEventListener("mousemove", e => {
      pointer.style.left = e.clientX + "px";
      pointer.style.top = e.clientY + "px";
    }, true);
    document.addEventListener("mousedown", e => {
      const ring = document.createElement("div");
      Object.assign(ring.style, {position: "fixed", left: e.clientX - 20 + "px", top: e.clientY - 20 + "px",
        width: "40px", height: "40px", borderRadius: "50%", border: "3px solid rgba(250, 204, 21, .95)",
        zIndex: "2147483646", pointerEvents: "none", transform: "scale(.35)", opacity: "1",
        transition: "transform .5s ease-out, opacity .5s ease-out"});
      document.body.appendChild(ring);
      requestAnimationFrame(() => requestAnimationFrame(() => {
        ring.style.transform = "scale(1.4)";
        ring.style.opacity = "0";
      }));
      setTimeout(() => ring.remove(), 700);
    }, true);
  };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", install);
  else install();
})();
"""


class Person:
    """Moves the mouse and types the way a person does: gliding along a slight curve, keys at uneven speed."""

    def __init__(self, page: Page):
        self.page, self.at, self.rng = page, (1180.0, 560.0), random.Random(1)

    async def rest(self, x: float, y: float) -> None:
        self.at = (x, y)
        await self.page.mouse.move(x, y)

    async def glide(self, x: float, y: float, seconds: float = 0.8) -> None:
        x0, y0 = self.at
        bend = 0.12 * math.hypot(x - x0, y - y0)  # how far the path curves from a straight line
        nx, ny = (-(y - y0), x - x0) if (x, y) != (x0, y0) else (0, 0)
        norm = math.hypot(nx, ny) or 1
        start = time.perf_counter()  # by the clock: each step waits on Chrome, so a count of steps runs long
        while True:
            t = min(1.0, (time.perf_counter() - start) / seconds)
            e = t * t * (3 - 2 * t)  # ease in and out
            off = bend * math.sin(math.pi * e) / norm
            await self.page.mouse.move(x0 + (x - x0) * e + nx * off, y0 + (y - y0) * e + ny * off)
            if t >= 1.0:
                break
            await asyncio.sleep(1 / 90)
        self.at = (x, y)

    async def click(self, locator, seconds: float = 0.8, across: float = 0.5) -> None:
        """Glide to the element (`across` its width from the left) and click it."""
        box = await locator.bounding_box()
        await self.glide(box["x"] + box["width"] * across, box["y"] + box["height"] * 0.55, seconds)
        await asyncio.sleep(0.25)
        await self.page.mouse.down()
        await asyncio.sleep(0.08)
        await self.page.mouse.up()

    async def type(self, text: str) -> None:
        for ch in text:
            await self.page.keyboard.type(ch)
            pause = self.rng.uniform(0.04, 0.11)
            if ch in " ,?." and self.rng.random() < 0.35:
                pause += self.rng.uniform(0.08, 0.2)
            await asyncio.sleep(pause)


class Screencast:
    """Chrome's screencast: a JPEG each time the page repaints, saved with its time."""

    def __init__(self, cdp):
        self.cdp, self.frames = cdp, []  # (time, path)

    async def start(self) -> None:
        self.cdp.on("Page.screencastFrame", self._frame)
        await self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92, "everyNthFrame": 1,
                                                      "maxWidth": SIZE["width"], "maxHeight": SIZE["height"]})

    def _frame(self, params: dict) -> None:
        path = WORK / f"{len(self.frames):05d}.jpg"
        path.write_bytes(base64.b64decode(params["data"]))
        self.frames.append((params["metadata"].get("timestamp") or time.time(), path))
        asyncio.ensure_future(self.cdp.send("Page.screencastFrameAck", {"sessionId": params["sessionId"]}))

    async def stop(self) -> None:
        await self.cdp.send("Page.stopScreencast")


async def take(url: str, message: str) -> dict:
    """Use the app like a person while recording; return the screencast's frames and when each part happened."""
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome", headless=True)
        context = await browser.new_context(viewport=SIZE, device_scale_factor=1)
        await context.add_init_script(POINTER)
        page = await context.new_page()
        cast = Screencast(await context.new_cdp_session(page))
        await page.goto(url)
        box = page.get_by_placeholder("Message White", exact=False)
        await box.wait_for()
        await page.get_by_text("Show ids").click()  # the board without its corner and edge numbers
        person = Person(page)
        await person.rest(*person.at)
        await cast.start()
        await page.wait_for_timeout(1500)
        times = {"start": time.time()}
        await page.wait_for_timeout(1200)

        await person.click(box, across=0.15)
        await asyncio.sleep(0.2)
        await person.glide(person.at[0] + 70, person.at[1] + 42, 0.35)  # out of the way of the text
        await asyncio.sleep(0.15)
        await person.type(message)
        await asyncio.sleep(0.45)
        await page.keyboard.press("Enter")
        times["sent"] = time.time()
        thinking = page.get_by_text("is thinking", exact=False)
        try:
            await thinking.wait_for(timeout=5_000)  # an offline answer can come before the line is drawn
        except PlaywrightTimeout:
            pass
        await thinking.wait_for(state="detached", timeout=REPLY_TIMEOUT * 1000)
        times["answered"] = time.time()
        confirm = page.locator("button", has_text="Confirm")
        try:
            await confirm.first.wait_for(timeout=5_000)
        except PlaywrightTimeout:
            pass
        if await confirm.count() != 1:
            await page.screenshot(path=WORK / "no-confirm.png")
            raise SystemExit(f"White answered without one Confirm button ({await confirm.count()}); "
                             f"see {WORK / 'no-confirm.png'}. Run it again.")
        await page.wait_for_timeout(700)
        mark = page.locator("g.mark-badge").first  # White's numbered mark for the proposed move
        if await mark.count():
            at = await mark.bounding_box()
            await person.glide(at["x"] + at["width"] + 26, at["y"] + at["height"] + 30, 1.2)  # beside it
        else:
            await person.glide(person.at[0] - 180, person.at[1] - 260, 1.2)
        await page.wait_for_timeout(2200)

        await person.click(confirm, 0.9)
        times["confirmed"] = time.time()
        await person.glide(person.at[0] - 40, person.at[1] + 110, 0.6)  # off the card, to show what was played
        await confirm.wait_for(state="detached", timeout=30_000)
        await page.wait_for_timeout(2000)
        times["end"] = time.time()
        await cast.stop()
        await browser.close()
    return {"frames": cast.frames, **times}


def edit(take: dict) -> list[tuple[Path, float]]:
    """The video's frames and how long each shows: from `start` to `end`, with White's thinking sped up to WAIT."""
    keep_after_send, keep_before_answer = 0.8, 0.25
    a, b = take["sent"] + keep_after_send, take["answered"] - keep_before_answer
    pieces, out = [], 0.0  # (video start, video end, recording start, recording end)
    spans = [(take["start"], a, a - take["start"]), (a, b, WAIT), (b, take["end"], take["end"] - b)] \
        if b - a > WAIT else [(take["start"], take["end"], take["end"] - take["start"])]
    for r0, r1, shown in spans:
        pieces.append((out, out + shown, r0, r1))
        out += shown
    times = [t for t, _ in take["frames"]]
    shown: list[tuple[Path, float]] = []
    for i in range(round(out * FPS)):
        v = i / FPS
        v0, v1, r0, r1 = next(piece for piece in pieces if v < piece[1] or piece is pieces[-1])
        r = r0 + (v - v0) / (v1 - v0) * (r1 - r0)
        frame = take["frames"][max(0, bisect.bisect_right(times, r) - 1)][1]
        if shown and shown[-1][0] == frame:
            shown[-1] = (frame, shown[-1][1] + 1 / FPS)
        else:
            shown.append((frame, 1 / FPS))
    return shown


def encode(shown: list[tuple[Path, float]]) -> None:
    listing = WORK / "frames.txt"
    lines = [f"file '{path}'\nduration {length:.6f}" for path, length in shown]
    listing.write_text("\n".join(lines + [f"file '{shown[-1][0]}'"]) + "\n")  # ffmpeg reads the last one's length
    subprocess.run([program("ffmpeg", "/snap/bin/ffmpeg"), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", str(listing), "-vf", f"fps={FPS},format=yuv420p", "-c:v", "libx264", "-preset", "slow",
                    "-crf", "16", "-movflags", "+faststart", str(VIDEO)], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="the app's free offline stand-ins: no model calls")
    parser.add_argument("--message", default=MESSAGE, help=f'what you type to White (default "{MESSAGE}")')
    args = parser.parse_args()
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}", timeout=1)
        sys.exit(f"Something is already running on port {PORT}; stop it first.")
    except OSError:
        pass
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    app = ("from catan_agent import play, viewer\n"
           "viewer.table.check_ins = False\n"
           f"play.run(port={PORT}, teams=True, offline={args.offline}, seed={SEED}, from_turn={FROM_TURN})\n")
    with open(WORK / "app.log", "w") as log:
        server = subprocess.Popen([sys.executable, "-c", app], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                  env={**os.environ, "PYTHONHASHSEED": "0"},  # the bots' moves depend on set order
                                  start_new_session=True)
    try:
        url = f"http://127.0.0.1:{PORT}"
        for _ in range(120):
            try:
                urllib.request.urlopen(url, timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        else:
            sys.exit(f"The app didn't start; see {WORK / 'app.log'}")
        recorded = asyncio.run(take(url, args.message))
    finally:
        os.killpg(server.pid, signal.SIGTERM)
    shown = edit(recorded)
    encode(shown)
    waited = recorded["answered"] - recorded["sent"]
    print(f"White answered in {waited:.1f} s (shown in {min(waited, WAIT + 1.05):.1f} s); "
          f"{len(recorded['frames'])} frames; {VIDEO.relative_to(ROOT)}: {seconds(VIDEO):.1f} s")
    shutil.rmtree(WORK)


if __name__ == "__main__":
    main()
