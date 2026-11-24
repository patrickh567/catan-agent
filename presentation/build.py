"""Build the presentation video: each slide rendered by headless Chrome, one image per narration step; each step's
narration voiced by OpenAI text-to-speech; all of it joined by ffmpeg into presentation/presentation.mp4.

  python presentation/build.py                  # the images, any narration whose text changed, and the video
  python presentation/build.py --slides         # only the images, to look at them (no API calls)
  python presentation/build.py --slides safety  # only that slide's images

The talk is SLIDES, in order. Each slide is slides/<name>.html, narrated by <name>.md: the text under each
"## Step N" heading is one step, shown as slides/<name>.html?step=N (its steps 1 to N, the earlier ones faded)
while it is read, and "## Step all" shows the finished slide. A section ends at the next "##" heading, so a
narration file can hold notes that aren't read. A voiced clip is kept under a hash of its text, voice and model,
so an unchanged step isn't voiced (or paid for) again. Generated files go to presentation/out/: <name>-step<N>.png
for each step narrated, <name>.png for the finished slide, and the clips.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))  # for catan_agent and eval

OUT = HERE / "out"
VIDEO = HERE / "presentation.mp4"
SLIDES = ("title", "problem", "why-agent", "flowchart", "demo", "results", "safety", "tradeoffs")  # about 3 minutes
# Also in slides/, out of the talk for time: overview (how Catan works), results-games, safety-demo.
WORDS_PER_MINUTE = 150  # for the lengths printed while rendering
TTS_MODEL = "gpt-4o-mini-tts"
VOICE = "coral"
STYLE = ("Read this as a clear, friendly student giving a class presentation: a steady, unhurried pace, natural "
         "emphasis, warm but not theatrical.")
BOARD_TASK = "D34"  # the decision task whose board the title slide shows: White asks Red to steal from Orange
FIRST_LEAD, LEAD, STEP_GAP, LINGER = 0.5, 0.3, 0.2, 1.0  # seconds of silence: before the first step's narration,
# before each later one's (so the voice doesn't start on the cut), after a step within a slide, and after a slide
LOUDNESS = "loudnorm=I=-16:TP=-1.5:LRA=11"  # the usual loudness for online video: -16 LUFS


def steps(name: str) -> list[tuple[str, str, str]]:
    """Each narrated step of <name>.md, in order: (the slide step it shows, N or "all"; its title; its narration as
    one paragraph). A section runs to the next "##" heading; only "## Step N" and "## Step all" ones are read."""
    parts = re.split(r"^## (.*)$", (HERE / f"{name}.md").read_text(encoding="utf-8"), flags=re.M)[1:]
    found = [(m[1], title, " ".join(text.split())) for title, text in zip(parts[::2], parts[1::2])
             if (m := re.match(r"Step (\d+|all)\b", title))]
    if not found:
        sys.exit(f"{name}.md has no '## Step' sections to narrate.")
    return found


def draw_board() -> None:
    """The board of BOARD_TASK's saved position, drawn by the project's own renderer, for the title slide."""
    from catan_agent.boardsvg import render_board
    from eval.decisions import load_tasks
    from eval.situations import load
    task = next(t for t in load_tasks(ROOT / "eval" / "tasks.jsonl") if t["id"] == BOARD_TASK)
    (OUT / "board.svg").write_text(render_board(load(task), show_ids=False))


def browser() -> str:
    """Headless Chrome, Chromium or Edge: whichever this machine has."""
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        if found := shutil.which(name):
            return found
    for root in (os.environ.get("PROGRAMFILES"), os.environ.get("PROGRAMFILES(X86)"), os.environ.get("LOCALAPPDATA")):
        for rel in (r"Google\Chrome\Application\chrome.exe", r"Microsoft\Edge\Application\msedge.exe"):
            if root and (path := Path(root) / rel).exists():
                return str(path)
    sys.exit("Needs Chrome, Chromium or Edge to render the slides.")


def screenshot(chrome: str, name: str, query: str, image: Path) -> Path:
    """slides/<name>.html, with ?step=N or finished, as a 1920x1080 PNG."""
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
                    "--window-size=1920,1080", f"--screenshot={image}",
                    (HERE / "slides" / f"{name}.html").as_uri() + query], check=True, capture_output=True)
    return image


def render(chrome: str, name: str) -> list[Path]:
    """A slide's images, one per narration step, and the finished slide. Returns the steps' images."""
    images, total = [], 0
    for shown, title, text in steps(name):
        images.append(screenshot(chrome, name, f"?step={shown}", OUT / f"{name}-step{shown}.png"))
        words = len(text.split())
        total += words
        print(f"  {title}: {words} words, about {words * 60 / WORDS_PER_MINUTE:.0f} s")
    screenshot(chrome, name, "", OUT / f"{name}.png")
    print(f"{name}: {total} words, about {total * 60 / WORDS_PER_MINUTE:.0f} s")
    return images


def voice(name: str, shown: str, text: str) -> Path:
    """The narration of the step that shows slide step `shown`, as speech, voiced only if its text, voice or model
    changed."""
    key = hashlib.sha256(json.dumps([TTS_MODEL, VOICE, STYLE, text]).encode()).hexdigest()[:12]
    clip = OUT / f"{name}-step{shown}-{key}.mp3"
    if not clip.exists():
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv(ROOT / ".env")
        with OpenAI().audio.speech.with_streaming_response.create(
                model=TTS_MODEL, voice=VOICE, input=text, instructions=STYLE, response_format="mp3") as response:
            response.stream_to_file(clip)
        print(f"{name} step {shown}: voiced {len(text.split())} words")
    return clip


def program(*candidates: str) -> str:
    """The first of these programs that runs. (On this machine the system's ffmpeg fails to load a library, while
    the snap package's works.)"""
    for candidate in candidates:
        path = shutil.which(candidate)
        if path and subprocess.run([path, "-version"], capture_output=True).returncode == 0:
            return path
    raise SystemExit(f"None of {', '.join(candidates)} runs: install ffmpeg.")


def seconds(path: Path) -> float:
    out = subprocess.run([program("ffprobe", "ffmpeg.ffprobe"), "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", str(path)], check=True, capture_output=True, text=True)
    return float(out.stdout)


def join(steps_in_order: list[tuple[Path, Path, bool]]) -> None:
    """One video: each step's image shown while its narration plays, with a short pause after a step and a
    longer one after a slide. `steps_in_order`: (image, clip, whether it is its slide's last step)."""
    count = len(steps_in_order)
    leads = [FIRST_LEAD] + [LEAD] * (count - 1)
    lengths = [lead + seconds(clip) + (LINGER if last else STEP_GAP)
               for lead, (_, clip, last) in zip(leads, steps_in_order)]
    args = [program("ffmpeg", "/snap/bin/ffmpeg"), "-y", "-loglevel", "error"]
    for (image, _, _), length in zip(steps_in_order, lengths):
        args += ["-loop", "1", "-framerate", "30", "-t", f"{length:.3f}", "-i", str(image)]
    for _, clip, _ in steps_in_order:
        args += ["-i", str(clip)]
    parts = []
    for i, (lead, length) in enumerate(zip(leads, lengths)):
        parts.append(f"[{count + i}:a]{LOUDNESS},aformat=sample_rates=48000:channel_layouts=stereo,"
                     f"adelay={int(lead * 1000)}:all=1,"
                     f"apad=whole_dur={length:.3f}[a{i}]")
        parts.append(f"[{i}:v]format=yuv420p,setsar=1[v{i}]")
    parts.append("".join(f"[v{i}][a{i}]" for i in range(count)) + f"concat=n={count}:v=1:a=1[v][a]")
    # No -tune stillimage: the snap's libx264 crashes with it, and static slides compress well anyway.
    args += ["-filter_complex", ";".join(parts), "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-crf", "18",
             "-r", "30", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(VIDEO)]
    subprocess.run(args, check=True)
    slides = sum(last for _, _, last in steps_in_order)
    print(f"{VIDEO.relative_to(ROOT)}: {sum(lengths):.1f} s, {slides} slides in {count} steps")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--slides", action="store_true", help="only render the images (no API calls)")
    parser.add_argument("names", nargs="*", metavar="SLIDE",
                        help=f"with --slides, render only these: {', '.join(SLIDES)}")
    args = parser.parse_args()
    if unknown := [name for name in args.names if name not in SLIDES]:
        parser.error(f"no slide named {', '.join(unknown)}; the slides are {', '.join(SLIDES)}")
    if args.names and not args.slides:
        parser.error("name slides only with --slides: the video always has every slide")
    names = args.names or SLIDES
    OUT.mkdir(exist_ok=True)
    if "title" in names:
        draw_board()
    chrome = browser()
    images = {name: render(chrome, name) for name in names}
    if args.slides:
        print(f"Images in {OUT.relative_to(ROOT)}")
        return
    steps_in_order = []
    for name in SLIDES:
        narrated = steps(name)
        for i, (image, (shown, _, text)) in enumerate(zip(images[name], narrated), start=1):
            steps_in_order.append((image, voice(name, shown, text), i == len(narrated)))
    used = {clip for _, clip, _ in steps_in_order}
    for stale in OUT.glob("*.mp3"):  # clips of steps whose text changed, or that are gone
        if stale not in used:
            stale.unlink()
    join(steps_in_order)


if __name__ == "__main__":
    main()
