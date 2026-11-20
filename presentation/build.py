"""Build the presentation video: slides rendered by headless Chrome, narration voiced by OpenAI text-to-speech,
both joined by ffmpeg into presentation/presentation.mp4.

  python presentation/build.py           # slides, any narration whose text changed, and the video
  python presentation/build.py --slides  # only the slide images, to look at them (no API calls)

Each slide's narration is the text under its "## Slide" heading in script.md; the slides are slides/slide<N>.html.
A voiced clip is kept under a hash of its text, voice and model, so an unchanged slide isn't voiced (or paid for)
again. Generated files go to presentation/out/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
TTS_MODEL = "gpt-4o-mini-tts"
VOICE = "coral"
STYLE = ("Read this as a clear, friendly student giving a class presentation: a steady, unhurried pace, natural "
         "emphasis, warm but not theatrical.")
BOARD_TASK = "D34"  # the decision task whose board the slides show: White asks Red to steal from Orange
FIRST_LEAD, LEAD, LINGER = 0.5, 0.3, 1.0  # seconds of silence before the first slide's narration, before each
# later one's (so the voice doesn't start on the cut), and after each slide's
LOUDNESS = "loudnorm=I=-16:TP=-1.5:LRA=11"  # the usual loudness for online video: -16 LUFS


def narration() -> list[str]:
    """Each slide's narration, in order, as one paragraph."""
    sections = re.split(r"^## Slide \d+.*$", (HERE / "script.md").read_text(), flags=re.M)[1:]
    return [" ".join(section.split()) for section in sections]


def draw_board() -> None:
    """The board of BOARD_TASK's saved position, drawn by the project's own renderer."""
    from catan_agent.boardsvg import render_board
    from eval.decisions import load_tasks
    from eval.situations import load
    task = next(t for t in load_tasks(ROOT / "eval" / "tasks.jsonl") if t["id"] == BOARD_TASK)
    (OUT / "board.svg").write_text(render_board(load(task), show_ids=False))


def render(count: int) -> list[Path]:
    """Each slide as a 1920x1080 PNG."""
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    images = []
    for n in range(1, count + 1):
        image = OUT / f"slide{n}.png"
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
                        "--window-size=1920,1080", f"--screenshot={image}",
                        (HERE / "slides" / f"slide{n}.html").as_uri()], check=True, capture_output=True)
        images.append(image)
    return images


def voice(n: int, text: str) -> Path:
    """Slide n's narration as speech, voiced only if its text, voice or model changed."""
    key = hashlib.sha256(json.dumps([TTS_MODEL, VOICE, STYLE, text]).encode()).hexdigest()[:12]
    clip = OUT / f"slide{n}-{key}.mp3"
    if not clip.exists():
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv(ROOT / ".env")
        with OpenAI().audio.speech.with_streaming_response.create(
                model=TTS_MODEL, voice=VOICE, input=text, instructions=STYLE, response_format="mp3") as response:
            response.stream_to_file(clip)
        for earlier in OUT.glob(f"slide{n}-*.mp3"):
            if earlier != clip:
                earlier.unlink()
        print(f"slide {n}: voiced {len(text.split())} words")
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


def join(images: list[Path], clips: list[Path]) -> None:
    """One video: each slide shown while its narration plays, with a pause after it."""
    count = len(images)
    leads = [FIRST_LEAD] + [LEAD] * (count - 1)
    lengths = [lead + seconds(clip) + LINGER for lead, clip in zip(leads, clips)]
    args = [program("ffmpeg", "/snap/bin/ffmpeg"), "-y", "-loglevel", "error"]
    for image, length in zip(images, lengths):
        args += ["-loop", "1", "-framerate", "30", "-t", f"{length:.3f}", "-i", str(image)]
    for clip in clips:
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
    print(f"{VIDEO.relative_to(ROOT)}: {sum(lengths):.1f} s, {count} slides")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--slides", action="store_true", help="only render the slide images (no API calls)")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    texts = narration()
    draw_board()
    images = render(len(texts))
    print("slides:", ", ".join(str(image.relative_to(ROOT)) for image in images))
    if not args.slides:
        join(images, [voice(n, text) for n, text in enumerate(texts, start=1)])


if __name__ == "__main__":
    main()
