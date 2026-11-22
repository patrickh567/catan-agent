"""Render the slides to images: for each slide (slides/<name>.html), one image of the finished slide, and for a
stepped slide (narrated by <name>.md), one image per narration step too. Prints each step's narration length.
No API calls.

    python presentation/render.py                  # every slide, in the talk's order
    python presentation/render.py safety
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
SLIDES = ("overview", "problem", "why-agent", "flowchart", "demo", "safety", "safety-demo")
WORDS_PER_MINUTE = 150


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


def steps(name: str) -> list[tuple[str, str]]:
    """Each step's title and narration, in order, from <name>.md's "## Step N" sections (none without the file)."""
    md = HERE / f"{name}.md"
    if not md.exists():
        return []
    parts = re.split(r"^## (Step \d+.*)$", md.read_text(encoding="utf-8"), flags=re.M)[1:]
    return [(title, " ".join(text.split())) for title, text in zip(parts[::2], parts[1::2])]


def render(chrome: str, slide: Path, query: str, image: Path) -> None:
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
                    "--window-size=1920,1080", f"--screenshot={image}", slide.as_uri() + query],
                   check=True, capture_output=True)


def main(names: list[str]) -> None:
    chrome = browser()
    OUT.mkdir(exist_ok=True)
    for name in names or SLIDES:
        slide = HERE / "slides" / f"{name}.html"
        total = 0
        for n, (title, text) in enumerate(steps(name), start=1):
            render(chrome, slide, f"?step={n}", OUT / f"{name}-step{n}.png")
            words = len(text.split())
            total += words
            print(f"{name} {title}: {words} words, about {words * 60 / WORDS_PER_MINUTE:.0f} s")
        render(chrome, slide, "", OUT / f"{name}.png")
        print(f"{name}: {total} words, about {total * 60 / WORDS_PER_MINUTE:.0f} s" if total else f"{name}: rendered")
    print(f"Images in {OUT}")


if __name__ == "__main__":
    main(sys.argv[1:])
