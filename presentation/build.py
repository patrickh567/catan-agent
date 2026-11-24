"""Build the presentation video: each slide rendered by headless Chrome, one image per narration step; the whole
narration voiced by OpenAI text-to-speech in as few takes as it allows; all of it joined by ffmpeg into
presentation/presentation.mp4.

  python presentation/build.py                  # the images, any narration whose text changed, and the video
  python presentation/build.py --slides         # only the images, to look at them (no API calls)
  python presentation/build.py --slides safety  # only that slide's images
  python presentation/build.py --pdf            # only presentation/presentation.pdf (no API calls)

The talk is SLIDES, in order. Each slide is slides/<name>.html, narrated by <name>.md: the text under each "## Step
N" heading is one step, shown as slides/<name>.html?step=N (its steps 1 to N, the earlier ones faded) while it is
read, and "## Step all" shows the finished slide. Under a "## Clip A-B" heading, the step shows the slide's
recording of the app in use, recordings/<name>.mp4 (made by record_demo.py), from A to B seconds instead, at its own
pace, then holds its last frame until the next step; when the words are shorter than the stretch, it plays faster to
fit. Such a slide's page, slides/<name>.html, is for the PDF: a still of the recording (STILLS). A section ends at
the next "##" heading, so a narration file can hold notes that aren't read.

The steps are read as one script, a paragraph each, so the voice stays one take, or as few takes as the speech API
allows (SPEECH_LIMIT characters each), of about the same length, split only between slides. A transcription of each
take, with the time of each word, says where each step begins; its image comes up halfway through the pause before
its first word. Each take and its word times are kept under a hash of its script, voice, model and style, so an
unchanged take isn't voiced or transcribed (or paid for) again. Generated files go to presentation/out/:
<name>-step<N>.png for each step narrated, <name>.png for the finished slide, and narration-<hash>.mp3 with its
.words.json for each take. The full build also prints the slides, each finished, to presentation/presentation.pdf:
vector pages, so text stays text. The APPENDIX slides come after the talk's in the PDF only: they have no
narration, so the video leaves them out, and each is rendered once, to <name>.png.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))  # for catan_agent and eval

OUT = HERE / "out"
VIDEO = HERE / "presentation.mp4"
PDF = HERE / "presentation.pdf"
SLIDES = ("title", "problem", "why-not-baseline", "pain-points", "flowchart", "play-road", "play-robber",
          "prompt-injection", "tasks", "games", "safety")
# In the PDF only, after SLIDES: slides/<name>.html with notes in <name>.md, not narrated, so not in the video.
APPENDIX = ("failures", "tools")
# Also in slides/, out of the talk: overview (how Catan works), why-agent (one model call against the agent's loop),
# demo (the board with White's marks beside a mock of the chat), safety-demo, tradeoffs (limits).
RECORDINGS = HERE / "recordings"  # the app in use (record_demo.py): a slide's "## Clip" steps play <name>.mp4
# Seconds into each recording for its page in the PDF (slides/<name>.html, showing out/<name>-still.jpg).
STILLS = {"play-road": 16.0, "play-robber": 14.5, "prompt-injection": 21.0}
# Where to try the app and its password, over every recording in the video and on their pages in the PDF:
# slides/demo-banner.html, screenshot with a transparent background.
BANNER = OUT / "demo-banner.png"
WORDS_PER_MINUTE = 150  # for the lengths printed while rendering
TTS_MODEL = "gpt-4o-mini-tts"
VOICE = "ash"
STYLE = ("An upbeat, engaging presenter showing a project he's proud of at a demo day: confident and professional, "
         "with lively, varied intonation and a bright, energetic tone. A brisk, natural pace; lift on the questions, "
         "stress the key numbers and contrasts, and take brief pauses between paragraphs. Never monotone or flat; "
         "not salesy, not over the top.")
SPEECH_LIMIT = 4096  # characters the speech API reads in one request
TAKE_GAP = 0.4  # seconds of silence between takes: with the takes' own, about the pause between slides in one take
ALIGN_MODEL = "whisper-1"  # transcribes the take with the time of each word
BOARD_TASK = "D34"  # the decision task whose board the title slide shows: White asks Red to steal from Orange
LEAD, TAIL = 0.6, 1.2  # seconds of silence before the narration and after it
LENGTH = 180  # seconds the video runs: the take is slowed or sped up to fit, its pitch kept (ffmpeg's atempo).
# The voices read at 160-175 words a minute and don't reliably slow down when told to, or with the API's speed setting.
SPEEDS = (0.92, 1.15)  # how far a take may be slowed or sped up to fit LENGTH; past that, add or cut words instead
# (slowed much further, a voice drags and sounds flat). Takes read at 150-175 words a minute as voiced, so the cap
# lets a slow take reach the pace of a fast one at 1.1.
LOUDNESS = "loudnorm=I=-16:TP=-1.5:LRA=11"  # the usual loudness for online video: -16 LUFS


def steps(name: str) -> list[tuple[str | tuple[float, float], str, str]]:
    """Each narrated step of <name>.md, in order: (what it shows: the slide's step, N or "all", or a stretch of its
    recording, (from, to) in seconds; its title; its narration as one paragraph). A section runs to the next "##"
    heading; only "## Step N", "## Step all" and "## Clip A-B" ones are read."""
    parts = re.split(r"^## (.*)$", (HERE / f"{name}.md").read_text(encoding="utf-8"), flags=re.M)[1:]
    found = []
    for title, text in zip(parts[::2], parts[1::2]):
        if m := re.match(r"Step (\d+|all)\b", title):
            found.append((m[1], title, " ".join(text.split())))
        elif m := re.match(r"Clip (\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)\b", title):
            found.append(((float(m[1]), float(m[2])), title, " ".join(text.split())))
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


def banner(chrome: str) -> None:
    """slides/demo-banner.html as a 1920x1080 PNG, transparent but for the banner (BANNER)."""
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
                    "--window-size=1920,1080", "--default-background-color=00000000", f"--screenshot={BANNER}",
                    (HERE / "slides" / "demo-banner.html").as_uri()], check=True, capture_output=True)


def still(name: str) -> None:
    """The slide's recording at its STILLS seconds, for its page in the PDF (slides/<name>.html)."""
    subprocess.run([program("ffmpeg", "/snap/bin/ffmpeg"), "-y", "-loglevel", "error", "-ss", f"{STILLS[name]}",
                    "-i", str(RECORDINGS / f"{name}.mp4"), "-frames:v", "1", "-q:v", "2",
                    str(OUT / f"{name}-still.jpg")], check=True)


def render(chrome: str, name: str) -> list[Path | tuple[Path, float, float]]:
    """A slide's pictures, one per narration step (an image of the slide's step, or a stretch of its recording: the
    file, from and to in seconds), and an image of the finished slide. Returns the steps' pictures."""
    shown_by, total = [], 0
    for shown, title, text in steps(name):
        words = len(text.split())
        total += words
        if isinstance(shown, tuple):
            shown_by.append((RECORDINGS / f"{name}.mp4", *shown))
            over = f", over {shown[1] - shown[0]:.1f} s of the recording"
        else:
            shown_by.append(screenshot(chrome, name, f"?step={shown}", OUT / f"{name}-step{shown}.png"))
            over = ""
        print(f"  {title}: {words} words, about {words * 60 / WORDS_PER_MINUTE:.0f} s{over}")
    screenshot(chrome, name, "", OUT / f"{name}.png")
    print(f"{name}: {total} words, about {total * 60 / WORDS_PER_MINUTE:.0f} s")
    return shown_by


def voice(script: str) -> tuple[Path, Path]:
    """One take of `script`, a paragraph per step, and its words' times: the files, kept under a hash of the script,
    voice, model and style."""
    key = hashlib.sha256(json.dumps([TTS_MODEL, VOICE, STYLE, script]).encode()).hexdigest()[:12]
    audio, timings = OUT / f"narration-{key}.mp3", OUT / f"narration-{key}.words.json"
    if not (audio.exists() and timings.exists()):
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv(ROOT / ".env")
        client = OpenAI()
        if not audio.exists():
            with client.audio.speech.with_streaming_response.create(
                    model=TTS_MODEL, voice=VOICE, input=script, instructions=STYLE, response_format="mp3") as response:
                response.stream_to_file(audio)
            print(f"voiced a take: {len(script.split())} words")
        with audio.open("rb") as f:
            heard = client.audio.transcriptions.create(model=ALIGN_MODEL, file=f, response_format="verbose_json",
                                                       timestamp_granularities=["word"])
        timings.write_text(json.dumps([{"word": w.word, "start": w.start, "end": w.end} for w in heard.words]))
    return audio, timings


def narrate(slides: list[list[str]]) -> tuple[list[Path], list[dict]]:
    """The talk voiced in as few takes as the speech API allows, each at most SPEECH_LIMIT characters and about the
    same length, split only between slides. `slides`: each slide's steps' narration. Returns the takes, in order, and
    their words with their times, counted from the start of the first take."""
    script = lambda texts: "\n\n".join(texts)  # noqa: E731
    count = math.ceil(len(script([text for texts in slides for text in texts])) / SPEECH_LIMIT)
    share = len(script([text for texts in slides for text in texts])) / count
    takes: list[list[str]] = [[]]
    for texts in slides:
        if takes[-1] and (len(script(takes[-1] + texts)) > SPEECH_LIMIT or len(script(takes[-1])) >= share):
            takes.append([])
        takes[-1] += texts
    if too_long := [take for take in takes if len(script(take)) > SPEECH_LIMIT]:
        sys.exit(f"A slide's narration is {len(script(too_long[0])):,} characters; the speech API reads at most "
                 f"{SPEECH_LIMIT:,} in one take.")
    files, words, offset = [], [], 0.0
    for take in takes:
        audio, timings = voice(script(take))
        files += [audio, timings]
        words += [{**w, "start": w["start"] + offset, "end": w["end"] + offset}
                  for w in json.loads(timings.read_text())]
        offset += seconds(audio) + TAKE_GAP
    for stale in [*OUT.glob("*.mp3"), *OUT.glob("narration-*.words.json")]:  # earlier takes and per-step clips
        if stale not in files:
            stale.unlink()
    if len(takes) > 1:
        print(f"the narration is {len(takes)} takes, of {', '.join(str(len(script(t))) for t in takes)} characters")
    return files[::2], words


def _token(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower())


def step_starts(texts: list[str], words: list[dict]) -> list[float]:
    """Where each step after the first begins in the takes, in seconds: halfway through the pause before its first
    word. The script's words are matched to the transcript's in order (difflib), so a word transcribed another way
    (a number written as a word, say) doesn't throw the rest off."""
    script = [(token, k) for k, text in enumerate(texts) for token in map(_token, text.split()) if token]
    heard = [(token, w["start"], w["end"]) for w in words if (token := _token(w["word"]))]
    matcher = difflib.SequenceMatcher(a=[t for t, _ in script], b=[t for t, _, _ in heard], autojunk=False)
    matched = {a + i: b + i for a, b, size in matcher.get_matching_blocks() for i in range(size)}
    starts = []
    for k in range(1, len(texts)):
        first = next(i for i, (_, step) in enumerate(script) if step == k)
        i = next((i for i in range(first, len(script)) if script[i][1] == k and i in matched), None)
        if i is None:
            sys.exit(f"The transcript has none of step {k + 1}'s words: listen to the take in {OUT}.")
        j = max(matched[i] - (i - first), 1)  # the step's first word, if the words before the match line up
        starts.append((heard[j - 1][2] + heard[j][1]) / 2)
    if any(later <= earlier for earlier, later in zip(starts, starts[1:])):
        sys.exit("The steps' start times in the take aren't in order: check its .words.json.")
    return starts


# Ghostscript's settings for the PDF's pictures: Chrome prints the boards' textured art as lossless pictures at
# 300 ppi, about 7 MB a board (54 MB for the talk); as JPEG at 200 ppi they look the same at slide size (3 MB).
SHRINK = ["-dDownsampleColorImages=true", "-dColorImageResolution=200", "-dColorImageDownsampleType=/Bicubic",
          "-dColorImageDownsampleThreshold=1.0", "-dAutoFilterColorImages=false", "-dColorImageFilter=/DCTEncode",
          "-dJPEGQ=85"]


def print_pdf(chrome: str) -> None:
    """The talk's slides, each finished, then the APPENDIX, as one PDF: a 1920x1080 page each (style.css's @page),
    printed by headless Chrome, so text stays text, then its pictures shrunk by Ghostscript where it's installed."""
    with tempfile.TemporaryDirectory(dir=OUT) as folder:
        pages = []
        for name in SLIDES + APPENDIX:
            page = Path(folder) / f"{name}.pdf"
            subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                            f"--print-to-pdf={page}", (HERE / "slides" / f"{name}.html").as_uri()],
                           check=True, capture_output=True)
            pages.append(page)
        joined = Path(folder) / "joined.pdf"
        try:
            from pypdf import PdfWriter
        except ImportError:  # poppler's pdfunite, where pypdf isn't installed
            if not (unite := shutil.which("pdfunite")):
                sys.exit("Joining the slides' pages needs pypdf (pip install pypdf) or pdfunite (poppler-utils).")
            subprocess.run([unite, *map(str, pages), str(joined)], check=True)
        else:
            writer = PdfWriter()
            for page in pages:
                writer.append(str(page))
            writer.write(str(joined))
        if gs := next(filter(None, map(shutil.which, ("gs", "gswin64c", "gswin32c"))), None):
            subprocess.run([gs, "-sDEVICE=pdfwrite", "-dCompatibilityLevel=1.6", "-dNOPAUSE", "-dBATCH", "-dQUIET",
                            *SHRINK, f"-sOutputFile={PDF}", str(joined)], check=True)
        else:
            shutil.move(joined, PDF)
            print("Without Ghostscript (gs) the boards' pictures stay full size, so the PDF is large.")
    print(f"{PDF.relative_to(ROOT)}: {len(pages)} pages, {PDF.stat().st_size / 1e6:.1f} MB")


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


def spoken(takes: list[Path]) -> float:
    """How long the takes run one after another, TAKE_GAP apart, in seconds."""
    return sum(map(seconds, takes)) + TAKE_GAP * (len(takes) - 1)


def pace(takes: list[Path]) -> float:
    """The speed that plays the takes in LENGTH seconds with their silences, within SPEEDS."""
    wanted = spoken(takes) / (LENGTH - LEAD - TAIL)
    slowest, fastest = SPEEDS
    if not slowest <= wanted <= fastest:
        print(f"The take would need {wanted:.2f} speed to fill {LENGTH:.0f} s; it plays at "
              f"{min(max(wanted, slowest), fastest):.2f} instead: {'add' if wanted < slowest else 'cut'} some words.")
    return min(max(wanted, slowest), fastest)


def join(pictures: list[Path | tuple[Path, float, float]], takes: list[Path], starts: list[float], slides: int,
         speed: float) -> None:
    """One video: the takes, one after another, as one track at `speed`, after LEAD seconds of silence and before
    TAIL, and each step's picture from where its words begin: an image, or a stretch of a recording (the file, from
    and to in seconds), played at its own pace and then held on its last frame (or sped up to fit, when its words
    are shorter). `starts`: each step's start after the first, in seconds into the takes."""
    total = LEAD + spoken(takes) / speed + TAIL
    cuts = [0.0, *(LEAD + start / speed for start in starts), total]
    count = len(pictures)
    args, parts = [program("ffmpeg", "/snap/bin/ffmpeg"), "-y", "-loglevel", "error"], []
    for i, (picture, begin, end) in enumerate(zip(pictures, cuts, cuts[1:])):
        slot = end - begin
        if isinstance(picture, tuple):
            (video, start, stop), length = picture, picture[2] - picture[1]
            faster = max(1.0, length / slot)
            if faster > 1.0:
                print(f"  {video.stem}'s {start:g}-{stop:g} s plays at {faster:.2f}x to fit its words")
            hold = slot - length / faster + 0.5  # a little extra, trimmed off: the slot is exact
            args += ["-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(video)]
            parts.append(f"[{i}:v]setpts=(PTS-STARTPTS)/{faster:.4f},fps=30,tpad=stop_mode=clone:"
                         f"stop_duration={hold:.3f},trim=duration={slot:.3f},setpts=PTS-STARTPTS,"
                         f"format=yuv420p,setsar=1[v{i}]")
        else:
            args += ["-loop", "1", "-framerate", "30", "-t", f"{slot:.3f}", "-i", str(picture)]
            parts.append(f"[{i}:v]format=yuv420p,setsar=1[v{i}]")
    for take in takes:
        args += ["-i", str(take)]
    # The banner goes over the joined video, on only while a recording plays: one overlay that takes a banner frame
    # per video frame (a copy per recording stretch would queue the later copies' frames until their turn).
    shown = "+".join(f"gte(t,{begin:.3f})*lt(t,{end:.3f})" for picture, begin, end in zip(pictures, cuts, cuts[1:])
                     if isinstance(picture, tuple))
    if shown:
        args += ["-loop", "1", "-framerate", "30", "-i", str(BANNER)]
        parts.append("".join(f"[v{i}]" for i in range(count)) + f"concat=n={count}:v=1:a=0[joined]")
        parts.append(f"[{count + len(takes)}:v]format=rgba[banner]")
        parts.append(f"[joined][banner]overlay=0:0:shortest=1:enable='{shown}',format=yuv420p[v]")
    else:
        parts.append("".join(f"[v{i}]" for i in range(count)) + f"concat=n={count}:v=1:a=0[v]")
    parts += [f"[{count + k}:a]aformat=sample_rates=48000:channel_layouts=stereo"
              + (f",apad=pad_dur={TAKE_GAP}" if k < len(takes) - 1 else "") + f"[t{k}]" for k in range(len(takes))]
    parts.append("".join(f"[t{k}]" for k in range(len(takes))) + f"concat=n={len(takes)}:v=0:a=1,"
                 f"atempo={speed:.4f},{LOUDNESS},aformat=sample_rates=48000:channel_layouts=stereo,"
                 f"adelay={int(LEAD * 1000)}:all=1,apad=whole_dur={total:.3f}[a]")
    # No -tune stillimage: the snap's libx264 crashes with it, and static slides compress well anyway.
    args += ["-filter_complex", ";".join(parts), "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-crf", "18",
             "-r", "30", "-c:a", "aac", "-b:a", "192k", "-t", f"{total:.3f}", "-movflags", "+faststart", str(VIDEO)]
    subprocess.run(args, check=True)
    print(f"{VIDEO.relative_to(ROOT)}: {total:.1f} s, {slides} slides in {count} steps, the voice at {speed:.3f} speed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--slides", action="store_true", help="only render the images (no API calls)")
    parser.add_argument("--pdf", action="store_true", help="only print the slides to presentation.pdf (no API calls)")
    parser.add_argument("names", nargs="*", metavar="SLIDE",
                        help=f"with --slides, render only these: {', '.join(SLIDES + APPENDIX)}")
    args = parser.parse_args()
    if unknown := [name for name in args.names if name not in SLIDES + APPENDIX]:
        parser.error(f"no slide named {', '.join(unknown)}; the slides are {', '.join(SLIDES + APPENDIX)}")
    if args.names and not args.slides:
        parser.error("name slides only with --slides: the video always has every slide")
    names = args.names or SLIDES + APPENDIX
    OUT.mkdir(exist_ok=True)
    if "title" in names:
        draw_board()
    for name in names:
        if name in STILLS:
            still(name)
    chrome = browser()
    banner(chrome)
    if args.pdf:
        print_pdf(chrome)
        return
    pictures = {name: render(chrome, name) for name in names if name in SLIDES}
    for name in names:
        if name in APPENDIX:
            screenshot(chrome, name, "", OUT / f"{name}.png")
            print(f"{name}: in the PDF only")
    if args.slides:
        print(f"Images in {OUT.relative_to(ROOT)}")
        return
    narrated = [(name, picture, text) for name in SLIDES
                for picture, (_, _, text) in zip(pictures[name], steps(name))]
    texts = [text for _, _, text in narrated]
    takes, words = narrate([[text for _, _, text in steps(name)] for name in SLIDES])
    starts, speed = step_starts(texts, words), pace(takes)
    for (name, _, text), start in zip(narrated[1:], starts):
        print(f"  {LEAD + start / speed:6.1f} s  {name}: {' '.join(text.split()[:5])} ...")
    join([picture for _, picture, _ in narrated], takes, starts, len(SLIDES), speed)
    print_pdf(chrome)


if __name__ == "__main__":
    main()
