"""Record the demo video: drive the real web UI in headless Chromium (Playwright) on test data.

What it does, in order:
1. builds the two test emails (`demo/make_demo_data.py`) if they are missing;
2. starts `docintel web serve` on a demo data directory whose database has been deleted, so the
   recording starts from an empty inbox;
3. uploads the emails, walks the admin and answer screens, and asks a new question, with a
   caption bar that says what is on screen;
4. writes `docs/demo/demo.mp4` and `docs/demo/poster.png`. The stretches where the page only
   waits for the pipeline or the model are played faster (the caption says so); nothing else is
   cut or edited.

Run:  uv run python demo/record_demo.py [--cold] [--port 8765]

`--cold` also deletes the demo directory's cache of model responses, so every model call in the
video is made live. Needs ffmpeg on PATH, `uv run playwright install chromium`, ClamAV with a
signature database, and an LLM provider (see README).
"""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

from playwright.sync_api import Locator, Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "data" / "demo"
INPUTS = DEMO_DIR / "inputs"
OUT_DIR = ROOT / "docs" / "demo"
VIEWPORT = {"width": 1440, "height": 900}
OUT_SIZE = (1280, 800)

# Runs in every page before its own scripts: a caption bar and a visible pointer (headless
# Chromium draws no cursor). The caption text lives in localStorage so it survives reloads.
OVERLAY_JS = """
(() => {
  const build = () => {
    if (document.getElementById('demo-caption')) return;
    const bar = document.createElement('div');
    bar.id = 'demo-caption';
    bar.style.cssText = 'position:fixed;left:0;right:0;bottom:0;z-index:99999;padding:14px 28px;' +
      'background:rgba(15,23,42,.94);color:#fff;font:600 21px/1.35 -apple-system,Helvetica,Arial,sans-serif;' +
      'text-align:center;pointer-events:none;box-shadow:0 -2px 12px rgba(0,0,0,.35)';
    bar.textContent = localStorage.getItem('demoCaption') || '';
    bar.style.display = bar.textContent ? 'block' : 'none';
    const dot = document.createElement('div');
    dot.id = 'demo-pointer';
    dot.style.cssText = 'position:fixed;z-index:100000;width:22px;height:22px;margin:-11px 0 0 -11px;' +
      'border-radius:50%;background:rgba(239,68,68,.55);border:2px solid #fff;pointer-events:none;' +
      'box-shadow:0 0 6px rgba(0,0,0,.5);transition:transform .12s;left:-100px;top:-100px';
    document.documentElement.append(bar, dot);
    const pos = (localStorage.getItem('demoPointer') || '').split(',');
    if (pos.length === 2) { dot.style.left = pos[0] + 'px'; dot.style.top = pos[1] + 'px'; }
    document.addEventListener('mousemove', (e) => {
      dot.style.left = e.clientX + 'px'; dot.style.top = e.clientY + 'px';
      localStorage.setItem('demoPointer', e.clientX + ',' + e.clientY);
    }, true);
    document.addEventListener('mousedown', () => { dot.style.transform = 'scale(.6)'; }, true);
    document.addEventListener('mouseup', () => { dot.style.transform = 'scale(1)'; }, true);
  };
  if (document.documentElement && document.body) build();
  else document.addEventListener('DOMContentLoaded', build);
})();
"""


class Take:
    """One recording: the page, a clock that starts with the video, and the stretches to speed up."""

    def __init__(self, page: Page) -> None:
        self.page = page
        self.t0 = time.monotonic()
        self.fast_spans: list[tuple[float, float, float]] = []

    def now(self) -> float:
        return time.monotonic() - self.t0

    def pause(self, seconds: float) -> None:
        self.page.wait_for_timeout(int(seconds * 1000))

    def say(self, text: str, hold: float = 0.0) -> None:
        self.page.evaluate(
            """(t) => { localStorage.setItem('demoCaption', t);
                        const b = document.getElementById('demo-caption');
                        if (b) { b.textContent = t; b.style.display = t ? 'block' : 'none'; } }""",
            text,
        )
        if hold:
            self.pause(hold)

    def point(self, target: Locator) -> None:
        target.scroll_into_view_if_needed()
        box = target.bounding_box()
        if box:
            self.page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, steps=30)
            self.pause(0.35)

    def click(self, target: Locator) -> None:
        self.point(target)
        target.click()

    def wheel(self, over: Locator, dy: int, steps: int = 30) -> None:
        """Scroll whatever is under `over` by `dy` pixels, smoothly."""
        box = over.bounding_box()
        if box:
            self.page.mouse.move(box["x"] + box["width"] / 2, box["y"] + min(box["height"] / 2, 300), steps=15)
        for _ in range(steps):
            self.page.mouse.wheel(0, dy / steps)
            self.page.wait_for_timeout(28)
        self.pause(0.4)

    def bring(self, target: Locator, block: str = "start") -> None:
        target.evaluate("(el, b) => el.scrollIntoView({behavior: 'smooth', block: b})", block)
        self.pause(1.2)

    @contextlib.contextmanager
    def fast(self, speed: float) -> Iterator[None]:
        """The time spent inside is played `speed` times faster in the final video."""
        start = self.now()
        yield
        end = self.now()
        if end - start > 3.0:  # keep half a second of real time at each edge
            self.fast_spans.append((start + 0.5, end - 0.5, speed))


def storyboard(t: Take, base: str) -> None:
    page = t.page
    page.goto(base + "/")
    t.say("docintel: an email with attachments goes in, source-grounded answers come out. The database is empty.", 4)

    # 1. the test email through the whole pipeline
    page.set_input_files("input[name=eml]", str(INPUTS / "demo_finance_review.eml"))
    t.say("Test email: a 3-message thread with a 7-page scanned PDF (no text layer, one page upside down).", 3.5)
    t.click(page.locator("#uploadform button[type=submit]"))
    t.say("Pipeline: intake → malware scan → extract → chunk → verify storage → index.   (waiting shown at 6× speed)")
    with t.fast(6):
        page.wait_for_selector("table.grid tbody tr", timeout=600_000)
        page.wait_for_selector(".job.state-done", timeout=60_000)
    t.say("Run complete. Every stage left a receipt with its counts: 7 of 7 pages, 13 tables, 41 chunks indexed.", 5)

    # 2. negative control: infected attachment
    page.set_input_files("input[name=eml]", str(INPUTS / "demo_infected.eml"))
    t.say("Negative control: a second email whose attachment carries the standard anti-malware test file.", 3)
    t.click(page.locator("#uploadform button[type=submit]"))
    with t.fast(3):
        page.wait_for_selector("table.grid tbody tr:nth-child(2)", timeout=300_000)
        page.wait_for_selector(".job.state-done", timeout=60_000)
    infected = page.locator("table.grid tbody tr", has_text="Invoice attached")
    t.bring(infected, "center")
    t.point(infected.locator(".badge", has_text="quarantined"))
    t.say("ClamAV matched it: that file is quarantined and never parsed, and the run is held, not marked complete.", 5.5)

    # 3. admin screen
    t.click(page.locator("table.grid tbody tr", has_text="Treasury accounts extract review").locator("a", has_text="Admin"))
    page.wait_for_selector("#pageview")
    t.say("Admin screen: the email exactly as received on the left, the page-by-page extraction on the right.", 4.5)
    t.click(page.locator("#readbackbtn"))
    t.say("Readback: the stored bytes are read again and their hashes compared with what arrived.", 4.5)
    email_pane = page.locator("#emailpane")
    t.wheel(email_pane, 520)
    t.say("The conversation is split into its 3 messages, oldest first. The latest one withdraws the earlier instruction.", 2)
    t.wheel(email_pane, 620)
    t.pause(2.5)
    t.wheel(email_pane, -1400, steps=20)

    units = page.locator("#pageview article.unit")
    t.say("Each region is a stored unit: its box on the page, what each reading engine saw, and the chunk it went into.")
    for i in (0, 1, 2):
        if units.count() > i:
            t.point(units.nth(i))
            t.pause(1.0)
    t.say("Where the engines disagreed the unit is flagged uncertain rather than silently picked.", 3.5)
    t.say("The counts above account for everything: 7 of 7 pages, 84 of 84 units in exactly one primary chunk.")
    t.point(page.locator("text=units mapped to a primary chunk").first)
    t.pause(3.5)

    t.click(page.locator("#nextpage"))
    page.wait_for_selector("#pageview[data-page='2']")
    t.say("Page 2: the ministers' severance table continues from page 1. The two parts are linked as one table.", 4.5)
    t.click(page.locator("#nextpage"))
    page.wait_for_selector("#pageview[data-page='3']")
    t.say("Page 3 arrived upside down. The rotation was detected (180°) and the wide table was read upright.", 3)
    t.point(page.locator("text=content rotation detected").first)
    t.pause(3)

    # 4. tables split across pages
    t.click(page.locator(".subnav a", has_text="Tables"))
    page.wait_for_selector("table.grid")
    t.say("13 tables stored. Three of them are split across a page break and joined into logical tables.", 3.5)
    t.click(page.locator("a", has_text="split across pages only"))
    page.wait_for_selector("table.grid")
    t.pause(1.5)
    t.click(page.locator("a", has_text="whole logical table").first)
    page.wait_for_selector("#logicaltable")
    t.say("One logical table rebuilt from its fragments on pages 1 and 2, cell by cell, beside the page images.", 2.5)
    t.wheel(page.locator("#logicaltable"), 700, steps=45)
    t.pause(2)

    # 5. chunks
    t.click(page.locator(".subnav a", has_text="Chunks"))
    page.wait_for_selector("table.grid")
    t.say("Chunks follow the document's structure. Each one is in both the lexical and the vector index.", 2.5)
    t.wheel(page.locator("main"), 600, steps=40)
    t.pause(1.5)

    # 6. answers to the questions asked in the email
    t.click(page.locator(".subnav a", has_text="Answers"))
    page.wait_for_selector("#answerspage")
    t.say("Answer screen. The email asks five numbered questions; answer them all.", 3)
    t.click(page.locator("button", has_text="Answer all"))
    t.say("For each question: retrieve → model → deterministic checks → blind re-read of the page image.   (waiting shown at 10× speed)")
    with t.fast(10):
        page.wait_for_function(
            "document.querySelectorAll('.question article.answer').length >= 5 && !document.querySelector('.job.state-running')",
            timeout=1_200_000,
        )
        page.wait_for_load_state("networkidle")
    t.pause(1)
    questions = page.locator(".question")
    t.say("Four answered and one declined. Q1: each claim names the page, table row and column it came from.", 4.5)
    t.bring(questions.nth(0).locator(".claim").first)
    t.say("Under each claim: the checks it passed and a crop of the cited cell from the page image.", 5)
    t.bring(questions.nth(1))
    t.pause(1.5)
    calc = questions.nth(1).locator(".calcbox").first
    if calc.count():
        t.bring(calc, "center")
        t.point(calc)
    t.say("Q2 asks for a change between two years: the arithmetic is done in code from two cited cells.", 5.5)
    t.bring(questions.nth(3))
    t.say("Q4: the total sits on page 6 in a table that starts on page 5, and is still found and cited.", 5)
    t.bring(questions.nth(4))
    t.say("Q5 asks for a headcount the extract does not contain. The system declines instead of guessing.", 6)

    # 7. a question typed by the user
    box = page.locator("form.askform textarea")
    t.bring(box, "center")
    t.click(box)
    t.say("Any new question goes through the same path.")
    box.press_sequentially("What is the telephone number for general enquiries to HM Treasury?", delay=28)
    t.pause(0.8)
    t.click(page.locator("form.askform button[type=submit]"))
    t.say("Any new question goes through the same path.   (waiting shown at 10× speed)")
    with t.fast(10):
        page.wait_for_function(
            "document.querySelector('.qlabel.user') && document.querySelector('.qlabel.user').closest('.question').querySelector('article.answer')"
            " && !document.querySelector('.job.state-running')",
            timeout=600_000,
        )
        page.wait_for_load_state("networkidle")
    asked = page.locator(".question", has=page.locator(".qlabel.user")).first
    t.bring(asked)
    t.say("Answered from the last page of the attachment, with the citation and the cropped source.", 6)
    t.say("Setup, commands and the measured results are in the README.", 3.5)


def start_server(port: int) -> subprocess.Popen[bytes]:
    env = dict(os.environ)
    env["DOCINTEL_DATA_DIR"] = str(DEMO_DIR)
    env.setdefault("DOCINTEL_CLAMAV_DB", str(ROOT / "data" / "clamav-db"))
    log = (DEMO_DIR / "server.log").open("wb")
    proc = subprocess.Popen(
        [sys.executable, "-m", "docintel.cli", "web", "serve", "--port", str(port)],
        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
    )  # fmt: skip
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2).read()
            return proc
        except OSError:
            if proc.poll() is not None:
                break
            time.sleep(0.5)
    proc.kill()
    raise SystemExit(f"the web server did not start; see {DEMO_DIR / 'server.log'}")


def render(raw: Path, spans: list[tuple[float, float, float]], out: Path) -> None:
    """Re-encode to MP4, playing each (start, end, speed) span faster. Everything else is untouched."""
    parts: list[str] = []
    labels: list[str] = []
    cursor = 0.0

    def piece(start: float, end: float | None, speed: float) -> None:
        n = len(labels)
        window = f"start={start:.3f}" + (f":end={end:.3f}" if end is not None else "")
        parts.append(f"[0:v]trim={window},setpts=(PTS-STARTPTS)/{speed}[v{n}]")
        labels.append(f"[v{n}]")

    for start, end, speed in spans:
        if start > cursor:
            piece(cursor, start, 1.0)
        piece(start, end, speed)
        cursor = end
    piece(cursor, None, 1.0)
    graph = ";".join(parts) + f";{''.join(labels)}concat=n={len(labels)}:v=1:a=0,fps=25,scale={OUT_SIZE[0]}:{OUT_SIZE[1]}:flags=lanczos[out]"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-filter_complex", graph, "-map", "[out]",
         "-c:v", "libx264", "-preset", "slow", "-crf", "27", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
        check=True,
    )  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--cold", action="store_true", help="also delete cached model responses, so every model call is live")
    args = ap.parse_args()
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is not on PATH")

    if not (INPUTS / "demo_finance_review.eml").exists():
        subprocess.run([sys.executable, str(ROOT / "demo" / "make_demo_data.py"), str(INPUTS)], check=True)
    for stale in DEMO_DIR.glob("docintel.sqlite3*"):
        stale.unlink()
    for folder in ("pages", "quarantine", "video") + (("cache",) if args.cold else ()):
        shutil.rmtree(DEMO_DIR / folder, ignore_errors=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    video_dir = DEMO_DIR / "video"

    server = start_server(args.port)
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            # bypass_csp: the app's policy forbids injected scripts, which the caption bar needs.
            context = browser.new_context(viewport=VIEWPORT, bypass_csp=True, record_video_dir=str(video_dir), record_video_size=VIEWPORT)
            context.add_init_script(OVERLAY_JS)
            page = context.new_page()
            take = Take(page)
            try:
                storyboard(take, f"http://127.0.0.1:{args.port}")
                page.screenshot(path=str(OUT_DIR / "poster.png"))
            finally:
                context.close()  # the video file is complete only after the context closes
                browser.close()
            raw = Path(page.video.path())
    finally:
        server.terminate()
    out = OUT_DIR / "demo.mp4"
    render(raw, take.fast_spans, out)
    print(f"{out}  {out.stat().st_size / 1e6:.1f} MB; sped-up spans (s): " + ", ".join(f"{a:.0f}-{b:.0f} x{s:g}" for a, b, s in take.fast_spans))


if __name__ == "__main__":
    main()
