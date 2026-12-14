"""OCR readers and content-orientation detection.

Readers (each returns words with pixel boxes on the image it was given):

* `apple_vision`  macOS Vision framework (VNRecognizeTextRequest, accurate level) through pyobjc.
                  Word boxes come from `boundingBoxForRange`, line angle from the observation quad.
* `tesseract`     Tesseract CLI (TSV output) - the cross-platform reader and the independent
                  second reading on macOS.
* `rapidocr`      Fallback second reader where Apple Vision is not available.

`read_page` runs the multi-pass procedure: detect the dominant text orientation, read the page
upright at full resolution, re-read at half resolution and in every minority orientation for
recall, and return all words in displayed-page PDF points.
"""

from __future__ import annotations

import io
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from dataclasses import dataclass, field

from PIL import Image

from . import geometry as geo
from .models import Word

_TOKEN = re.compile(r"\S+")


@dataclass
class RawWord:
    text: str
    box: tuple[float, float, float, float]  # pixels on the image that was read
    conf: float
    line: int


@dataclass
class RawLine:
    text: str
    box: tuple[float, float, float, float]
    conf: float
    angle: float  # degrees, counter-clockwise, 0 = reads left-to-right
    words: list[RawWord] = field(default_factory=list)


def rotate_upright(img: Image.Image, rotation: int) -> Image.Image:
    """Turn the displayed image clockwise by `rotation` degrees (lossless)."""
    if rotation == 0:
        return img
    op = {90: Image.Transpose.ROTATE_270, 180: Image.Transpose.ROTATE_180, 270: Image.Transpose.ROTATE_90}[rotation]
    return img.transpose(op)


# --------------------------------------------------------------------------------------------
# Apple Vision
# --------------------------------------------------------------------------------------------
def vision_available() -> bool:
    if sys.platform != "darwin" or os.environ.get("DOCINTEL_DISABLE_VISION") == "1":
        return False
    try:
        import Vision  # noqa: F401
    except Exception:  # noqa: BLE001 - any import problem means: not available
        return False
    return True


def vision_lines(img: Image.Image) -> list[RawLine]:
    import Vision
    from Foundation import NSData

    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    raw = buf.getvalue()
    data = NSData.dataWithBytes_length_(raw, len(raw))
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(0)  # accurate
    req.setUsesLanguageCorrection_(True)
    req.setRecognitionLanguages_(["en-GB", "en-US"])
    ok, err = handler.performRequests_error_([req], None)
    if not ok:
        raise RuntimeError(f"Apple Vision OCR failed: {err}")
    w_px, h_px = img.size

    def to_px(rect) -> tuple[float, float, float, float]:
        x0 = rect.origin.x * w_px
        y1 = (1.0 - rect.origin.y) * h_px
        return (x0, y1 - rect.size.height * h_px, x0 + rect.size.width * w_px, y1)

    lines: list[RawLine] = []
    for obs in req.results() or []:
        cands = obs.topCandidates_(1)
        if not cands:
            continue
        cand = cands[0]
        s = str(cand.string())
        if not s.strip():
            continue
        tl, tr = obs.topLeft(), obs.topRight()
        angle = math.degrees(math.atan2((tr.y - tl.y) * h_px, (tr.x - tl.x) * w_px))
        line = RawLine(s, to_px(obs.boundingBox()), float(cand.confidence()), angle)
        for m in _TOKEN.finditer(s):
            start = len(s[: m.start()].encode("utf-16-le")) // 2
            length = len(m.group().encode("utf-16-le")) // 2
            box, _e = cand.boundingBoxForRange_error_((start, length), None)
            wbox = to_px(box.boundingBox()) if box is not None else line.box
            line.words.append(RawWord(m.group(), wbox, line.conf, len(lines)))
        lines.append(line)
    return lines


# --------------------------------------------------------------------------------------------
# Tesseract
# --------------------------------------------------------------------------------------------
def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def tesseract_lines(img: Image.Image, psm: int = 3, timeout: int = 180) -> list[RawLine]:
    """Tesseract TSV -> lines of words. The image is flattened to grayscale first."""
    with tempfile.TemporaryDirectory(prefix="docintel-tess-") as tmp:
        path = os.path.join(tmp, "page.png")
        img.convert("L").save(path, format="PNG", compress_level=1)
        env = dict(os.environ, OMP_THREAD_LIMIT="1")
        proc = subprocess.run(
            ["tesseract", path, "-", "--psm", str(psm), "-l", "eng", "--dpi", "300", "tsv"],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"tesseract failed ({proc.returncode}): {proc.stderr.strip()[:300]}")
    by_line: dict[tuple[str, str, str, str], RawLine] = {}
    lines: list[RawLine] = []
    for row in proc.stdout.splitlines()[1:]:
        f = row.split("\t")
        if len(f) < 12 or f[0] != "5":
            continue
        text = f[11].strip().strip("|")  # a leading/trailing bar is a ruling line, not text
        if not text:
            continue
        try:
            conf = float(f[10]) / 100.0
            x, y, w, h = (float(v) for v in f[6:10])
        except ValueError:
            continue
        if conf < 0:
            continue
        key = (f[1], f[2], f[3], f[4])
        line = by_line.get(key)
        if line is None:
            line = RawLine("", (x, y, x + w, y + h), conf, 0.0)
            by_line[key] = line
            lines.append(line)
        line.words.append(RawWord(text, (x, y, x + w, y + h), conf, len(lines) - 1))
    for line in lines:
        line.text = " ".join(w.text for w in line.words)
        line.box = geo.union([w.box for w in line.words])  # type: ignore[assignment]
        line.conf = sum(w.conf for w in line.words) / len(line.words)
    return lines


def tesseract_osd_rotation(img: Image.Image) -> int:
    """Orientation by Tesseract OSD (used only when Apple Vision is unavailable)."""
    with tempfile.TemporaryDirectory(prefix="docintel-tess-") as tmp:
        path = os.path.join(tmp, "page.png")
        img.convert("L").save(path, format="PNG", compress_level=1)
        proc = subprocess.run(
            ["tesseract", path, "-", "--psm", "0", "--dpi", "300"], capture_output=True, text=True, check=False
        )
    m = re.search(r"Rotate:\s*(\d+)", proc.stdout)
    return int(m.group(1)) % 360 if m else 0


# --------------------------------------------------------------------------------------------
# RapidOCR (fallback second reader)
# --------------------------------------------------------------------------------------------
_rapid_lock = threading.Lock()
_rapid_engine = None


def rapidocr_available() -> bool:
    try:
        import rapidocr  # noqa: F401
    except Exception:  # noqa: BLE001 - any import problem means: not available
        return False
    return True


def rapidocr_lines(img: Image.Image) -> list[RawLine]:
    global _rapid_engine
    import numpy as np

    with _rapid_lock:
        if _rapid_engine is None:
            from rapidocr import RapidOCR

            _rapid_engine = RapidOCR()
        out = _rapid_engine(np.asarray(img.convert("RGB")))
    lines: list[RawLine] = []
    boxes = getattr(out, "boxes", None)
    txts = getattr(out, "txts", None) or ()
    scores = getattr(out, "scores", None) or ()
    if boxes is None:
        return lines
    for quad, text, score in zip(boxes, txts, scores, strict=False):
        xs = [float(p[0]) for p in quad]
        ys = [float(p[1]) for p in quad]
        box = (min(xs), min(ys), max(xs), max(ys))
        line = RawLine(str(text), box, float(score), 0.0)
        toks = list(_TOKEN.finditer(line.text))
        n = max(len(line.text), 1)
        for m in toks:  # word boxes by proportional split of the line box
            x0 = box[0] + (box[2] - box[0]) * m.start() / n
            x1 = box[0] + (box[2] - box[0]) * m.end() / n
            line.words.append(RawWord(m.group(), (x0, box[1], x1, box[3]), line.conf, len(lines)))
        if line.words:
            lines.append(line)
    return lines


# --------------------------------------------------------------------------------------------
# Page procedure
# --------------------------------------------------------------------------------------------
@dataclass
class OcrPage:
    content_rotation: int
    primary_engine: str
    words: list[Word]  # primary reading, displayed-page points, upright box included
    second_engine: str | None
    second_words: list[Word]
    stats: dict


def _upright(line: RawLine) -> bool:
    return abs(((line.angle + 180) % 360) - 180) < 45


def _alnum(s: str) -> int:
    return sum(ch.isalnum() for ch in s)


def detect_rotation(lines: list[RawLine]) -> tuple[int, dict[int, int]]:
    """Dominant clockwise rotation needed, weighted by recognised characters per line angle."""
    hist: Counter[int] = Counter()
    for ln in lines:
        if ln.conf >= 0.3:
            hist[geo.norm_rotation(ln.angle)] += _alnum(ln.text)
    if not hist or max(hist.values()) == 0:
        return 0, dict(hist)
    best = max(hist.items(), key=lambda kv: (kv[1], -kv[0]))[0]
    return best, dict(hist)


def _to_words(
    lines: list[RawLine],
    *,
    engine: str,
    scale: float,  # pixels per point of the image that was read
    disp_w: float,
    disp_h: float,
    read_rotation: int,  # rotation of the image that was read, relative to displayed
    page_rotation: int,  # the page's content rotation (defines "upright" for ubox)
    line_base: int,
) -> list[Word]:
    out: list[Word] = []
    for li, ln in enumerate(lines):
        for w in ln.words:
            pb = tuple(v / scale for v in w.box)
            disp = geo.box_to_displayed(pb, disp_w, disp_h, read_rotation)  # type: ignore[arg-type]
            ubox = geo.box_to_upright(disp, disp_w, disp_h, page_rotation)
            out.append(Word(w.text, disp, ubox, w.conf, engine, line_base + li, read_rotation))
    return out


def _covered(box, existing: list[Word], thresh: float = 0.4) -> bool:
    return any(geo.coverage(box, e.bbox) >= thresh or geo.coverage(e.bbox, box) >= thresh for e in existing)


VISION_SCALES = (1.0, 1.25, 1.5)


def _resize(img: Image.Image, factor: float) -> Image.Image:
    if factor == 1.0:
        return img
    size = (max(1, round(img.size[0] * factor)), max(1, round(img.size[1] * factor)))
    return img.resize(size, Image.Resampling.LANCZOS)


def _match(word: Word, pool: list[Word], grid: dict[tuple[int, int], list[int]]) -> Word | None:
    """The word in `pool` occupying the same place as `word` (mutual coverage), if any."""
    cx, cy = geo.center(word.bbox)
    best, best_score = None, 0.0
    for j in grid.get((int(cx // 40), int(cy // 40)), ()):
        o = pool[j]
        score = min(geo.coverage(word.bbox, o.bbox), geo.coverage(o.bbox, word.bbox))
        if score > best_score:
            best, best_score = o, score
    return best if best_score >= 0.55 else None


def _grid(pool: list[Word]) -> dict[tuple[int, int], list[int]]:
    g: dict[tuple[int, int], list[int]] = {}
    for j, o in enumerate(pool):
        x0, y0, x1, y1 = (int(v // 40) for v in o.bbox)
        for gx in range(x0, x1 + 1):
            for gy in range(y0, y1 + 1):
                g.setdefault((gx, gy), []).append(j)
    return g


def vote_scales(base: list[Word], others: dict[str, list[Word]]) -> tuple[list[Word], dict]:
    """Majority vote of one engine's readings at several scales, word by word.

    The base pass supplies boxes and order. A word that reads differently at another scale keeps
    every raw reading in `alts`; the text becomes the majority reading, or stays the base reading
    and is marked `disputed` when there is no majority. Words that only another scale found are
    appended (recall)."""
    stats = {"scale_disagreements": 0, "scale_disputed": 0, "scale_added": 0}
    grids = {name: _grid(ws) for name, ws in others.items()}
    used: dict[str, set[int]] = {name: set() for name in others}
    for w in base:
        votes = [w.text]
        for name, ws in others.items():
            m = _match(w, ws, grids[name])
            if m is None:
                continue
            used[name].add(m.idx)
            votes.append(m.text)
            if m.text != w.text:
                w.alts[name] = m.text
        if w.alts:
            stats["scale_disagreements"] += 1
            w.alts[w.engine + "@1x"] = w.text
            top, n = Counter(votes).most_common(1)[0]
            if n * 2 > len(votes):
                w.text = top
            else:
                w.disputed = True
                stats["scale_disputed"] += 1
    out = list(base)
    for name, ws in others.items():
        by_line: dict[int, list[Word]] = {}
        for w in ws:
            by_line.setdefault(w.line, []).append(w)
        for line_words in by_line.values():
            fresh = [w for w in line_words if w.idx not in used[name] and not _covered(w.bbox, out, 0.25)]
            for w in fresh:
                w.engine = name
                out.append(w)
                stats["scale_added"] += 1
    return out, stats


def _tesseract_union(up: Image.Image) -> list[RawLine]:
    """Tesseract with page segmentation, plus sparse-text mode for what segmentation skipped; a
    locally binarised image is tried when coloured backgrounds hid the text."""
    lines = tesseract_lines(up, psm=3)

    def add(extra: list[RawLine]) -> None:
        have = [w.box for ln in lines for w in ln.words]
        for ln in extra:
            ws = [
                w for w in ln.words
                if not any(geo.coverage(w.box, h) >= 0.4 or geo.coverage(h, w.box) >= 0.4 for h in have)
            ]  # fmt: skip
            if ws:
                lines.append(RawLine(" ".join(w.text for w in ws), geo.union([w.box for w in ws]), ln.conf, 0.0, ws))  # type: ignore[arg-type]

    add(tesseract_lines(up, psm=11))
    return lines


def binarize_local(img: Image.Image) -> Image.Image:
    """Dark-or-light text on any flat background -> black on white (local contrast)."""
    import numpy as np
    from PIL import ImageFilter

    g = img.convert("L")
    bg = g.filter(ImageFilter.BoxBlur(40))
    diff = np.abs(np.asarray(g, dtype=np.int16) - np.asarray(bg, dtype=np.int16))
    return Image.fromarray(np.where(diff > 35, 0, 255).astype("uint8"))


def read_page(img: Image.Image, dpi: int, *, second_reader: bool = True) -> OcrPage:
    """Run the multi-pass OCR on a displayed page image rendered at `dpi`."""
    scale = dpi / 72.0
    disp_w, disp_h = img.size[0] / scale, img.size[1] / scale
    stats: dict = {"passes": [], "timings_ms": {}}
    t0 = time.monotonic()
    half = _resize(img, 0.5)

    if vision_available():
        primary, reader = "apple_vision", vision_lines
        probe = reader(half)
        rotation, hist = detect_rotation(probe)
    elif tesseract_available():
        primary, reader = "tesseract", tesseract_lines
        rotation = tesseract_osd_rotation(half)
        hist = {rotation: 1}
    else:
        raise RuntimeError("no OCR engine available (need Apple Vision or tesseract)")
    stats["orientation_histogram"] = {str(k): v for k, v in sorted(hist.items())}

    def run(image: Image.Image, rot: int, factor: float, engine: str, line_base: int) -> tuple[list[Word], list[RawLine]]:
        full = reader(_resize(rotate_upright(image, rot), factor))
        keep = [ln for ln in full if _upright(ln)]
        ws = _to_words(
            keep, engine=engine, scale=scale * factor, disp_w=disp_w, disp_h=disp_h,
            read_rotation=rot, page_rotation=rotation, line_base=line_base,
        )  # fmt: skip
        for i, w in enumerate(ws):
            w.idx = i
        return ws, full

    words: list[Word] = []
    vote_stats: Counter[str] = Counter()
    line_base = 0
    seen_rot: set[int] = set()
    todo = [rotation] + [r for r, n in sorted(hist.items()) if r != rotation and n >= 2]
    while todo:
        rot = todo.pop(0)
        if rot in seen_rot:
            continue
        seen_rot.add(rot)
        base, full = run(img, rot, 1.0, primary, line_base)
        line_base += len(full) + 1
        others: dict[str, list[Word]] = {}
        if primary == "apple_vision":
            for ln in full:  # orientations that only show up at full resolution
                r2 = (rot + geo.norm_rotation(ln.angle)) % 360
                if r2 not in seen_rot and r2 not in todo and ln.conf >= 0.3 and _alnum(ln.text) >= 2:
                    todo.append(r2)
            for factor in (*VISION_SCALES[1:], 0.5) if rot == rotation else VISION_SCALES[1:2]:
                name = f"{primary}@{factor:g}x"
                others[name], f2 = run(img, rot, factor, name, line_base)
                line_base += len(f2) + 1
        voted, vs = vote_scales(base, others)
        vote_stats.update(vs)
        if rot != rotation:  # minority orientation: only text the main orientation did not cover
            voted = [w for w in voted if not _covered(w.bbox, words)]
        words.extend(voted)
        stats["passes"].append({"rotation": rot, "words": len(voted)})
    stats.update(vote_stats)
    stats["timings_ms"]["primary"] = int((time.monotonic() - t0) * 1000)

    second_engine, second_words = None, []
    if second_reader:
        t1 = time.monotonic()
        up = rotate_upright(img, rotation)
        try:
            if primary == "apple_vision" and tesseract_available():
                second_engine = "tesseract"
                lines2 = _tesseract_union(up)
                if sum(len(ln.words) for ln in lines2) < 0.6 * len(words):
                    alt = _tesseract_union(binarize_local(up))
                    if sum(len(ln.words) for ln in alt) > sum(len(ln.words) for ln in lines2):
                        lines2 = alt
                        stats["second_reader_preprocess"] = "local_binarize"
            elif primary == "tesseract" and rapidocr_available():
                second_engine = "rapidocr"
                lines2 = rapidocr_lines(up)
            else:
                lines2 = []
            second_words = _to_words(
                lines2, engine=second_engine or "", scale=scale, disp_w=disp_w, disp_h=disp_h,
                read_rotation=rotation, page_rotation=rotation, line_base=0,
            )  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - the second reader failing must not lose the first reading
            stats["second_reader_error"] = f"{type(exc).__name__}: {exc}"
            second_engine = None
        stats["timings_ms"]["second"] = int((time.monotonic() - t1) * 1000)

    if second_engine:
        # a one-character "word" far too thin to be a glyph (a rule or box edge read as a letter)
        # that the second reader does not see either is noise; it is dropped and listed in the stats
        slivers = [
            w for w in words
            if len(w.text) == 1 and w.text.isalpha()
            and (w.ubox[2] - w.ubox[0]) < 0.12 * (w.ubox[3] - w.ubox[1])
            and not _covered(w.bbox, second_words, 0.2)
        ]  # fmt: skip
        if slivers:
            drop = {id(w) for w in slivers}
            words = [w for w in words if id(w) not in drop]
            stats["slivers_dropped"] = [{"text": w.text, "bbox": [round(v, 1) for v in w.bbox]} for w in slivers]
    for i, w in enumerate(words):
        w.idx = i
    for i, w in enumerate(second_words):
        w.idx = i
    stats["word_counts"] = {primary: len(words)}
    if second_engine:
        stats["word_counts"][second_engine] = len(second_words)
    return OcrPage(rotation, primary, words, second_engine, second_words, stats)
