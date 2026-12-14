"""Builds the frozen per-page reference from the publisher's native-text PDF.

Nothing here reads the pipeline's database or its extraction output: the inputs are the supplied
attachment (only rendered, to prove page correspondence) and the independently downloaded
publisher original (rendered for the correspondence check, and read with poppler's `pdftotext`).

Steps (each is a function so it can be re-run and tested):
  page_correspondence()  - all-pages image comparison supplied <-> original
  build_page_texts()     - reference/pages/pNNNN.txt (layout) and pNNNN.raw.txt (content order)
  build_page_tokens()    - reference/page_tokens.jsonl
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from .normalize import NORMALISATION_VERSION, tokenise, word_vocabulary

CORR_DPI = 100
BLUR_SIGMA_PX = 2.0  # Gaussian blur applied to both sides so sub-pixel print resampling does not dominate
MAX_SHIFT = 4
BLANK_INK = 0.0005  # fraction of pixels darker than 50% below which a page counts as blank
MATCH_MIN_CORR = 0.90


def _run(cmd: list[str]) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def tool_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for tool in ("pdftotext", "pdftoppm", "pdfimages", "pdfinfo"):
        if shutil.which(tool):
            proc = subprocess.run([tool, "-v"], capture_output=True, text=True, check=False)
            out[tool] = (proc.stderr or proc.stdout).splitlines()[0].strip()
    if shutil.which("tesseract"):
        proc = subprocess.run(["tesseract", "--version"], capture_output=True, text=True, check=False)
        out["tesseract"] = (proc.stdout or proc.stderr).splitlines()[0].strip()
    import PIL
    import pypdf
    import pypdfium2

    out["pillow"] = PIL.__version__
    out["pypdf"] = pypdf.__version__
    out["pypdfium2"] = str(pypdfium2.PYPDFIUM_INFO)
    out["pdfium"] = str(pypdfium2.PDFIUM_INFO)
    out["numpy"] = np.__version__
    out["normalisation_version"] = NORMALISATION_VERSION
    return out


def page_count(pdf: Path) -> int:
    m = re.search(r"^Pages:\s+(\d+)", _run(["pdfinfo", str(pdf)]), re.MULTILINE)
    if not m:
        raise RuntimeError(f"pdfinfo gave no page count for {pdf}")
    return int(m.group(1))


def page_sizes(pdf: Path, n: int) -> list[tuple[float, float, int]]:
    """(width_pt, height_pt, rotation) for every page."""
    text = _run(["pdfinfo", "-f", "1", "-l", str(n), str(pdf)])
    sizes = {int(a): (float(w), float(h)) for a, w, h in re.findall(r"Page\s+(\d+) size:\s+([\d.]+) x ([\d.]+)", text)}
    rots = {int(a): int(r) for a, r in re.findall(r"Page\s+(\d+) rot:\s+(\d+)", text)}
    return [(sizes[i][0], sizes[i][1], rots.get(i, 0)) for i in range(1, n + 1)]


def render_gray(pdf: Path, out_dir: Path, dpi: int) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / f".done-{dpi}"
    if not marker.exists():
        for old in out_dir.glob("p-*.pgm"):
            old.unlink()
        subprocess.run(["pdftoppm", "-r", str(dpi), "-gray", str(pdf), str(out_dir / "p")], check=True)
        marker.write_text("ok")
    return sorted(out_dir.glob("p-*.pgm"))


def _ink(path: Path) -> np.ndarray:
    return 1.0 - np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def _blur(ink: np.ndarray, sigma: float = BLUR_SIGMA_PX) -> np.ndarray:
    img = Image.fromarray((ink * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(sigma))
    return np.asarray(img, dtype=np.float32) / 255.0


def fit_to_canvas(src: np.ndarray, src_size_pt: tuple[float, float], dst_shape: tuple[int, int],
                  dst_size_pt: tuple[float, float]) -> np.ndarray:
    """Place `src` (ink image of a page of size src_size_pt) on a blank canvas of dst_shape the way
    a "fit to page" print does: uniform scale min(Wd/Ws, Hd/Hs), centred."""
    scale = min(dst_size_pt[0] / src_size_pt[0], dst_size_pt[1] / src_size_pt[1])
    px_per_pt = dst_shape[1] / dst_size_pt[0]
    new_w = max(1, round(src_size_pt[0] * scale * px_per_pt))
    new_h = max(1, round(src_size_pt[1] * scale * px_per_pt))
    img = Image.fromarray((src * 255).astype(np.uint8)).resize((new_w, new_h), Image.LANCZOS)
    canvas = np.zeros(dst_shape, dtype=np.float32)
    x0 = (dst_shape[1] - new_w) // 2
    y0 = (dst_shape[0] - new_h) // 2
    arr = np.asarray(img, dtype=np.float32) / 255.0
    ys, xs = max(0, y0), max(0, x0)
    h = min(dst_shape[0] - ys, new_h - (ys - y0))
    w = min(dst_shape[1] - xs, new_w - (xs - x0))
    canvas[ys:ys + h, xs:xs + w] = arr[ys - y0:ys - y0 + h, xs - x0:xs - x0 + w]
    return canvas


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denom) if denom > 0 else 0.0


def best_shift(a: np.ndarray, b: np.ndarray, max_shift: int = MAX_SHIFT) -> tuple[float, int, int]:
    """Max Pearson correlation of `a` vs `b` shifted by up to +-max_shift pixels."""
    m = max_shift
    core = a[m:a.shape[0] - m, m:a.shape[1] - m]
    best = (-2.0, 0, 0)
    for dy in range(-m, m + 1):
        for dx in range(-m, m + 1):
            win = b[m + dy:b.shape[0] - m + dy, m + dx:b.shape[1] - m + dx]
            c = pearson(core, win)
            if c > best[0]:
                best = (c, dx, dy)
    return best


def _thumb(a: np.ndarray, factor: int = 4) -> np.ndarray:
    h, w = (a.shape[0] // factor) * factor, (a.shape[1] // factor) * factor
    return a[:h, :w].reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3))


def page_correspondence(supplied_pdf: Path, original_pdf: Path, work_dir: Path) -> dict:
    """Compare EVERY supplied page with the same-numbered original page, and also every supplied
    page against every original page (thumbnail correlation) to show the 1:1 mapping is the best one."""
    n_sup, n_org = page_count(supplied_pdf), page_count(original_pdf)
    result: dict = {
        "method": (
            f"Both PDFs rendered with pdftoppm at {CORR_DPI} dpi, 8-bit gray, converted to ink (1-gray). "
            "The original page is scaled uniformly by min(Wsup/Worig, Hsup/Horig) and centred on a blank "
            "canvas of the supplied page size (what a 'fit to page' print does), then compared with the "
            f"supplied page after a Gaussian blur of sigma {BLUR_SIGMA_PX} px on both: Pearson correlation "
            f"maximised over integer shifts of +-{MAX_SHIFT} px, and mean absolute ink difference at that "
            f"shift. Pages where both sides have an ink fraction below {BLANK_INK} (measured before the "
            "blur) are 'both_blank'. Cross-check: 4x block-averaged thumbnails of every supplied page "
            "correlated with every original page; 'best_other' is the highest correlation with any "
            "DIFFERENT original page."
        ),
        "supplied_pages": n_sup,
        "original_pages": n_org,
        "match_min_corr": MATCH_MIN_CORR,
        "pages": [],
    }
    if n_sup != n_org:
        result["verdict"] = "page_count_differs"
        return result
    sup_sizes, org_sizes = page_sizes(supplied_pdf, n_sup), page_sizes(original_pdf, n_org)
    sup_imgs = render_gray(supplied_pdf, work_dir / "corr_sup", CORR_DPI)
    org_imgs = render_gray(original_pdf, work_dir / "corr_org", CORR_DPI)
    if len(sup_imgs) != n_sup or len(org_imgs) != n_org:
        raise RuntimeError("render did not produce one image per page")
    sup_thumbs, org_thumbs, rows = [], [], []
    for i in range(n_sup):
        s = _ink(sup_imgs[i])
        o = fit_to_canvas(_ink(org_imgs[i]), org_sizes[i][:2], s.shape, sup_sizes[i][:2])
        ink_s, ink_o = float((s > 0.5).mean()), float((o > 0.5).mean())
        s, o = _blur(s), _blur(o)
        corr, dx, dy = best_shift(s, o)
        m = MAX_SHIFT
        mad = float(np.abs(s[m:s.shape[0] - m, m:s.shape[1] - m]
                           - o[m + dy:o.shape[0] - m + dy, m + dx:o.shape[1] - m + dx]).mean())
        sup_thumbs.append(_thumb(s))
        org_thumbs.append(_thumb(o))
        rows.append({"page": i + 1, "corr": round(corr, 4), "mad": round(mad, 5), "shift": [dx, dy],
                     "ink_supplied": round(ink_s, 5), "ink_original": round(ink_o, 5),
                     "supplied_size_pt": list(sup_sizes[i][:2]), "original_size_pt": list(org_sizes[i][:2])})
    S = np.stack([t.ravel() - t.mean() for t in sup_thumbs])
    O = np.stack([t.ravel() - t.mean() for t in org_thumbs])
    sn, on = np.linalg.norm(S, axis=1), np.linalg.norm(O, axis=1)
    sn[sn == 0] = 1
    on[on == 0] = 1
    C = (S / sn[:, None]) @ (O / on[:, None]).T
    for i, row in enumerate(rows):
        others = C[i].copy()
        others[i] = -2
        j = int(others.argmax())
        row["thumb_corr_same"] = round(float(C[i, i]), 4)
        row["best_other_page"] = j + 1
        row["best_other_corr"] = round(float(others[j]), 4)
        blank = row["ink_supplied"] < BLANK_INK and row["ink_original"] < BLANK_INK
        if blank:
            row["status"] = "both_blank"
        elif row["corr"] >= MATCH_MIN_CORR and row["thumb_corr_same"] > row["best_other_corr"]:
            row["status"] = "match"
        elif row["corr"] >= MATCH_MIN_CORR:
            row["status"] = "match_not_unique"  # same-page match is good but another page looks as similar
        else:
            row["status"] = "no_match"
    corrs = [r["corr"] for r in rows if r["status"] != "both_blank"]
    result["pages"] = rows
    result["summary"] = {
        "status_counts": {k: sum(1 for r in rows if r["status"] == k)
                          for k in ("match", "match_not_unique", "both_blank", "no_match")},
        "corr_min": min(corrs), "corr_median": round(statistics.median(corrs), 4), "corr_max": max(corrs),
        "corr_p05": round(float(np.percentile(corrs, 5)), 4),
        "mad_max": max(r["mad"] for r in rows),
        "non_matching_pages": [r["page"] for r in rows if r["status"] == "no_match"],
        "not_unique_pages": [r["page"] for r in rows if r["status"] == "match_not_unique"],
        "blank_pages": [r["page"] for r in rows if r["status"] == "both_blank"],
        "lowest_10": sorted((r["corr"], r["page"]) for r in rows if r["status"] != "both_blank")[:10],
    }
    result["verdict"] = "one_to_one" if not result["summary"]["non_matching_pages"] else "partial"
    return result


def raster_images_per_page(pdf: Path) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for line in _run(["pdfimages", "-list", str(pdf)]).splitlines()[2:]:
        parts = line.split()
        if len(parts) < 5 or not parts[0].isdigit():
            continue
        out.setdefault(int(parts[0]), []).append({"type": parts[2], "width": int(parts[3]), "height": int(parts[4])})
    return out


def text_rotation_per_page(pdf: Path) -> dict[int, int]:
    """Dominant baseline angle (0/90/180/270, counter-clockwise) of the native text of each page,
    weighted by character count. 90 means the page must be turned 90 degrees clockwise to read it."""
    import math
    from collections import Counter

    from pypdf import PdfReader

    out: dict[int, int] = {}
    for i, page in enumerate(PdfReader(str(pdf)).pages, 1):
        counts: Counter[int] = Counter()

        def visit(text, cm, tm, _font, _size, counts=counts):
            if text.strip():
                a = cm[0] * tm[0] + cm[2] * tm[1]
                b = cm[1] * tm[0] + cm[3] * tm[1]
                counts[round(math.degrees(math.atan2(b, a)) / 90) * 90 % 360] += len(text.strip())

        page.extract_text(visitor_text=visit)
        out[i] = counts.most_common(1)[0][0] if counts else 0
    return out


def pdfium_split_texts(pdf: Path) -> list[str]:
    """Third, independent native-text reading (PDFium) in which a change of effective glyph size
    inside a run of characters inserts a space when the smaller glyphs are digits. This separates
    footnote markers / superscripts glued to the preceding token ("31/03/24" + "35", "Group" + "72")."""
    import ctypes
    import math

    import pypdfium2 as pdfium
    import pypdfium2.raw as praw

    out: list[str] = []
    doc = pdfium.PdfDocument(str(pdf))
    try:
        for page in doc:
            tp = page.get_textpage()
            chars: list[str] = []
            prev: tuple[str, float] | None = None
            matrix = praw.FS_MATRIX()
            for i in range(tp.count_chars()):
                ch = chr(praw.FPDFText_GetUnicode(tp, i))
                if ch.isspace() or ch in "\ufffe\x00":
                    chars.append("\n" if ch in "\r\n" else " ")
                    prev = None
                    continue
                praw.FPDFText_GetMatrix(tp, i, ctypes.byref(matrix))
                size = praw.FPDFText_GetFontSize(tp, i) * math.hypot(matrix.a, matrix.b)
                if prev is not None and size > 0 and prev[1] > 0:
                    ratio = size / prev[1]
                    if (ratio < 0.8 and ch.isdigit()) or (ratio > 1.25 and prev[0].isdigit()):
                        chars.append(" ")
                chars.append(ch)
                prev = (ch, size)
            out.append("".join(chars))
            tp.close()
            page.close()
    finally:
        doc.close()
    return out


def median_multiset(*readings: list[str]) -> list[str]:
    """Per-token median count across an odd number of readings (majority vote for 3)."""
    from collections import Counter

    counters = [Counter(r) for r in readings]
    out: list[str] = []
    for tok in sorted(set().union(*counters)):
        counts = sorted(c[tok] for c in counters)
        out.extend([tok] * counts[len(counts) // 2])
    return out


def build_page_texts(original_pdf: Path, pages_dir: Path, n_pages: int) -> None:
    pages_dir.mkdir(parents=True, exist_ok=True)
    for old in pages_dir.glob("p*.txt"):
        old.unlink()
    for mode, suffix in (("-layout", ".txt"), ("-raw", ".raw.txt")):
        with tempfile.TemporaryDirectory() as tmp:
            for p in range(1, n_pages + 1):
                target = Path(tmp) / "page.txt"
                subprocess.run(["pdftotext", mode, "-enc", "UTF-8", "-f", str(p), "-l", str(p),
                                str(original_pdf), str(target)], check=True)
                text = target.read_text(encoding="utf-8").replace("\f", "")
                (pages_dir / f"p{p:04d}{suffix}").write_text(text, encoding="utf-8")


_LABEL_RES = [
    re.compile(r"^\s*(\d{1,3})\s+HM Treasury Annual Report & Accounts 2024.25\s*$", re.MULTILINE),
    re.compile(r"HM Treasury Annual Report & Accounts 2024.25\s+(\d{1,3})\s*$", re.MULTILINE),
]


def printed_label(layout_text: str, footer_res: list[re.Pattern[str]] | None = None) -> str | None:
    for rx in footer_res or _LABEL_RES:
        m = rx.search(layout_text)
        if m:
            return m.group(1)
    return None


def build_page_tokens(pages_dir: Path, out_path: Path, n_pages: int, *, correspondence: dict,
                      images: dict[int, list[dict]], split_texts: list[str],
                      rotations: dict[int, int] | None = None,
                      image_text_review: dict[str, dict] | None = None) -> dict:
    """Write page_tokens.jsonl.

    Three native-text readings of the publisher PDF are tokenised per page: poppler raw order,
    poppler layout, and PDFium with superscript splitting. The frozen token multiset of a page is
    the per-token MEDIAN count of the three (a token counts n times when at least two readings have
    it n or more times), which removes the artefacts each single reading has (layout glues bullets
    to words, raw/plain readings glue footnote markers to numbers). Tokens are stored sorted: the
    reference is a multiset, not a reading order. Per-page disagreement is recorded."""
    from collections import Counter

    raw = [(pages_dir / f"p{p:04d}.raw.txt").read_text(encoding="utf-8") for p in range(1, n_pages + 1)]
    lay = [(pages_dir / f"p{p:04d}.txt").read_text(encoding="utf-8") for p in range(1, n_pages + 1)]
    if len(split_texts) != n_pages:
        raise RuntimeError("pdfium reading does not cover every page")
    vocab = word_vocabulary(tokenise(t).words for t in raw)
    status = {r["page"]: r["status"] for r in correspondence["pages"]}
    review = image_text_review or {}
    totals = {"pages": n_pages, "word_tokens": 0, "numeric_tokens": 0,
              "reading_disagreement_tokens": {"poppler_raw": 0, "poppler_layout": 0, "pdfium_split": 0},
              "pages_with_any_disagreement": []}

    def delta(a: list[str], b: list[str]) -> int:
        ca, cb = Counter(a), Counter(b)
        return sum((ca - cb).values()) + sum((cb - ca).values())

    with out_path.open("w", encoding="utf-8") as fh:
        for p in range(1, n_pages + 1):
            readings = {"poppler_raw": tokenise(raw[p - 1], vocab), "poppler_layout": tokenise(lay[p - 1], vocab),
                        "pdfium_split": tokenise(split_texts[p - 1], vocab)}
            words = median_multiset(*(r.words for r in readings.values()))
            numbers = median_multiset(*(r.numbers for r in readings.values()))
            disagreement = {k: delta(r.words, words) + delta(r.numbers, numbers) for k, r in readings.items()}
            for k, v in disagreement.items():
                totals["reading_disagreement_tokens"][k] += v
            if any(disagreement.values()):
                totals["pages_with_any_disagreement"].append(p)
            imgs = images.get(p, [])
            rv = review.get(str(p), {})
            flags = []
            if status.get(p) == "no_match":
                flags.append("no_reference_available")
            if rv.get("image_text") == "present" or (imgs and "image_text" not in rv):
                flags.append("reference_incomplete_image_text")
            if rv.get("outlined_text") == "present":
                flags.append("reference_incomplete_outlined_text")
            label, label_source = printed_label(lay[p - 1]), "footer"
            if label is None:
                label_source = None
                lines = [ln.strip() for ln in raw[p - 1].splitlines()]
                guess = str(p - 1)
                if any(ln == guess or ln.endswith(" " + guess) or ln.startswith(guess + " ") for ln in lines):
                    label, label_source = guess, "standalone_number"
            rec = {
                "page": p,
                "printed_label": label,
                "printed_label_source": label_source,
                "correspondence": status.get(p),
                "text_rotation": (rotations or {}).get(p, 0),
                "raster_images": len(imgs),
                "image_text": rv.get("image_text", "unreviewed" if imgs else "no_raster_images"),
                "flags": flags,
                "note": rv.get("note"),
                "reading_disagreement": disagreement,
                "n_words": len(words),
                "n_numbers": len(numbers),
                "words": words,
                "numbers": numbers,
            }
            totals["word_tokens"] += len(words)
            totals["numeric_tokens"] += len(numbers)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return totals


def write_correspondence(result: dict, out_json: Path, out_csv: Path) -> None:
    out_json.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        cols = ["page", "status", "corr", "mad", "shift", "thumb_corr_same", "best_other_page", "best_other_corr",
                "ink_supplied", "ink_original"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for row in result["pages"]:
            w.writerow(row)
