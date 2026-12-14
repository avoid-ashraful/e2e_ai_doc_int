# docintel — email-to-answer document intelligence

One connected pipeline: an incoming email with attachments is stored byte-for-byte, scanned for
malware, fully extracted (text, tables, charts, rotated pages), chunked on document structure,
committed to a durable store, indexed, and used to answer questions with verified, cited claims.

```
.eml / SMTP -> intake -> ClamAV scan -> extract -> chunk -> store-verify -> index -> retrieve -> answer -> verify
```

Design decisions and the module contract are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
The assessment brief (`docs/Requirements.pdf`) and the sample email (`samples/*.eml`) are kept
local and are not part of this repository.

## Demo video

[![Demo video: the admin screen during the recorded run](docs/demo/poster.png)](docs/demo/demo.mp4)

[docs/demo/demo.mp4](docs/demo/demo.mp4) (2 min 56 s, 9 MB, no sound) is a recording of the real web
UI, driven by Playwright in headless Chromium, starting from an empty database. It shows:

1. a test email (three-message thread, 7-page scanned PDF with no text layer, one page upside down)
   uploaded and run through intake, scan, extraction, chunking, storage check and indexing;
2. a second email carrying the anti-malware test file being quarantined, with the run held;
3. the admin screen: the email beside the page-wise extraction, readback of the stored bytes,
   the conversation split, the detected rotation, and tables joined across page breaks;
4. the answer screen: the five questions in the email answered (four with cited, checked claims,
   one declined because the document does not contain the answer), then a typed question.

The test data is not real correspondence: the people are invented and the PDF is seven pages of the
published HM Treasury report in `reference/source/`. Every model call in the video was made live
(the cache was cleared first). The stretches where the page only waits are played at 3x to 10x and
the caption says so; nothing else is cut. To record it again:

```bash
uv run playwright install chromium
uv run python demo/make_demo_data.py      # writes the two test emails to data/demo/inputs
uv run python demo/record_demo.py --cold  # needs ffmpeg; writes docs/demo/demo.mp4
```

## Setup and run

Requirements: macOS on Apple Silicon (Apple Vision is the primary OCR reader), [uv](https://docs.astral.sh/uv/),
Homebrew `clamav` and `tesseract`, and an LLM provider: either `ANTHROPIC_API_KEY` or a signed-in
`claude` CLI. Python 3.13 and all Python packages are pinned in `uv.lock`.

```bash
brew install clamav tesseract
uv sync
uv run docintel scan update-db                                   # ClamAV signatures into data/clamav-db
uv run docintel run samples/Financial_Review_Incoming_Email.eml  # the whole chain, with stage receipts
uv run docintel answer all src_a65dec29efd26656                  # answer the questions found in the email
uv run docintel web serve                                        # http://127.0.0.1:8000
```

Other entry points:

| Command | Purpose |
|---|---|
| `docintel status [source_id]` | Receipts and row counts read from disk in a fresh process |
| `docintel intake smtp --port 8025` / `intake send <file.eml>` | Local SMTP listener as the controlled mailbox |
| `docintel intake readback <source_id>` | Re-hash the stored originals against the recorded SHA-256 |
| `docintel index search "<query>"` / `index cells --row ... --col ...` | Retrieval and exact table lookup |
| `docintel answer ask <source_id> "<question>"` | Any unseen question, same code path |
| `docintel eval extraction\|fields\|answers\|chunks --db data/docintel.sqlite3` | Scoring against the frozen reference |
| `docintel eval controls` | All negative controls (A05) |
| `docintel eval freeze-check` | Proves the reference has not changed since it was frozen |

Web screens (Django, local only): inbox and upload at `/`, the side-by-side admin view at
`/source/<id>` (email on the left; page image with extracted units, tables, chunk ownership and
index status on the right), and the answer screen at `/source/<id>/answers`.

## Measured results on the supplied email

Run on an Apple M4 (10 cores, 24 GB). LLM: `claude-opus-5-5` through the `claude` CLI.

| Gate | Result |
|---|---|
| A01 Acquisition and security | Attachment recovered byte-identically (SHA-256 `fe890166…f35369`); 254/254 pages accounted for; ClamAV 1.5.5 scan clean before any parsing |
| A02 Extraction | **Not 100%.** Word recall 99.958% (34 of 81,187 reference words missing), strict number recall 99.49% (50 of 9,767 missing), precision 99.44% / 99.06%. 167 of 243 fully-referenced pages have zero token errors. Reference table fields: 24/25 correct, the other has the right value but is flagged uncertain |
| A02 Chunk mapping | 3,986/3,986 units owned by exactly one chunk; no orphans or duplicates |
| A03 Storage and indexing | 1,268/1,268 chunks in both the lexical and vector index; census clean; readback hashes match |
| A04 Answers | 74/74 graded fields correct across the nine email questions (39/39) and 17 extra unseen-style questions (35/35), 0 unsupported claims, 3/3 correct abstentions |
| A05 Negative controls | 17/17 control rows pass |

Timings and cost: full pipeline 7 min 52 s with cached vision readings (12 min 25 s cold);
answering nine questions about 90 s cold. Cold LLM cost as reported by the CLI: $18.86 for the
vision second reading of pages, $2.47 for the nine answers.

### What is not proven, stated plainly

- **Full-document extraction is 99.96%, not 100%.** The per-page misses are in
  `data/reports/eval_extraction_pages.csv`. Known weak spots: rotated chart page 100 (six
  percentages missing), rotated table headers on pages 111–113, the Gantt-style table on page 183,
  and superscript footnote markers.
- **Uncertainty is explicit, and large.** 571 units and 1,104 table cells are flagged `uncertain`
  because independent readers disagreed. Counting only unflagged content, word recall is 88.9% and
  number recall 73.2%.
- **Answer verification policy.** A claim that rests on a flagged cell counts as verified only if a
  blind re-read of the page crop reproduces the stored value. With the stricter rule
  (`DOCINTEL_ANSWER_UNCERTAIN=strict`, flagged means unverified) the answer score is 63/74.
- **The 74/74 is not a blind first run.** The answer stage was iterated against grader misses,
  fixing general rules only; no question- or document-specific logic exists in `src/`.
- **The reference is ours, not the assessor's.** It is built from the publisher's native-text PDF
  on gov.uk, which matches the supplied file 1:1 on all 254 pages, independently of the OCR path.
  Eleven pages contain text inside photographs or logos that the native text layer lacks; they are
  scored in a separate bucket.
- **Untested paths:** the Anthropic API provider (no key on the build machine), non-macOS OCR
  fallback, remote IMAP, XLSX and PPTX attachments.

## Layout

```
src/docintel/   intake, security, extract, chunking, index, answer, evaluation, web, pipeline, llm
reference/      frozen independent reference (publisher PDF, per-page tokens, question fields, manifest)
tests/          272 tests (uv run pytest)
data/           runtime store, page images, caches, reports (git-ignored)
```
