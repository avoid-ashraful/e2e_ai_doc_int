# Independent reference truth

This directory is the frozen, independently established reference against which the pipeline is
scored. Nothing in it was produced by, or derived from, the pipeline's extraction output. It is
frozen by `MANIFEST.json`; `uv run docintel eval freeze-check` re-hashes every file and fails if
anything changed after the freeze.

## Source of truth

| | |
|---|---|
| Supplied input | `Financial.pdf` taken from the MIME attachment of `samples/Financial_Review_Incoming_Email.eml` with the stdlib `email` package: 36,598,469 bytes, sha256 `fe89016601a8cee2c78a991c6269a2227c7e395a7dfa87435008db8c4ef35369`, 254 pages, US Letter, "Microsoft: Print To PDF", no text layer |
| Publisher original | `source/E03222296_HMT_Annual_Report__Accounts_2025_Accessible.pdf` - 7,323,443 bytes, sha256 `3825ed9f09da5901dc01bbcbbfdfebbfe32416cebff44abbe97e8b5724714612`, 254 pages, A4, Adobe InDesign, tagged, real text layer |
| URL | https://assets.publishing.service.gov.uk/media/687e2737ae8555bab409a028/E03222296_HMT_Annual_Report__Accounts_2025_Accessible.pdf |
| Found via | gov.uk content API for `/government/publications/hm-treasury-annual-report-and-accounts-2024-to-2025` (the only PDF attachment of that publication; the other attachments are an HTML version and an ODS of core tables). Response headers are in `source/headers.txt` (Last-Modified 21 Jul 2025). |
| Downloaded | 2026-12-14T17:18:13Z with `curl` and a generic user agent |

## Page correspondence (all 254 pages, not a sample)

`page_correspondence.json` / `.csv`, produced by `docintel.evaluation.build_reference.page_correspondence`.
Both files are rendered at 100 dpi gray. The original A4 page is scaled by
`min(612/595.276, 792/841.89) = 0.9407` and centred on a Letter canvas (what the "fit to page"
print did), both sides are blurred (Gaussian, sigma 2 px) and compared by Pearson correlation
maximised over shifts of +-4 px, plus mean absolute difference. Each supplied page is also
correlated with every one of the 254 original pages (thumbnails) to show that the same-numbered
page is the best match.

Result: 254/254 same-numbered pages match. Correlation min 0.9782, 5th percentile 0.9833, median
0.9897, max 0.9997; no page below the 0.90 threshold; best shift is (-1,-1) or (0,-1) px on every
page. For 250 pages the same-numbered original is strictly the best match among all 254. The other
four (physical 11, 55, 217, 253) are the full-page section dividers, which are pixel-identical to
one another (status `match_not_unique`): they match their own page at 0.9997 and equally match the
other dividers.

A second, content-level check was made with an independent OCR (Tesseract 5.5.4 at 200 dpi on the
SUPPLIED pages; the 17 rotated pages turned first). It is a diagnostic only, never the reference.
On the 237 upright pages Tesseract reproduced 78,245 of the 78,952 reference word tokens (99.10%)
and 7,318 of 8,219 numeric tokens in strict form (89.0%; its misses are dropped commas/points and
similar OCR noise, e.g. `6510` for `6,510`); on the rotated pages 2,031 of 2,235 word tokens
(90.9%). The only pages where it read real words that the native text does not contain are the
photograph on physical p238 and the logo wordmarks on p1 and p240 (below). Physical p254 is
dark-on-grey and Tesseract read nothing there; it was confirmed by eye.

No extra, missing or corrected pages were found, so no page is marked `no_reference_available`.

## Files

| File | Content |
|---|---|
| `source/*.pdf`, `source/headers.txt` | publisher original and the HTTP response headers of the download |
| `page_correspondence.json`, `.csv` | per-page correlation, mean absolute difference, shift, best other page, status; method and summary |
| `pages/pNNNN.txt` | `pdftotext -layout -enc UTF-8 -f N -l N` of the original (layout preserved; rotated pages come out upright) |
| `pages/pNNNN.raw.txt` | `pdftotext -raw` (content-stream order) of the same page |
| `page_tokens.jsonl` | one JSON object per physical page: `printed_label`, `correspondence`, `text_rotation`, `raster_images`, `image_text`, `flags`, `reading_disagreement`, and the sorted multisets `words` and `numbers` |
| `image_text_review.json` | manual review of every embedded raster image and of outlined artwork: where visible text is not in the text layer |
| `questions.json` | the nine email questions: required fields, values as printed, normalised values, unit, period, scope, physical page + printed label, table/row/column or region, reported vs calculated (formula, operands, full precision, rounded), ambiguities, distractors, expected abstentions |
| `extra_questions.json` | 14 further answerable questions and 3 unanswerable ones (expected: abstain); never shown to the pipeline |
| `MANIFEST.json` | sha256 and size of every file here, freeze time, source URL/hash, supplied-file hash, tool versions |

Page numbers everywhere are 1-based PHYSICAL pages of the supplied file. The printed page label is
physical page minus one for physical pages 4-253 (the footer reads "HM Treasury Annual Report &
Accounts 2024-25"); physical pages 1, 2, 3 and 254 carry no printed number.

## Normalisation and tokenisation rules

Implemented in `src/docintel/evaluation/normalize.py` (version 1) and applied identically to the
reference text and to the pipeline's extraction.

1. Unicode NFKC (ligatures such as "fi", no-break/en/em spaces, full-width forms, the ellipsis).
2. Soft hyphen U+00AD, zero-width characters and BOM are deleted; other control characters become a space.
3. Quotes: every single-quote-like character becomes `'`, every double-quote-like character `"`.
4. Dashes: hyphen, non-breaking hyphen, figure dash, en dash, em dash, horizontal bar and the minus sign become `-`.
5. Case: `str.casefold()` - comparison is case-insensitive.
6. Whitespace between a currency sign and a digit, and between a digit and `%`, is removed.

Tokens:

- **Numeric tokens** are found first: optional sign, optional currency sign (£ $ €), digits with
  optional thousands commas, optional decimals, optional scale suffix (`%`, `bn`, `tn`, `m`, `k`);
  not glued to a preceding letter/digit, not followed by a letter. A number alone inside brackets
  keeps the brackets, because in accounts they mean negative: `(567)` != `567`. Thousands commas
  are kept in the strict form (`1,234` != `1234` != `1.234`); the scorer also reports a lenient
  "value" form with commas removed. A sign directly after a digit or letter is a range hyphen:
  `2024-25` gives `2024` and `25`. Examples: `1,234`, `(567)`, `2.4%`, `£65bn`, `-0.9%`.
- A **footnote marker glued to a word** (`Group72`, `(Restated)73`) is split into the word and a number.
- **Word tokens** are the remaining runs of letters/digits containing at least one letter; internal
  apostrophes are kept (`treasury's`). Hyphens, slashes, dots, `@` and all other punctuation
  separate tokens and are never part of one (`non-budget` gives `non`, `budget`; an e-mail address
  becomes its parts). Leading/trailing punctuation is dropped. Remaining digit-only runs are numeric tokens.
- **Line-break hyphenation**: `frag-<newline>ment` is joined only when the joined word is in the
  document vocabulary and at least one fragment is not itself a word (the document has one such case).
- A lone dash used as a nil value in a table is punctuation and gives no token (nil cells are
  checked at field level, not token level).
- The reference is a **multiset per page**; reading order is not scored at token level.

Three native-text readings of the original are tokenised per page - poppler raw order, poppler
layout, and PDFium with a space inserted where the glyph size drops onto digits (superscript
footnote markers) - and the frozen multiset is the per-token median count of the three. This
removes single-reader artefacts (layout mode glues bullets to words; raw mode glues footnote
markers to numbers, e.g. `31/03/24` + footnote `35`). The readings differ on 32 pages by at most
99 of 90,954 tokens in total; `reading_disagreement` records it per page.

## Known limits of native text as truth

- Text that exists only as pixels inside a photograph, or as outlined vector artwork, is not in the
  text layer. Every one of the 57 embedded raster images was viewed. Pages flagged
  `reference_incomplete_image_text`: physical 12, 27, 29, 36, 38, 46, 142, 218, 238 (incidental
  lettering inside photographs; p238 is a photograph of an open statute book with about 125 legible
  words). Pages flagged `reference_incomplete_outlined_text`: physical 1 and 240 (the "HM Treasury",
  "HM Government" and "Department for Work & Pensions" logo wordmarks). On these 11 pages an
  extraction may legitimately contain tokens the reference lacks; the scorer reports them in a
  separate bucket and never silently drops them. The other 21 pages with raster images contain
  portraits, buildings, pictograms or masks without text.
- All charts and infographics checked (at-a-glance p7, KPI panels p18, Figures 2 and 3 on p49-50,
  Figure 11 p65, Figure 14 p240) carry their labels as real text. For the other charts this rests on
  the OCR cross-check above (no real word or systematic number found by OCR that the native text
  lacks), not on viewing each chart.
- 17 pages have content rotated 90 degrees (physical 98-102, 109-113, 169, 174, 183, 223, 233, 235,
  237; `text_rotation: 90`, the page must be turned clockwise to read). Their native text is upright
  in `pages/`.
- Table structure (which number belongs to which row/column) is not encoded in the token multiset.
  It is checked separately, for the reference fields only, by `eval fields`.
- The document itself contains inconsistencies that the reference records rather than resolves:
  GDP per capita growth 2024-25 is 0.4% in the KPI graphic and 0.2% in the adjacent narrative
  (physical p18); in the SOPS summary table the AME Capital outturn is 29,296,161 voted, nil
  non-voted, but 29,296,261 total (physical p109).

## Reference fields

Every value in `questions.json` and `extra_questions.json` was read from the native text and then
confirmed by viewing the rendered page of the SUPPLIED PDF (pdftoppm, 200 dpi). Calculated fields
store the formula, operand field ids, the full-precision Decimal result and the accepted rounded
forms; `freeze-check` recomputes them.
