"""`docintel eval ...` - build/freeze the independent reference and score the pipeline against it."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Annotated, Any

import typer

from ..config import get_settings
from . import reference as ref
from . import scoring

app = typer.Typer(no_args_is_help=True, add_completion=False,
                  help="Independent reference truth and scoring (brief sections 6-7).")

DbOpt = Annotated[Path | None, typer.Option("--db", help="Pipeline SQLite database (default: configured DB).")]
RefOpt = Annotated[Path | None, typer.Option("--reference", help="Reference directory (default: ./reference).")]
StrictOpt = Annotated[bool, typer.Option("--strict", help="Exit with status 1 unless the 100% gate is met.")]


def _pct(x: float | None) -> str:
    return "n/a (0 denominator)" if x is None else f"{x * 100:.4f}%"


def _db(db: Path | None) -> Path:
    path = db or get_settings().db_path
    if not Path(path).exists():
        typer.echo(f"database not found: {path}", err=True)
        raise typer.Exit(2)
    return Path(path)


def _reports_dir() -> Path:
    d = get_settings().data_dir / "reports"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write_json(name: str, data: dict[str, Any]) -> Path:
    path = _reports_dir() / name
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return path


def _frozen_or_warn(base: Path | None) -> dict[str, Any]:
    res = ref.freeze_check(base)
    if not res.ok:
        typer.echo("WARNING: reference freeze-check FAILED - scores below are not against a frozen reference", err=True)
    return {"ok": res.ok, "frozen_at": res.frozen_at, "changed": res.changed, "missing": res.missing,
            "unlisted": res.unlisted, "problems": res.problems}


def _finish(report: dict[str, Any], strict: bool) -> None:
    gate = report.get("gate_100_percent")
    typer.echo(f"100% gate: {'MET' if gate else 'NOT MET'}")
    if strict and not gate:
        raise typer.Exit(1)


@app.command("freeze-check")
def freeze_check_cmd(reference: RefOpt = None) -> None:
    """Re-hash every reference file against MANIFEST.json; fail if anything changed after freezing."""
    res = ref.freeze_check(reference)
    typer.echo(f"reference dir : {reference or ref.reference_dir()}")
    typer.echo(f"frozen at     : {res.frozen_at}")
    typer.echo(f"files checked : {res.checked}")
    for label, items in (("CHANGED", res.changed), ("MISSING", res.missing), ("NOT IN MANIFEST", res.unlisted), ("PROBLEM", res.problems)):
        for item in items:
            typer.echo(f"  {label}: {item}")
    typer.echo("freeze-check: " + ("OK - reference is byte-identical to the frozen manifest" if res.ok else "FAILED"))
    if not res.ok:
        raise typer.Exit(1)


@app.command("reference-info")
def reference_info(reference: RefOpt = None) -> None:
    """Print the populations of the frozen reference (pages, tokens, fields, questions)."""
    pages = ref.load_page_tokens(reference)
    qs = ref.load_questions(reference)
    buckets: dict[str, list[int]] = {}
    for p in pages.values():
        buckets.setdefault(p.bucket, []).append(p.page)
    typer.echo(f"pages: {len(pages)}; word tokens: {sum(len(p.words) for p in pages.values())}; "
               f"numeric tokens: {sum(len(p.numbers) for p in pages.values())}")
    for b, lst in sorted(buckets.items()):
        typer.echo(f"  bucket {b}: {len(lst)} pages" + (f" {lst}" if b != "complete" else ""))
    typer.echo(f"  rotated-content pages: {[p.page for p in pages.values() if p.text_rotation]}")
    for group in ("email", "extra"):
        sel = [q for q in qs if q["group"] == group]
        fields = [f for q in sel for f in q["fields"]]
        typer.echo(f"{group} questions: {len(sel)}; fields: {len(fields)}; "
                   f"table-cell fields: {sum(1 for f in fields if f.get('source', {}).get('table_cell'))}; "
                   f"calculated: {sum(1 for f in fields if f.get('kind') == 'calculated')}; "
                   f"abstentions: {sum(1 for f in fields if f.get('match') == 'abstain')}")
    problems = ref.verify_calculations(qs)
    typer.echo("calculated fields recomputed with Decimal: " + ("all consistent" if not problems else "; ".join(problems)))


@app.command("extraction")
def extraction(db: DbOpt = None, document_id: Annotated[str | None, typer.Option("--document-id")] = None,
               reference: RefOpt = None, worst: int = 15, strict: StrictOpt = False) -> None:
    """Token-level precision/recall/F1 of the stored extraction vs the reference, per page and overall."""
    frozen = _frozen_or_warn(reference)
    pages = ref.load_page_tokens(reference)
    conn = scoring.open_readonly(str(_db(db)))
    try:
        report = scoring.score_extraction(conn, pages, document_id, worst=worst)
    except LookupError as exc:
        typer.echo(f"cannot score: {exc}", err=True)
        raise typer.Exit(2) from exc
    finally:
        conn.close()
    report["reference_freeze"] = frozen
    jpath = _write_json("eval_extraction.json", report)
    cpath = _reports_dir() / "eval_extraction_pages.csv"
    with cpath.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["page", "printed_label", "bucket", "flags", "page_status", "units", "uncertain_units",
                    "word_ref", "word_extracted", "word_correct", "word_missing", "word_extra", "word_precision", "word_recall", "word_f1",
                    "num_ref", "num_extracted", "num_correct", "num_missing", "num_extra", "num_precision", "num_recall", "num_f1",
                    "num_value_correct", "verified_word_correct", "verified_num_correct", "missing_numbers", "extra_numbers", "missing_words_sample", "extra_words_sample"])
        for p in report["pages"]:
            wd, nm = p["words"], p["numbers_strict"]
            w.writerow([p["page"], p["printed_label"], p["bucket"], "|".join(p["flags"]), p["page_status"], p["units"], p["uncertain_units"],
                        wd["expected"], wd["predicted"], wd["correct"], wd["missing"], wd["extra"], wd["precision"], wd["recall"], wd["f1"],
                        nm["expected"], nm["predicted"], nm["correct"], nm["missing"], nm["extra"], nm["precision"], nm["recall"], nm["f1"],
                        p["numbers_value"]["correct"], p["verified_words"]["correct"], p["verified_numbers_strict"]["correct"],
                        " ".join(p["missing_numbers"]), " ".join(p["extra_numbers"]), " ".join(p["missing_words_sample"]), " ".join(p["extra_words_sample"])])
    acc = report["page_accounting"]
    typer.echo(f"document {report['document']['document_id']} ({report['document']['filename']}, status {report['document']['status']})")
    typer.echo(f"page accounting: {acc['pages_present']}/{acc['reference_pages']} pages present; statuses {acc['status_counts']}; "
               f"missing {acc['pages_missing_from_db']}; unexpected {acc['pages_in_db_not_in_reference']}")
    typer.echo(f"printed labels correct: {acc['printed_label']['correct']}/{acc['printed_label']['checked']}; rotated pages flagged by pipeline: "
               f"{acc['rotated_pages_detected']['pipeline_nonzero_content_rotation']}/{acc['rotated_pages_detected']['reference_rotated_pages']}")

    def line(name: str, m: dict[str, Any]) -> None:
        typer.echo(f"  {name:<26} correct {m['correct']:>6} / ref {m['expected']:>6} / extracted {m['predicted']:>6} | missing {m['missing']:>5} extra {m['extra']:>5} "
                   f"| P {_pct(m['precision'])} R {_pct(m['recall'])} F1 {_pct(m['f1'])}")

    typer.echo("ALL PAGES")
    for k in ("words", "numbers_strict", "numbers_value", "verified_words", "verified_numbers_strict"):
        line(k, report["overall_all_pages"][k])
    for b, data in report["buckets"].items():
        typer.echo(f"BUCKET {b}: {data['pages']} pages" + (f" {data['page_list']}" if b != "complete" else "") + f" - {report['bucket_reasons'][b]}")
        for k in ("words", "numbers_strict"):
            line(k, data[k])
    fc = report["pages_fully_correct_in_complete_bucket"]
    typer.echo(f"pages with zero token errors (complete-reference bucket): {fc['count']}/{fc['of']}")
    typer.echo("worst pages:")
    for p in report["worst_pages"]:
        typer.echo(f"  p{p['page']:>3} [{p['bucket']}, {p['page_status']}] words -{p['word_missing']} +{p['word_extra']}; numbers -{p['number_missing']} +{p['number_extra']}"
                   f"; missing e.g. {p['missing_words_sample'][:4]} {p['missing_numbers'][:4]}")
    typer.echo(f"reports: {jpath}  {cpath}")
    _finish(report, strict)


@app.command("fields")
def fields(db: DbOpt = None, document_id: Annotated[str | None, typer.Option("--document-id")] = None,
           reference: RefOpt = None, strict: StrictOpt = False) -> None:
    """Exact-field accuracy of table reference fields looked up in the pipeline's table_cells."""
    frozen = _frozen_or_warn(reference)
    qs = ref.load_questions(reference)
    conn = scoring.open_readonly(str(_db(db)))
    try:
        report = scoring.score_fields(conn, qs, document_id)
    except LookupError as exc:
        typer.echo(f"cannot score: {exc}", err=True)
        raise typer.Exit(2) from exc
    finally:
        conn.close()
    report["reference_freeze"] = frozen
    path = _write_json("eval_fields.json", report)
    typer.echo("matching rules:")
    for r in report["matching_rules"]:
        typer.echo(f"  - {r}")
    o, m = report["outcomes"], report["metrics"]
    typer.echo(f"required fields: {report['required_fields']} (distinct cells: {report['distinct_cells']['required']}) | "
               f"correct {o['correct']} incorrect {o['incorrect']} uncertain {o['uncertain']} missing {o['missing']}")
    typer.echo(f"exact-field accuracy = {o['correct']}/{report['required_fields']} = {_pct(report['exact_field_accuracy'])}; "
               f"precision {m['correct']}/{m['predicted']} = {_pct(m['precision'])}; recall {m['correct']}/{m['expected']} = {_pct(m['recall'])}; F1 {_pct(m['f1'])}")
    typer.echo(f"by group: {report['by_group']}")
    for e in report["errors"]:
        typer.echo(f"  {e['outcome'].upper():<9} {e['field']} p{e['page']} row={e['row_label']!r} col={e['column']!r} expected {e['expected_printed']!r}: {e.get('reason')}")
    typer.echo(f"report: {path}")
    _finish(report, strict)


@app.command("answers")
def answers(db: DbOpt = None, reference: RefOpt = None,
            all_extra: Annotated[bool, typer.Option("--all-extra", help="Count extra questions that were never asked as missing.")] = False,
            strict: StrictOpt = False) -> None:
    """Grade stored answers (claims, units, periods, scope, citations, abstentions) against questions.json."""
    frozen = _frozen_or_warn(reference)
    qs = ref.load_questions(reference)
    pages = ref.load_page_tokens(reference)
    conn = scoring.open_readonly(str(_db(db)))
    try:
        report = scoring.score_answers(conn, qs, pages, include_unasked_extra=all_extra)
    finally:
        conn.close()
    report["reference_freeze"] = frozen
    path = _write_json("eval_answers.json", report)
    typer.echo(f"questions graded {report['questions_graded']} (answered {report['questions_answered']}); fully correct (structured): {report['questions_fully_correct_structured']}")
    for mode in ("structured", "text_match_weaker"):
        s = report[mode]
        typer.echo(f"{mode}: required {s['required_fields']} | correct {s['correct']} incorrect {s['incorrect']} missing {s['missing']} "
                   f"not-gradable {s['not_gradable_no_claims']} false-positive claims {s['false_positive_claims']} | "
                   f"accuracy {_pct(s['exact_field_accuracy'])} P {_pct(s['precision'])} R {_pct(s['recall'])} F1 {_pct(s['f1'])}")
    for q in report["questions"]:
        if not q.get("graded"):
            continue
        if not q["answered"]:
            typer.echo(f"  {q['question']}: NO STORED ANSWER")
            continue
        graded = q["structured"] or q["text_match"]
        bad = [g for g in graded if g["outcome"] != "correct"]
        fps = [e for e in q["extra_claims"] if e["verdict"] == "unsupported"]
        typer.echo(f"  {q['question']} [{q['mode']}, status {q['status']}]: {len(graded) - len(bad)}/{len(graded)} fields correct; unsupported extra claims {len(fps)}")
        for g in bad:
            typer.echo(f"      {g['outcome'].upper()} {g['field']} expected {g['expected']!r}: {g.get('reason')}")
        for e in fps:
            typer.echo(f"      FALSE POSITIVE claim #{e['claim_index']} value {e['value']!r} pages {e['pages']}: {e['reason']}")
    typer.echo(f"report: {path}")
    _finish(report, strict)


@app.command("chunks")
def chunks(db: DbOpt = None, document_id: Annotated[str | None, typer.Option("--document-id")] = None,
           reference: RefOpt = None, strict: StrictOpt = False) -> None:
    """Unit->chunk coverage, index reconciliation (FTS + vectors) and reference-field findability."""
    frozen = _frozen_or_warn(reference)
    qs = ref.load_questions(reference)
    conn = scoring.open_readonly(str(_db(db)))
    try:
        report = scoring.score_chunks(conn, qs, document_id)
    finally:
        conn.close()
    report["reference_freeze"] = frozen
    path = _write_json("eval_chunks.json", report)
    c, i, f = report["coverage"], report["index"], report["reference_fields"]
    typer.echo(f"units {c['units']}: exactly one primary chunk {c['units_with_exactly_one_primary_chunk']}; orphan {c['orphan_units']} {c['orphan_units_by_kind']}; "
               f"multi-primary {len(c['units_with_multiple_primary_chunks'])}")
    typer.echo(f"chunks {i['chunks']}: without primary unit {len(c['chunks_without_primary_unit'])}; duplicate content {len(c['duplicate_content_chunks'])}; "
               f"dangling chunk_units {len(c['chunk_units_pointing_at_missing_unit']) + len(c['chunk_units_pointing_at_missing_chunk'])}")
    typer.echo(f"index: fts rows {i['fts_rows']}, vector rows {i['vector_rows']}; missing fts {len(i['chunks_missing_fts'])}, missing vector {len(i['chunks_missing_vector'])}, "
               f"fts duplicates {len(i['fts_duplicates'])}, fts orphans {len(i['fts_orphans'])}, vector orphans {len(i['vector_orphans'])}, stale vectors {len(i['vector_stale'])}, "
               f"bad vector size {len(i['vector_bad_size'])}")
    typer.echo(f"reference fields findable in owning chunk: {f['found_in_owning_chunk']}/{f['required']} (page-chunk only {f['page_chunk_only']}, missing {f['missing']})"
               + (f" ERROR {f['error']}" if f["error"] else ""))
    for r in f["not_found"]:
        typer.echo(f"  {r['outcome'].upper()} {r['field']} p{r['page']} {r['expected_printed']!r}: {r.get('reason')}")
    typer.echo(f"report: {path}")
    _finish(report, strict)


@app.command("build-reference")
def build_reference_cmd(
    supplied_pdf: Annotated[Path, typer.Option("--supplied", help="The attachment as extracted from the .eml")],
    original_pdf: Annotated[Path, typer.Option("--original", help="Publisher's native-text PDF")],
    reference: RefOpt = None,
    work_dir: Annotated[Path | None, typer.Option("--work-dir")] = None,
) -> None:
    """(Re)build page_correspondence, pages/*.txt and page_tokens.jsonl from the publisher PDF.
    Does not touch questions.json; run `eval freeze` afterwards."""
    from . import build_reference as br

    base = reference or ref.reference_dir()
    work = work_dir or (get_settings().data_dir / "reference-work")
    n = br.page_count(original_pdf)
    corr = br.page_correspondence(supplied_pdf, original_pdf, work)
    br.write_correspondence(corr, base / "page_correspondence.json", base / "page_correspondence.csv")
    typer.echo(f"correspondence: {corr['verdict']} {corr.get('summary', {}).get('status_counts')}")
    br.build_page_texts(original_pdf, base / "pages", n)
    review_path = base / "image_text_review.json"
    review = json.loads(review_path.read_text(encoding="utf-8")) if review_path.exists() else {}
    totals = br.build_page_tokens(base / "pages", base / "page_tokens.jsonl", n, correspondence=corr,
                                  images=br.raster_images_per_page(original_pdf), split_texts=br.pdfium_split_texts(original_pdf),
                                  rotations=br.text_rotation_per_page(original_pdf), image_text_review=review)
    typer.echo(json.dumps(totals))


@app.command("freeze")
def freeze(
    source_url: Annotated[str, typer.Option("--source-url")],
    downloaded_at: Annotated[str, typer.Option("--downloaded-at")],
    supplied_pdf: Annotated[Path, typer.Option("--supplied")],
    reference: RefOpt = None,
) -> None:
    """Write MANIFEST.json (sha256 of every reference file, source identity, tool versions)."""
    from . import build_reference as br

    base = reference or ref.reference_dir()
    originals = sorted((base / "source").glob("*.pdf"))
    if len(originals) != 1:
        typer.echo("expected exactly one PDF in reference/source", err=True)
        raise typer.Exit(2)
    problems = ref.verify_calculations(ref.load_questions(base))
    if problems:
        typer.echo("refusing to freeze: " + "; ".join(problems), err=True)
        raise typer.Exit(1)
    pages = ref.load_page_tokens(base)
    corr = json.loads((base / "page_correspondence.json").read_text(encoding="utf-8"))
    qs = ref.load_questions(base)
    manifest = ref.build_manifest(
        base,
        source={"url": source_url, "downloaded_at": downloaded_at, "file": originals[0].relative_to(base).as_posix(),
                "bytes": originals[0].stat().st_size, "sha256": ref.sha256_file(originals[0]), "pages": br.page_count(originals[0])},
        supplied={"file": supplied_pdf.name, "bytes": supplied_pdf.stat().st_size, "sha256": ref.sha256_file(supplied_pdf),
                  "pages": br.page_count(supplied_pdf)},
        tools=br.tool_versions(),
        summary={"pages": len(pages), "word_tokens": sum(len(p.words) for p in pages.values()),
                 "numeric_tokens": sum(len(p.numbers) for p in pages.values()),
                 "correspondence_verdict": corr["verdict"], "correspondence_status_counts": corr["summary"]["status_counts"],
                 "questions": sum(1 for q in qs if q["group"] == "email"), "extra_questions": sum(1 for q in qs if q["group"] == "extra"),
                 "fields": sum(len(q["fields"]) for q in qs)},
    )
    (base / ref.MANIFEST_NAME).write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    typer.echo(f"frozen {manifest['file_count']} files at {manifest['frozen_at']}")


@app.command("controls")
def controls_cmd(
    as_json: Annotated[bool, typer.Option("--json", help="Print the full report as JSON instead of the table.")] = False,
    skip_llm: Annotated[bool, typer.Option("--skip-llm", help="Do not call the real LLM (control 10a is then NOT RUN).")] = False,
    only: Annotated[list[str] | None, typer.Option("--only", help="Run only these control numbers (repeatable), e.g. --only 3.")] = None,
    keep: Annotated[bool, typer.Option("--keep", help="Keep the throwaway data directories for inspection.")] = False,
) -> None:
    """A05 negative controls: inject each failure for real, read the outcome back, PASS/FAIL per control.
    Runs in throwaway data directories; never touches the project database. Exit 1 if any control fails."""
    from . import controls

    reports = _reports_dir()  # resolved before any control redirects the data directory
    try:
        report = controls.run_controls(skip_llm=skip_llm, only=only, keep=keep, log=lambda m: typer.echo(m, err=True))
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(64) from exc
    path = controls.write_report(report, reports)
    if as_json:
        typer.echo(json.dumps(report, indent=1, ensure_ascii=False, default=str))
    else:
        controls.print_table(report)
        typer.echo(f"report: {path}")
    raise typer.Exit(0 if report["ok"] else 1)
