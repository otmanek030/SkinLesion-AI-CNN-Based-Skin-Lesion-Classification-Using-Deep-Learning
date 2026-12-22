"""Build the PDF report from report.md.

    pip install markdown pypdf
    python reports/report/build_report.py

Needs Google Chrome, Microsoft Edge or Chromium, which prints the page to PDF.
If none is found, set the BROWSER_PATH environment variable to its program file.
The PDF is written to reports/SkinLesion_AI_report.pdf (change it with --output).

To put names on the cover, fill in students, supervisor, programme and
institution at the top of report.md, then run the script again.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import tempfile
from html import escape
from pathlib import Path

import markdown
from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
COVER_FIELDS = [("students", "Student(s)"), ("supervisor", "Supervisor"), ("programme", "Programme"),
                ("institution", "Institution"), ("date", "Date")]
ABBREVIATIONS = [
    ("ACK", "Actinic keratosis"), ("BCC", "Basal cell carcinoma"), ("CNN", "Convolutional neural network"),
    ("EXIF", "Exchangeable image file format"), ("MEL", "Melanoma"), ("NEV", "Melanocytic nevus"),
    ("ReLU", "Rectified linear unit"), ("RQ", "Research question"), ("SCC", "Squamous cell carcinoma"),
    ("SEK", "Seborrheic keratosis"), ("TP, FP, FN", "True positives, false positives, false negatives"),
]


# --------------------------------------------------------------------------
# Markdown -> HTML
# --------------------------------------------------------------------------
def read_source() -> tuple[dict[str, str], str]:
    """Split report.md into its header fields and its Markdown body."""
    _, header, body = (HERE / "report.md").read_text(encoding="utf-8").split("---\n", 2)
    fields = dict(line.split(":", 1) for line in header.strip().splitlines())
    return {k.strip(): v.strip() for k, v in fields.items()}, body


def heading_id(title: str) -> str:
    number = re.match(r"(\d+(?:\.\d+)?)\.? ", title)
    return "sec-" + (number[1].replace(".", "-") if number else re.sub(r"\W+", "-", title.lower()).strip("-"))


def add_structure(html: str) -> str:
    """Give headings, figures, tables and references an anchor, and link to them from the text."""
    html = re.sub(r"<h([23])>(.*?)</h\1>",
                  lambda m: f'<h{m[1]} id="{heading_id(m[2])}">{m[2]}</h{m[1]}>', html)
    for title in ("Abstract", "1. Introduction"):
        html = html.replace(f'<h2 id="{heading_id(title)}">', f'<h2 class="new-page" id="{heading_id(title)}">')

    def figure(m: re.Match) -> str:
        kind = ' class="screenshot"' if "app_" in m[1] else ""
        return (f'<figure{kind} id="figure-{m[2]}">{m[1]}<figcaption><strong>Figure {m[2]}.</strong>{m[3]}'
                "</figcaption></figure>")

    html = re.sub(r"<p>(<img [^>]*>)</p>\s*<p><strong>Figure (\d+)\.</strong>(.*?)</p>", figure, html, flags=re.S)
    html = re.sub(r"<p><strong>Table (\d+)\.</strong>(.*?)</p>\s*(<table>.*?</table>)",
                  r'<figure class="table" id="table-\1"><figcaption><strong>Table \1.</strong>\2</figcaption>\3</figure>',
                  html, flags=re.S)

    html = re.sub(r"<p>\[(\d+)\] (.*?)</p>", r'<p class="ref" id="ref-\1"><span>&#91;\1&#93;</span><span>\2</span></p>',
                  html, flags=re.S)
    references = set(re.findall(r'id="ref-(\d+)"', html))

    def cite(m: re.Match) -> str:
        numbers = m[1].split(", ")
        if not set(numbers) <= references:  # an interval such as [0, 1]
            return m[0]
        return "[" + ",&nbsp;".join(f'<a href="#ref-{n}">{n}</a>' for n in numbers) + "]"

    html = re.sub(r"\[(\d+(?:, \d+)*)\]", cite, html)
    html = re.sub(r"\b(Figure|Table) (\d+)\b(?!\.</strong>)",
                  lambda m: f'<a href="#{m[1].lower()}-{m[2]}">{m[1]}&nbsp;{m[2]}</a>', html)
    return re.sub(r"\bSection ((\d+)(?:\.(\d))?)\b",
                  lambda m: f'<a href="#sec-{m[1].replace(".", "-")}">Section&nbsp;{m[1]}</a>', html)


def keep_together(html: str) -> str:
    """Stop lines from breaking inside "224 × 224", "9 of 35", "10 MB", "macro F1" or "PAD-UFES-20"."""
    html = re.sub(r"(?<=\d) (×|of) (?=\d)", r"&nbsp;\1&nbsp;", html)
    html = re.sub(r"(?<=\d) (?=MB\b)|(?<=[Mm]acro) (?=F1)|(?<=eighted) (?=F1)", "&nbsp;", html)
    return re.sub(r"PAD-UFES-20(?![^<>]*>)", '<span class="nowrap">PAD-UFES-20</span>', html)


def cover(fields: dict[str, str]) -> str:
    rows = "".join(f"<dt>{label}</dt>" + (f"<dd>{escape(fields[key])}</dd>" if fields.get(key) else '<dd class="blank"></dd>')
                   for key, label in COVER_FIELDS)
    return (f'<section class="cover"><p class="kind">{escape(fields["kind"])}</p><h1>{escape(fields["title"])}</h1>'
            f'<p class="subtitle">{escape(fields["subtitle"])}</p><dl>{rows}</dl>'
            '<p class="note">Educational prototype, not a diagnostic tool. The models described in this report '
            "must not be used for medical decisions.</p></section>")


def entry(anchor: str, label: str, level: int, pages: dict[str, int]) -> str:
    return (f'<a class="level-{level}" href="#{anchor}" data-page="{pages.get(anchor, "00")}">'
            f"<span>{label}</span><i></i></a>")


def contents(html: str, pages: dict[str, int]) -> str:
    """Table of contents, lists of figures and tables, abbreviations."""
    headings = re.findall(r'<h([23])(?: class="new-page")? id="([^"]+)">(.*?)</h', html)
    captions = re.findall(r'<figure[^>]* id="((figure|table)-\d+)">.*?<figcaption><strong>(.*?)</strong> ?(.*?)</figcaption>',
                          html, flags=re.S)

    def listing(kind: str) -> str:
        rows = []
        for anchor, this_kind, number, caption in captions:
            if this_kind == kind:
                plain = re.sub(r"<[^>]+>", "", caption)
                first_sentence = re.sub(r" ?\[[\d, ]+\]", "", re.split(r"[.:] ", plain)[0]).rstrip(".")
                rows.append(entry(anchor, f"{number} {first_sentence}", 0, pages))
        return "".join(rows)

    toc = "".join(entry(anchor, title, int(level), pages) for level, anchor, title in headings)
    abbreviations = "".join(f"<dt>{a}</dt><dd>{b}</dd>" for a, b in ABBREVIATIONS)
    return (f'<h2 class="new-page">Contents</h2><nav class="toc">{toc}</nav>'
            f'<section class="lists"><h2 class="new-page">Figures, tables and abbreviations</h2>'
            f'<h3>Figures</h3><nav class="toc">{listing("figure")}</nav>'
            f'<h3>Tables</h3><nav class="toc">{listing("table")}</nav>'
            f'<h3>Abbreviations</h3><dl class="abbreviations">{abbreviations}</dl></section>')


def page_html(fields: dict[str, str], body: str, pages: dict[str, int]) -> str:
    body = body.replace("<p>[[contents]]</p>", contents(body, pages))
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><base href="{HERE.as_uri()}/">'
            f'<title>{escape(fields["title"])}: {escape(fields["subtitle"])}</title>'
            f'<link rel="stylesheet" href="report.css"></head><body>{cover(fields)}{body}</body></html>')


# --------------------------------------------------------------------------
# HTML -> PDF
# --------------------------------------------------------------------------
def find_browser() -> str:
    candidates = [os.environ.get("BROWSER_PATH")]
    candidates += [shutil.which(n) for n in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge")]
    for root in filter(None, (os.environ.get(v) for v in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"))):
        candidates += [f"{root}/Google/Chrome/Application/chrome.exe", f"{root}/Microsoft/Edge/Application/msedge.exe"]
    candidates.append("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    for path in filter(None, candidates):
        if Path(path).is_file():
            return path
    raise SystemExit("Chrome, Edge or Chromium not found. Set BROWSER_PATH to the browser's program file.")


def print_pdf(browser: str, html: str, pdf: Path, workdir: Path) -> None:
    source = workdir / "report.html"
    source.write_text(html, encoding="utf-8")
    command = [browser, "--headless", "--disable-gpu", f"--user-data-dir={workdir / 'profile'}",
               "--no-pdf-header-footer", "--generate-pdf-document-outline", f"--print-to-pdf={pdf}", source.as_uri()]
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        command.insert(1, "--no-sandbox")  # Chrome refuses its sandbox when run as root (containers)
    pdf.unlink(missing_ok=True)
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if not pdf.exists():
        raise SystemExit(f"The browser did not write the PDF:\n{result.stderr}")


def anchor_pages(pdf: Path) -> dict[str, int]:
    reader = PdfReader(pdf)
    return {name.lstrip("/"): reader.get_destination_page_number(dest) + 1
            for name, dest in reader.named_destinations.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the PDF report")
    parser.add_argument("--output", type=Path, default=HERE.parent / "SkinLesion_AI_report.pdf")
    output = parser.parse_args().output.resolve()

    fields, source = read_source()
    body = markdown.markdown(source, extensions=["tables", "fenced_code", "sane_lists", "smarty"],
                             extension_configs={"smarty": {"smart_dashes": False, "smart_ellipses": False}})
    body = keep_together(add_structure(body))
    browser = find_browser()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        draft = Path(tmp) / "draft.pdf"
        print_pdf(browser, page_html(fields, body, {}), draft, Path(tmp))  # first pass finds the page numbers
        pages = anchor_pages(draft)
        print_pdf(browser, page_html(fields, body, pages), draft, Path(tmp))
        if anchor_pages(draft) != pages:
            raise SystemExit("The page numbers moved between the two passes; the contents would be wrong.")
        shutil.copyfile(draft, output)
    print(f"Wrote {output} ({len(PdfReader(output).pages)} pages)")


if __name__ == "__main__":
    main()
