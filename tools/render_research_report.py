"""Render a local Markdown research report to self-contained HTML and optional PDF.

This deliberately small renderer uses the standard library and matplotlib, which
are already used by the research project. It does not download scripts, fonts,
images, or packages. Unsupported math raises an error instead of disappearing
from the exported report.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import mimetypes
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid


class ReportRenderError(ValueError):
    """The source cannot be rendered faithfully by the supported subset."""


STYLE = """
:root { color-scheme: light; --ink: #192333; --muted: #526174; --rule: #d7e0e8; }
* { box-sizing: border-box; }
body { margin: 0; background: #edf1f5; color: var(--ink); font: 11pt/1.58 Georgia, Cambria, serif; }
main { max-width: 1000px; margin: 30px auto; padding: 56px 68px; background: #fff; box-shadow: 0 5px 30px #19354a16; }
h1,h2,h3,h4,h5,h6 { font-family: Calibri, Arial, sans-serif; line-height: 1.25; color: #14334b; break-after: avoid; }
h1 { font-size: 29pt; margin: 0 0 24px; padding-bottom: 20px; border-bottom: 3px solid #267a8f; }
h2 { font-size: 19pt; margin: 36px 0 12px; padding-bottom: 7px; border-bottom: 1px solid var(--rule); }
h3 { font-size: 14pt; margin: 25px 0 10px; }
h4,h5,h6 { font-size: 11.5pt; margin: 20px 0 8px; }
p { margin: 10px 0; orphans: 3; widows: 3; }
a { color: #146679; overflow-wrap: anywhere; text-decoration-thickness: 0.06em; text-underline-offset: 0.15em; }
strong { color: #102f45; }
code,pre { font-family: Consolas, 'Courier New', monospace; }
code { font-size: .87em; background: #edf2f5; border-radius: 3px; padding: 1px 4px; overflow-wrap: anywhere; }
pre { background: #f3f6f8; border: 1px solid var(--rule); padding: 14px 16px; white-space: pre-wrap; overflow-wrap: anywhere; font-size: 9pt; line-height: 1.45; }
pre code { padding: 0; background: none; border-radius: 0; font-size: inherit; }
table { width: 100%; border-collapse: collapse; margin: 16px 0 20px; font: 9.1pt/1.4 Calibri, Arial, sans-serif; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th,td { border: 1px solid #ced9e2; padding: 8px 9px; vertical-align: top; overflow-wrap: anywhere; }
th { background: #e9f1f5; color: #173c52; font-weight: 700; }
tbody tr:nth-child(even) { background: #f8fafb; }
.property-table th:first-child,.property-table td:first-child { width: 15%; min-width: 7.5em; overflow-wrap: normal; word-break: normal; }
ul,ol { padding-left: 25px; margin: 10px 0 14px; }
li { margin: 4px 0; }
li > p { margin: 4px 0; }
blockquote { margin: 18px 0; padding: 4px 18px; border-left: 4px solid #3e8497; background: #f1f7f9; }
hr { border: 0; border-top: 1px solid var(--rule); margin: 28px 0; }
figure { margin: 24px 0; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; height: auto; }
figcaption { margin-top: 8px; font: 9.5pt/1.4 Calibri, Arial, sans-serif; color: var(--muted); }
.inline-image { max-width: 100%; height: auto; }
.math-inline { display: inline-block; max-width: 100%; vertical-align: -0.22em; }
.math-display { text-align: center; margin: 18px 0; padding: 5px 0; break-inside: avoid; overflow-x: auto; }
.math-display img { max-width: 100%; height: auto; }
.contents { padding: 15px 22px; margin: 28px 0 34px; border: 1px solid var(--rule); background: #f7fafc; font: 10.5pt/1.6 Calibri, Arial, sans-serif; }
.contents h2 { border: 0; margin: 0 0 9px; padding: 0; font-size: 15pt; }
.contents ol { list-style: none; padding: 0; margin: 0; }
.contents li { margin: 3px 0; }
.contents .level-3 { margin-left: 18px; font-size: 10pt; }
.contents a { text-decoration: none; }
@page { size: A4; margin: 18mm 16mm 20mm;
  @bottom-center { content: "Page " counter(page) " of " counter(pages); font: 8pt Arial, sans-serif; color: #5b6570; }
}
@media print {
  html,body { background: white; font-size: 10pt; print-color-adjust: exact; -webkit-print-color-adjust: exact; }
  main { max-width: none; margin: 0; padding: 0; box-shadow: none; }
  h1 { font-size: 25pt; }
  h2 { font-size: 17pt; margin-top: 26px; }
  h3 { font-size: 12.5pt; }
  h1,h2,h3,h4,h5,h6 { scroll-margin-top: 0; }
  a { color: #164e65; }
  pre { font-size: 8pt; }
  table { font-size: 8.2pt; }
  th,td { padding: 6px 7px; }
  .contents { break-after: page; }
  .math-display { overflow: visible; }
}
"""


class MathRenderer:
    def __init__(self, work_dir: Path):
        self.cache = work_dir / "math"
        self.cache.mkdir(parents=True, exist_ok=True)
        # Set this before importing matplotlib, including on first import.
        config_dir = work_dir / "matplotlib"
        config_dir.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(config_dir.resolve())

    def render(self, formula: str, display: bool = False) -> str:
        formula = " ".join(formula.split())
        if not formula:
            raise ReportRenderError("Empty math expression.")
        point_size = 13 if display else 11
        digest = hashlib.sha256(f"mathtext-v1|{point_size}|{formula}".encode()).hexdigest()
        svg_path = self.cache / f"{digest}.svg"
        if not svg_path.exists():
            from matplotlib.font_manager import FontProperties
            from matplotlib.mathtext import math_to_image

            buffer = io.BytesIO()
            try:
                math_to_image(
                    f"${formula}$", buffer, prop=FontProperties(size=point_size),
                    format="svg", color="#192333",
                )
            except Exception as exc:
                raise ReportRenderError(
                    f"Cannot render math expression {formula!r}: {exc}\n"
                    "Use matplotlib mathtext syntax; environments such as align "
                    "and equation are unsupported."
                ) from exc
            svg_path.write_bytes(buffer.getvalue())
        svg = svg_path.read_bytes()
        size = re.search(rb'<svg\b[^>]*\bwidth="([0-9.]+)pt"\s+height="([0-9.]+)pt"', svg)
        if size is None:
            raise ReportRenderError(f"Cannot determine equation dimensions: {svg_path}")
        width_pt, height_pt = (float(value) for value in size.groups())
        uri = "data:image/svg+xml;base64," + base64.b64encode(svg).decode("ascii")
        alt = html.escape(formula, quote=True)
        if display:
            return f'<div class="math-display"><img src="{uri}" alt="{alt}" style="width:{width_pt / 72:.5f}in"></div>'
        return f'<img class="math-inline" src="{uri}" alt="{alt}" style="height:{height_pt / point_size:.5f}em;width:{width_pt / point_size:.5f}em">'


class MarkdownRenderer:
    """A safe subset: headings, paragraphs, tables, lists, links, math, images."""

    _list_item = re.compile(r"^(\s*)([-+*]|\d+[.)])\s+(.*)$")
    _heading = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
    _table_separator = re.compile(r"^\s*:?-{3,}:?\s*$")

    def __init__(self, source_dir: Path, work_dir: Path):
        self.source_dir = source_dir.resolve()
        self.math = MathRenderer(work_dir)
        self.headings: list[tuple[int, str, str]] = []
        self._ids: dict[str, int] = {}

    @staticmethod
    def _image_uri(path: Path) -> str:
        if not path.is_file():
            raise ReportRenderError(f"Image file does not exist: {path}")
        mime = mimetypes.guess_type(path.name)[0]
        if mime not in {"image/png", "image/svg+xml", "image/jpeg", "image/gif", "image/webp"}:
            raise ReportRenderError(f"Unsupported image format: {path}")
        return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")

    def _image(self, alt: str, target: str, figure: bool = False) -> str:
        target = target.strip().strip("<>")
        if re.match(r"^[a-zA-Z][\w+.-]*:", target) and not re.match(r"^[a-zA-Z]:[\\/]", target):
            if target.startswith("data:image/"):
                uri = target
            else:
                raise ReportRenderError(f"Only local or embedded images are supported: {target}")
        else:
            image_path = Path(target)
            if not image_path.is_absolute():
                image_path = self.source_dir / image_path
            uri = self._image_uri(image_path)
        image = f'<img class="inline-image" src="{html.escape(uri, quote=True)}" alt="{html.escape(alt, quote=True)}">'
        if figure:
            caption = f"<figcaption>{self.inline(alt)}</figcaption>" if alt else ""
            return f"<figure>{image}{caption}</figure>"
        return image

    def inline(self, source: str) -> str:
        """Parse inline syntax without permitting arbitrary source HTML."""
        output: list[str] = []
        pos = 0
        plain: list[str] = []

        def flush() -> None:
            if plain:
                output.append(html.escape("".join(plain)))
                plain.clear()

        while pos < len(source):
            char = source[pos]
            if char == "\\" and pos + 1 < len(source) and source[pos + 1] in "\\`*_{}[]()#+-.!|$":
                plain.append(source[pos + 1])
                pos += 2
                continue
            if char == "`":
                marker = re.match(r"`+", source[pos:]).group(0)
                end = source.find(marker, pos + len(marker))
                if end != -1:
                    flush()
                    content = source[pos + len(marker):end].replace("\n", " ")
                    output.append(f"<code>{html.escape(content)}</code>")
                    pos = end + len(marker)
                    continue
            if char == "$" and not source.startswith("$$", pos):
                end = pos + 1
                while end < len(source):
                    if source[end] == "$" and source[end - 1] != "\\":
                        break
                    end += 1
                if end < len(source):
                    flush()
                    output.append(self.math.render(source[pos + 1:end]))
                    pos = end + 1
                    continue
                raise ReportRenderError(f"Unclosed inline math expression: {source[pos:]!r}; escape literal currency as \\$.")
            if source.startswith("$$", pos):
                raise ReportRenderError("Display math delimiters $$ must be on separate lines.")
            if source.startswith("**", pos) or source.startswith("__", pos):
                marker = source[pos:pos + 2]
                end = source.find(marker, pos + 2)
                if end != -1:
                    flush()
                    output.append(f"<strong>{self.inline(source[pos + 2:end])}</strong>")
                    pos = end + 2
                    continue
            if char in "*_" and (pos == 0 or not source[pos - 1].isalnum()):
                end = source.find(char, pos + 1)
                if end != -1 and (end + 1 == len(source) or not source[end + 1].isalnum()):
                    flush()
                    output.append(f"<em>{self.inline(source[pos + 1:end])}</em>")
                    pos = end + 1
                    continue
            if char == "[" or source.startswith("![", pos):
                is_image = char == "!"
                start = pos + (2 if is_image else 1)
                label_end = source.find("](", start)
                if label_end != -1:
                    target_start = label_end + 2
                    depth, cursor = 1, target_start
                    while cursor < len(source) and depth:
                        if source[cursor] == "(" and (cursor == 0 or source[cursor - 1] != "\\"):
                            depth += 1
                        elif source[cursor] == ")" and source[cursor - 1] != "\\":
                            depth -= 1
                        cursor += 1
                    if depth == 0:
                        flush()
                        label = source[start:label_end]
                        target = source[target_start:cursor - 1].strip().strip("<>")
                        if is_image:
                            output.append(self._image(label, target))
                        else:
                            if re.match(r"\s*(javascript|data|vbscript):", target, re.I):
                                raise ReportRenderError(f"Unsafe link target: {target}")
                            output.append(f'<a href="{html.escape(target, quote=True)}">{self.inline(label)}</a>')
                        pos = cursor
                        continue
            plain.append(char)
            pos += 1
        flush()
        return "".join(output)

    @staticmethod
    def _cells(line: str) -> list[str]:
        # Pipes in code spans and escaped pipes are cell contents, not separators.
        line = line.strip()
        if line.startswith("|"):
            line = line[1:]
        if line.endswith("|") and not line.endswith("\\|"):
            line = line[:-1]
        cells, cell, code_run = [], [], ""
        cursor = 0
        while cursor < len(line):
            char = line[cursor]
            if char == "\\" and cursor + 1 < len(line) and line[cursor + 1] == "|":
                cell.append("\\|")
                cursor += 2
                continue
            if char == "`":
                marker = re.match(r"`+", line[cursor:]).group(0)
                if not code_run:
                    code_run = marker
                elif code_run == marker:
                    code_run = ""
                cell.append(marker)
                cursor += len(marker)
                continue
            if char == "|" and not code_run:
                cells.append("".join(cell).strip())
                cell = []
            else:
                cell.append(char)
            cursor += 1
        cells.append("".join(cell).strip())
        return cells

    def _is_table(self, lines: list[str], index: int) -> bool:
        if index + 1 >= len(lines) or "|" not in lines[index]:
            return False
        cells = self._cells(lines[index + 1])
        return bool(cells) and all(self._table_separator.fullmatch(cell) for cell in cells)

    def _is_block_start(self, lines: list[str], index: int) -> bool:
        line = lines[index].strip()
        return bool(
            not line or line.startswith(("```", "~~~", ">", "<!--")) or line == "$$"
            or self._heading.match(line) or self._list_item.match(lines[index])
            or re.fullmatch(r"([-*_])(?:\s*\1){2,}", line)
            or self._is_table(lines, index)
            or re.fullmatch(r"!\[.*\]\(.+\)", line)
        )

    def blocks(self, lines: list[str]) -> str:
        output: list[str] = []
        cursor = 0
        while cursor < len(lines):
            line = lines[cursor]
            stripped = line.strip()
            if not stripped:
                cursor += 1
                continue
            if stripped.startswith("<!--"):
                # Source markers are editing aids. Only a comment occupying
                # complete lines is hidden; examples inside code or prose are
                # preserved by their respective parsers.
                comment_end = cursor
                while comment_end < len(lines) and "-->" not in lines[comment_end]:
                    comment_end += 1
                if comment_end < len(lines):
                    closing_line = lines[comment_end]
                    if not closing_line.split("-->", 1)[1].strip():
                        cursor = comment_end + 1
                        continue
            fence = re.match(r"^(`{3,}|~{3,})(.*)$", stripped)
            if fence:
                marker, language = fence.groups()
                language = language.strip()
                if language and not re.fullmatch(r"[\w+-]+", language):
                    raise ReportRenderError(f"Unsupported code fence language: {language}")
                cursor += 1
                content: list[str] = []
                while cursor < len(lines) and not re.fullmatch(rf"{re.escape(marker[0])}{{{len(marker)},}}\s*", lines[cursor].strip()):
                    content.append(lines[cursor])
                    cursor += 1
                if cursor == len(lines):
                    raise ReportRenderError("Unclosed code fence.")
                cursor += 1
                class_name = f' class="language-{html.escape(language, quote=True)}"' if language else ""
                output.append(f"<pre><code{class_name}>{html.escape(chr(10).join(content))}</code></pre>")
                continue
            if stripped == "$$":
                cursor += 1
                formula: list[str] = []
                while cursor < len(lines) and lines[cursor].strip() != "$$":
                    formula.append(lines[cursor])
                    cursor += 1
                if cursor == len(lines):
                    raise ReportRenderError("Unclosed display math block.")
                output.append(self.math.render("\n".join(formula), display=True))
                cursor += 1
                continue
            heading = self._heading.match(stripped)
            if heading:
                level, label = len(heading.group(1)), heading.group(2)
                plain = re.sub(r"[`*$]", "", label)
                base_id = re.sub(r"[^\w-]+", "-", plain.lower(), flags=re.UNICODE).strip("-") or "section"
                count = self._ids.get(base_id, 0) + 1
                self._ids[base_id] = count
                section_id = base_id if count == 1 else f"{base_id}-{count}"
                self.headings.append((level, plain, section_id))
                output.append(f'<h{level} id="{html.escape(section_id, quote=True)}">{self.inline(label)}</h{level}>')
                cursor += 1
                continue
            if re.fullmatch(r"([-*_])(?:\s*\1){2,}", stripped):
                output.append("<hr>")
                cursor += 1
                continue
            if stripped.startswith(">"):
                content = []
                while cursor < len(lines) and lines[cursor].lstrip().startswith(">"):
                    content.append(re.sub(r"^\s*> ?", "", lines[cursor], count=1))
                    cursor += 1
                output.append("<blockquote>" + self.blocks(content) + "</blockquote>")
                continue
            if self._is_table(lines, cursor):
                headers = self._cells(line)
                alignments = self._cells(lines[cursor + 1])
                if len(headers) != len(alignments):
                    raise ReportRenderError(f"Table header has {len(headers)} cells but separator has {len(alignments)}.")
                styles = ["center" if part.startswith(":") and part.endswith(":") else "right" if part.endswith(":") else "left" for part in alignments]
                header = "".join(f'<th style="text-align:{alignment}">{self.inline(value)}</th>' for value, alignment in zip(headers, styles))
                cursor += 2
                rows = []
                while cursor < len(lines) and lines[cursor].strip() and "|" in lines[cursor]:
                    cells = self._cells(lines[cursor])
                    if len(cells) != len(headers):
                        raise ReportRenderError(f"Table row has {len(cells)} cells; expected {len(headers)}: {lines[cursor]}")
                    rows.append("<tr>" + "".join(f'<td style="text-align:{alignment}">{self.inline(value)}</td>' for value, alignment in zip(cells, styles)) + "</tr>")
                    cursor += 1
                first_header = re.sub(r"[*_`]", "", headers[0]).strip().casefold()
                property_class = ' class="property-table"' if first_header == "property" or first_header.endswith(" property") else ""
                output.append(f"<table{property_class}><thead><tr>" + header + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>")
                continue
            item = self._list_item.match(line)
            if item:
                indent = len(item.group(1))
                ordered = item.group(2)[0].isdigit()
                tag = "ol" if ordered else "ul"
                first_number = int(re.match(r"\d+", item.group(2)).group(0)) if ordered else 1
                start_attr = f' start="{first_number}"' if first_number != 1 else ""
                rendered_items = []
                while cursor < len(lines):
                    current = self._list_item.match(lines[cursor])
                    if not current or len(current.group(1)) != indent or current.group(2)[0].isdigit() != ordered:
                        break
                    body = [current.group(3)]
                    continuation_indent = len(current.group(1)) + len(current.group(2)) + 1
                    cursor += 1
                    while cursor < len(lines):
                        candidate = lines[cursor]
                        next_item = self._list_item.match(candidate)
                        leading = len(candidate) - len(candidate.lstrip())
                        if next_item and len(next_item.group(1)) <= indent:
                            break
                        if candidate.strip() and leading <= indent:
                            break
                        if not candidate.strip():
                            lookahead = cursor + 1
                            while lookahead < len(lines) and not lines[lookahead].strip():
                                lookahead += 1
                            if lookahead >= len(lines):
                                cursor = lookahead
                                break
                            upcoming = self._list_item.match(lines[lookahead])
                            upcoming_indent = len(lines[lookahead]) - len(lines[lookahead].lstrip())
                            if upcoming_indent <= indent and not (upcoming and len(upcoming.group(1)) == indent):
                                break
                        body.append(candidate[min(leading, continuation_indent):])
                        cursor += 1
                    rendered_items.append("<li>" + self.blocks(body) + "</li>")
                output.append(f"<{tag}{start_attr}>" + "".join(rendered_items) + f"</{tag}>")
                continue
            figure = re.fullmatch(r"!\[(.*)\]\((.+)\)", stripped)
            if figure:
                output.append(self._image(figure.group(1), figure.group(2), figure=True))
                cursor += 1
                continue
            paragraph = [stripped]
            cursor += 1
            while cursor < len(lines) and not self._is_block_start(lines, cursor):
                paragraph.append(lines[cursor].strip())
                cursor += 1
            output.append("<p>" + self.inline(" ".join(paragraph)) + "</p>")
        return "\n".join(output)

    def document(self, markdown: str, title: str | None = None) -> str:
        body = self.blocks(markdown.splitlines())
        if title is None:
            title = next((label for level, label, _ in self.headings if level == 1), "Research report")
        toc_items = [f'<li class="level-{level}"><a href="#{html.escape(section_id, quote=True)}">{html.escape(label)}</a></li>' for level, label, section_id in self.headings if level in {2, 3}]
        toc = '<nav class="contents" aria-label="Table of contents"><h2>Contents</h2><ol>' + "".join(toc_items) + "</ol></nav>" if toc_items else ""
        if toc:
            first_h1_end = body.find("</h1>")
            if first_h1_end != -1:
                insertion = first_h1_end + len("</h1>")
                body = body[:insertion] + "\n" + toc + body[insertion:]
            else:
                body = toc + "\n" + body
        return f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(title)}</title><style>{STYLE}</style></head><body><main>{body}</main></body></html>\n'


def render_report(source: Path, destination: Path, work_dir: Path | None = None, title: str | None = None) -> Path:
    source, destination = source.resolve(), destination.resolve()
    if not source.is_file():
        raise ReportRenderError(f"Markdown source does not exist: {source}")
    if source == destination:
        raise ReportRenderError("The HTML destination must differ from the Markdown source.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    work_dir = (work_dir or destination.parent / ".render-work").resolve()
    renderer = MarkdownRenderer(source.parent, work_dir)
    document = renderer.document(source.read_text(encoding="utf-8-sig"), title)
    destination.write_text(document, encoding="utf-8")
    return destination


def find_browser(explicit: Path | None = None) -> Path:
    candidates = [explicit] if explicit else [
        Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),
        Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"),
        Path("C:/Program Files/Microsoft/Edge/Application/msedge.exe"),
    ]
    for candidate in candidates:
        if candidate is not None and candidate.is_file():
            return candidate.resolve()
    raise ReportRenderError("No supported local browser found; use --browser PATH for Chrome or Edge.")


def print_pdf(source_html: Path, output_pdf: Path, work_dir: Path, browser: Path | None = None) -> Path:
    source_html, output_pdf = source_html.resolve(), output_pdf.resolve()
    if source_html == output_pdf:
        raise ReportRenderError("The PDF destination must differ from the HTML source.")
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    profile_dir = work_dir.resolve() / f"browser-{uuid.uuid4().hex}"
    profile_dir.mkdir(parents=True, exist_ok=False)
    generated_pdf = profile_dir / "export.pdf"
    command = [
        str(find_browser(browser)), "--headless=new", "--disable-gpu",
        # Renderer input is generated script-free HTML with embedded assets. The
        # surrounding restricted process supplies isolation; Chromium's nested
        # Windows sandbox cannot initialize its GPU child in that environment.
        "--no-sandbox", "--disable-software-rasterizer", "--no-first-run",
        "--no-default-browser-check", "--disable-background-networking",
        "--disable-component-update", "--disable-sync", "--disable-extensions",
        "--metrics-recording-only", "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost",
        f"--user-data-dir={profile_dir}", f"--disk-cache-dir={profile_dir / 'cache'}",
        "--no-pdf-header-footer", "--allow-file-access-from-files",
        f"--print-to-pdf={generated_pdf}", source_html.as_uri(),
    ]
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=60, creationflags=flags)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ReportRenderError(f"Local PDF export failed: {exc}") from exc
    if result.returncode != 0 or not generated_pdf.is_file() or generated_pdf.stat().st_size < 100:
        detail = (result.stderr or result.stdout).strip()[-2500:]
        raise ReportRenderError(f"Local PDF export failed (exit {result.returncode}): {detail}")
    pdf_bytes = generated_pdf.read_bytes()
    if not pdf_bytes.startswith(b"%PDF-"):
        raise ReportRenderError(f"Browser output is not a PDF file: {generated_pdf}")
    output_pdf.write_bytes(pdf_bytes)
    return output_pdf


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local Markdown source")
    parser.add_argument("--html", type=Path, help="HTML destination (default: SOURCE.html)")
    parser.add_argument("--pdf", action="store_true", help="Also export SOURCE.pdf with a local browser")
    parser.add_argument("--pdf-path", type=Path, help="PDF destination; also enables PDF export")
    parser.add_argument("--browser", type=Path, help="Path to Chrome or Edge executable")
    parser.add_argument("--work-dir", type=Path, help="Cache/profile directory (default: HTML parent/.render-work)")
    parser.add_argument("--title", help="Override the HTML document title")
    args = parser.parse_args(argv)
    destination = args.html or args.source.with_suffix(".html")
    work_dir = args.work_dir or destination.resolve().parent / ".render-work"
    try:
        if args.pdf_path and args.pdf_path.resolve() == args.source.resolve():
            raise ReportRenderError("The PDF destination must differ from the Markdown source.")
        html_path = render_report(args.source, destination, work_dir, args.title)
        print(f"HTML: {html_path}")
        if args.pdf or args.pdf_path:
            pdf_path = print_pdf(html_path, args.pdf_path or destination.with_suffix(".pdf"), work_dir, args.browser)
            print(f"PDF: {pdf_path}")
    except ReportRenderError as exc:
        print(f"Report rendering error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
