"""The report exporter must preserve evidence and work without remote assets."""

import pytest

from tools.render_research_report import MarkdownRenderer, ReportRenderError, render_report


def test_report_embeds_local_images_math_and_unique_navigation(tmp_path):
    image = tmp_path / "plot.svg"
    image.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="2" height="2"><rect width="2" height="2"/></svg>')
    source = tmp_path / "report.md"
    source.write_text(
        "# Research <draft>\n\n## Evidence\n\n"
        "The probability is $p + \\delta$. **Keep the assumptions.**\n\n"
        "$$\n\\Pr[A] \\leq p + \\delta\n$$\n\n"
        "![Measured results](plot.svg)\n\n"
        "## Evidence\n\n[Source](https://example.org/paper) and `x < y`.\n",
        encoding="utf-8",
    )
    output = render_report(source, tmp_path / "report.html")
    document = output.read_text(encoding="utf-8")
    assert '<h1 id="research-draft">Research &lt;draft&gt;</h1>' in document
    assert 'id="evidence"' in document and 'id="evidence-2"' in document
    assert 'href="#evidence-2"' in document
    assert document.count('src="data:image/svg+xml;base64,') == 3
    assert '<figcaption>Measured results</figcaption>' in document
    assert '<strong>Keep the assumptions.</strong>' in document
    assert '<code>x &lt; y</code>' in document
    assert 'src="http' not in document and '<script' not in document
    assert 'href="https://example.org/paper"' in document
    assert len(list((tmp_path / ".render-work" / "math").glob("*.svg"))) == 2


def test_tables_keep_escaped_and_code_pipes_inside_the_cell(tmp_path):
    renderer = MarkdownRenderer(tmp_path, tmp_path / "work")
    output = renderer.blocks([
        "| Method | Expression |", "| :--- | ---: |",
        r"| a\|b | `x|y` |",
    ])
    assert output.count("<th ") == 2
    assert output.count("<td ") == 2
    assert "a|b" in output
    assert "<code>x|y</code>" in output
    assert 'text-align:right' in output


def test_lists_code_fences_and_blockquotes_preserve_structure(tmp_path):
    renderer = MarkdownRenderer(tmp_path, tmp_path / "work")
    output = renderer.blocks([
        "10. First", "    - Nested", "11. Second", "",
        "> **Assumption:** independent keys.", "",
        "```python", "assert x < y", "```",
    ])
    assert '<ol start="10">' in output
    assert "<ul><li><p>Nested</p></li></ul>" in output
    assert output.count("<li>") == 3
    assert "<blockquote><p><strong>Assumption:</strong> independent keys.</p></blockquote>" in output
    assert '<pre><code class="language-python">assert x &lt; y</code></pre>' in output


@pytest.mark.parametrize("source, match", [
    ("$$\n\\unknownmacro{x}\n$$", "Cannot render math expression"),
    ("The bound is $p + q.", "Unclosed inline math"),
    ("$$\nx + y", "Unclosed display math"),
    ("![Remote](https://example.org/plot.png)", "Only local or embedded images"),
    ("[Bad](javascript:alert(1))", "Unsafe link target"),
    ("| A | B |\n| --- | --- |\n| only-one |", "Table row has 1 cells"),
])
def test_export_refuses_silent_content_loss_or_remote_images(tmp_path, source, match):
    renderer = MarkdownRenderer(tmp_path, tmp_path / "work")
    with pytest.raises(ReportRenderError, match=match):
        renderer.document(source)


def test_render_does_not_overwrite_markdown_source(tmp_path):
    source = tmp_path / "report.md"
    source.write_text("# Evidence", encoding="utf-8")
    with pytest.raises(ReportRenderError, match="must differ"):
        render_report(source, source)
    assert source.read_text(encoding="utf-8") == "# Evidence"


def test_standalone_comments_are_hidden_but_comment_examples_are_preserved(tmp_path):
    renderer = MarkdownRenderer(tmp_path, tmp_path / "work")
    output = renderer.blocks([
        "# Report", "<!-- BEGIN VERIFIED NUMERIC APPENDIX -->", "",
        "<!--", "Internal multiline editing marker", "-->", "",
        "## Results", "Measured evidence.", "<!-- END VERIFIED NUMERIC APPENDIX -->", "",
        "```html", "<!-- visible code example -->", "```", "",
        "An inline <!-- visible prose example --> remains verbatim.",
    ])
    assert "VERIFIED NUMERIC APPENDIX" not in output
    assert "Internal multiline editing marker" not in output
    assert "<p>Measured evidence.</p>" in output
    assert "&lt;!-- visible code example --&gt;" in output
    assert "&lt;!-- visible prose example --&gt;" in output


def test_property_column_width_is_scoped_to_property_tables(tmp_path):
    renderer = MarkdownRenderer(tmp_path, tmp_path / "work")
    output = renderer.blocks([
        "| Intended property | Evidence |", "| --- | --- |",
        "| Non-invertibility | Conditional privacy |", "",
        "| Dataset | EER |", "| --- | --- |", "| DB2A | 3.48% |",
    ])
    assert output.count('<table class="property-table">') == 1
    assert output.count("<table>") == 1
