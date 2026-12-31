"""Build the PDF and Word versions of the storytelling guide from its Markdown files.

Run from the repository root (needs python-docx and reportlab):

    pip install python-docx reportlab
    python docs/guide/build_guide.py

It reads docs/guide/coffee-shop-story.md and docs/guide/kisah-kedai-kopi.md and writes a .pdf and a .docx
next to each. Only the small part of Markdown the guide uses is understood: headings, paragraphs, lists,
quotes, tables, code blocks, bold, italics, inline code and links.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
STORIES = ["coffee-shop-story.md", "kisah-kedai-kopi.md"]


@dataclass
class Block:
    kind: str  # title, h1, h2, para, bullet, number, quote, code, table, rule
    text: str = ""
    rows: list[list[str]] = field(default_factory=list)


def parse(markdown: str) -> list[Block]:
    """The Markdown as a list of blocks."""
    blocks: list[Block] = []
    lines = markdown.splitlines()
    i = 0
    para: list[str] = []

    def flush() -> None:
        if para:
            blocks.append(Block("para", " ".join(s.strip() for s in para)))
            para.clear()

    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            flush()
            code: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                code.append(lines[i])
                i += 1
            blocks.append(Block("code", "\n".join(code)))
        elif line.startswith("# "):
            flush()
            blocks.append(Block("title", line[2:].strip()))
        elif line.startswith("## "):
            flush()
            blocks.append(Block("h1", line[3:].strip()))
        elif line.startswith("### "):
            flush()
            blocks.append(Block("h2", line[4:].strip()))
        elif line.strip() == "---":
            flush()
            blocks.append(Block("rule"))
        elif line.startswith("> "):
            flush()
            quote = [line[2:]]
            while i + 1 < len(lines) and lines[i + 1].startswith(">"):
                i += 1
                quote.append(lines[i].lstrip(">").strip())
            blocks.append(Block("quote", " ".join(quote)))
        elif line.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            blocks.append(Block("table", rows=rows))
            continue
        elif re.match(r"^- ", line):
            flush()
            item = [line[2:]]
            while i + 1 < len(lines) and lines[i + 1].startswith("  ") and lines[i + 1].strip():
                i += 1
                item.append(lines[i].strip())
            blocks.append(Block("bullet", " ".join(item)))
        elif re.match(r"^\d+\. ", line):
            flush()
            item = [re.sub(r"^\d+\. ", "", line)]
            while i + 1 < len(lines) and lines[i + 1].startswith("   ") and lines[i + 1].strip():
                i += 1
                item.append(lines[i].strip())
            blocks.append(Block("number", " ".join(item)))
        elif not line.strip():
            flush()
        else:
            para.append(line)
        i += 1
    flush()
    return blocks


INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[[^\]]+\]\([^)]+\))")


def pieces(text: str) -> list[tuple[str, str]]:
    """Inline text as (style, text) pieces: plain, bold, italic, code."""
    out: list[tuple[str, str]] = []
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)  # links become their words
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**"):
            out.append(("bold", part[2:-2]))
        elif part.startswith("`"):
            out.append(("code", part[1:-1]))
        elif part.startswith("*"):
            out.append(("italic", part[1:-1]))
        elif part.startswith("["):
            out.append(("plain", re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", part)))
        else:
            out.append(("plain", part))
    return out


# ---------------------------------------------------------------------------------------------------
# Word
# ---------------------------------------------------------------------------------------------------


def to_word(blocks: list[Block], target: Path) -> None:
    import docx
    from docx.enum.text import WD_BREAK
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor

    doc = docx.Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    def runs(par: object, text: str) -> None:
        for kind, piece in pieces(text):
            run = par.add_run(piece)  # type: ignore[attr-defined]
            run.bold = kind == "bold"
            run.italic = kind == "italic"
            if kind == "code":
                run.font.name = "Consolas"
                run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)

    def shade(par: object, colour: str) -> None:
        props = par._p.get_or_add_pPr()  # type: ignore[attr-defined]
        fill = OxmlElement("w:shd")
        fill.set(qn("w:val"), "clear")
        fill.set(qn("w:color"), "auto")
        fill.set(qn("w:fill"), colour)
        props.append(fill)

    first_chapter = True
    for block in blocks:
        if block.kind == "title":
            doc.add_heading(block.text, level=0)
        elif block.kind == "h1":
            if not first_chapter:
                doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
            first_chapter = False
            doc.add_heading(block.text, level=1)
        elif block.kind == "h2":
            doc.add_heading(block.text, level=2)
        elif block.kind == "para":
            runs(doc.add_paragraph(), block.text)
        elif block.kind == "bullet":
            runs(doc.add_paragraph(style="List Bullet"), block.text)
        elif block.kind == "number":
            runs(doc.add_paragraph(style="List Number"), block.text)
        elif block.kind == "quote":
            par = doc.add_paragraph()
            shade(par, "FFF4CE")
            runs(par, block.text)
        elif block.kind == "code":
            par = doc.add_paragraph()
            shade(par, "F2F2F2")
            run = par.add_run(block.text)
            run.font.name = "Consolas"
            run.font.size = Pt(9)
        elif block.kind == "table":
            table = doc.add_table(rows=0, cols=len(block.rows[0]))
            table.style = "Table Grid"
            for r, row in enumerate(block.rows):
                cells = table.add_row().cells
                for cell, text in zip(cells, row, strict=False):
                    par = cell.paragraphs[0]
                    runs(par, f"**{text}**" if r == 0 else text)
    doc.save(str(target))


# ---------------------------------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------------------------------


def markup(text: str) -> str:
    out = []
    for kind, piece in pieces(text):
        safe = escape(piece, quote=False)
        if kind == "bold":
            out.append(f"<b>{safe}</b>")
        elif kind == "italic":
            out.append(f"<i>{safe}</i>")
        elif kind == "code":
            out.append(f'<font face="Courier" color="#1F4E79">{safe}</font>')
        else:
            out.append(safe)
    return "".join(out)


def to_pdf(blocks: list[Block], target: Path, title: str) -> None:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        ListFlowable,
        ListItem,
        PageBreak,
        Paragraph,
        Preformatted,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    base = getSampleStyleSheet()
    body = ParagraphStyle(
        "body", parent=base["BodyText"], fontName="Helvetica", fontSize=10.5, leading=14, alignment=TA_LEFT
    )
    styles = {
        "title": ParagraphStyle("t", parent=base["Title"], fontSize=20, leading=24),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontSize=15, leading=19, spaceBefore=6),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontSize=12.5, leading=16),
        "quote": ParagraphStyle(
            "q",
            parent=body,
            backColor=colors.HexColor("#FFF4CE"),
            borderPadding=6,
            spaceBefore=6,
            spaceAfter=8,
        ),
        "code": ParagraphStyle("c", parent=body, fontName="Courier", fontSize=8, leading=10),
        "cell": ParagraphStyle("cell", parent=body, fontSize=8.5, leading=11),
        "item": ParagraphStyle("item", parent=body, leftIndent=18, firstLineIndent=-12),
    }
    story: list[object] = []
    first_chapter = True
    previous, number = "", 0
    for block in blocks:
        if previous == "number" and block.kind != "number":
            story.append(Spacer(1, 4))
        if block.kind == "title":
            story.append(Paragraph(markup(block.text), styles["title"]))
        elif block.kind == "h1":
            if not first_chapter:
                story.append(PageBreak())
            first_chapter = False
            story.append(Paragraph(markup(block.text), styles["h1"]))
        elif block.kind == "h2":
            story.append(Paragraph(markup(block.text), styles["h2"]))
        elif block.kind == "para":
            story.append(Paragraph(markup(block.text), body))
        elif block.kind == "bullet":
            story.append(
                ListFlowable(
                    [ListItem(Paragraph(markup(block.text), body))], bulletType="bullet", leftIndent=14
                )
            )
        elif block.kind == "number":
            number = number + 1 if previous == "number" else 1
            story.append(Paragraph(f"{number}. " + markup(block.text), styles["item"]))
        elif block.kind == "quote":
            story.append(Paragraph(markup(block.text), styles["quote"]))
        elif block.kind == "code":
            code = Preformatted(block.text, styles["code"], maxLineLength=95)
            box = Table([[code]], colWidths=[16.5 * cm])
            box.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F2F2F2")),
                        ("BOX", (0, 0), (-1, -1), 0.3, colors.grey),
                    ]
                )
            )
            story += [box, Spacer(1, 6)]
        elif block.kind == "table":
            data = [
                [Paragraph(markup(f"**{c}**" if r == 0 else c), styles["cell"]) for c in row]
                for r, row in enumerate(block.rows)
            ]
            table = Table(data, repeatRows=1)
            table.setStyle(
                TableStyle(
                    [("GRID", (0, 0), (-1, -1), 0.3, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP")]
                )
            )
            story += [table, Spacer(1, 6)]
        previous = block.kind

    def footer(canvas: object, doc: object) -> None:
        canvas.saveState()  # type: ignore[attr-defined]
        canvas.setFont("Helvetica", 8)  # type: ignore[attr-defined]
        canvas.drawString(2 * cm, 1.2 * cm, f"{title}  |  plainmetrics  |  {doc.page}")  # type: ignore[attr-defined]
        canvas.restoreState()  # type: ignore[attr-defined]

    pdf = SimpleDocTemplate(
        str(target), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
        title=title, author="plainmetrics", invariant=1,
    )  # fmt: skip
    pdf.build(story, onFirstPage=footer, onLaterPages=footer)


def main() -> int:
    for name in STORIES:
        source = HERE / name
        blocks = parse(source.read_text(encoding="utf-8"))
        title = next(b.text for b in blocks if b.kind == "title")
        to_word(blocks, source.with_suffix(".docx"))
        to_pdf(blocks, source.with_suffix(".pdf"), title)
        print(f"Built {source.with_suffix('.pdf').name} and {source.with_suffix('.docx').name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
