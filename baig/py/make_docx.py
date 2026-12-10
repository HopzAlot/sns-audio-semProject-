"""Convert report/baig_section.md -> report/baig.docx (regeneratable by anyone).

Handles: #/##/### headings, bullets, numbered lists, tables, bold/inline-code,
and strips $...$ math (docx keeps the plain text; the .md is the math source).
Usage: python baig/py/make_docx.py [md_path] [docx_path]
"""
import os
import re
import sys

from docx import Document
from docx.shared import Pt


def clean_inline(s):
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = re.sub(r"`(.*?)`", r"\1", s)
    s = re.sub(r"\$([^$]+)\$", r"\1", s)
    return s


def is_table_row(line):
    return line.strip().startswith("|") and line.strip().endswith("|")


def add_md(doc, text):
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        L = lines[i]
        if L.startswith("# "):
            doc.add_heading(clean_inline(L[2:].strip()), level=0)
            i += 1
        elif L.startswith("## "):
            doc.add_heading(clean_inline(L[3:].strip()), level=1)
            i += 1
        elif L.startswith("### "):
            doc.add_heading(clean_inline(L[4:].strip()), level=2)
            i += 1
        elif is_table_row(L):
            rows = []
            while i < len(lines) and is_table_row(lines[i]):
                t = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in t):
                    rows.append(t)
                i += 1
            ncol = max(len(r) for r in rows)
            table = doc.add_table(rows=len(rows), cols=ncol)
            table.style = "Table Grid"
            for ri, r in enumerate(rows):
                for ci in range(ncol):
                    table.rows[ri].cells[ci].text = clean_inline(r[ci] if ci < len(r) else "")
            doc.add_paragraph("")
        elif L.strip().startswith("- "):
            doc.add_paragraph(clean_inline(L.strip()[2:]), style="List Bullet")
            i += 1
        elif re.match(r"^\s*\d+\. ", L):
            doc.add_paragraph(clean_inline(re.sub(r"^\s*\d+\. ", "", L)), style="List Number")
            i += 1
        elif L.strip() == "---":
            i += 1
        elif L.strip() == "":
            i += 1
        else:
            buf = [L]
            i += 1
            while i < len(lines) and lines[i].strip() and not (
                lines[i].startswith("#") or is_table_row(lines[i])
                or lines[i].strip().startswith("- ")
                or re.match(r"^\s*\d+\. ", lines[i])
                or lines[i].strip() == "---"
            ):
                buf.append(lines[i])
                i += 1
            doc.add_paragraph(clean_inline(" ".join(buf)))
    return doc


def main():
    md_path = sys.argv[1] if len(sys.argv) > 1 else "report/baig_section.md"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "report/baig.docx"
    md = open(md_path, encoding="utf-8").read()
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(11)
    add_md(doc, md)
    doc.save(out_path)
    d2 = Document(out_path)
    print(f"wrote {out_path} ({os.path.getsize(out_path)} bytes); paras: {len(d2.paragraphs)}, tables: {len(d2.tables)}")


if __name__ == "__main__":
    main()
