"""Convert report/shammas_section.md -> report/shammas.docx, embedding figures."""
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(ROOT, 'baig', 'py'))
from docx import Document
from docx.shared import Pt, Inches
from make_docx import add_md

md_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'report', 'shammas_section.md')
out_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'report', 'shammas.docx')
base = os.path.dirname(md_path)

doc = Document()
doc.styles['Normal'].font.name = 'Calibri'
doc.styles['Normal'].font.size = Pt(11)

buf, n_img = [], 0
def flush():
    if buf:
        add_md(doc, '\n'.join(buf)); buf.clear()

for line in open(md_path, encoding='utf-8').read().split('\n'):
    m = re.match(r'^!\[(.*?)\]\((.*?)\)\s*$', line.strip())
    if m:
        flush()
        path = os.path.normpath(os.path.join(base, m.group(2)))
        if os.path.exists(path):
            doc.add_picture(path, width=Inches(6.0)); n_img += 1
            cap = doc.add_paragraph(); r = cap.add_run('Figure: ' + m.group(1)); r.italic = True
        else:
            print('MISSING image:', path)
    else:
        buf.append(line)
flush()
doc.save(out_path)
print(f'wrote {out_path}: {n_img} images, {len(doc.tables)} tables')