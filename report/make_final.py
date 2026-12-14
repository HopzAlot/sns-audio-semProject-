"""Build report/final/SNS_report.docx from content.md, in the lab report template."""
import ast, csv, os, re, tempfile, textwrap
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
NAVY = RGBColor(0x1F, 0x38, 0x64)
TMP = tempfile.mkdtemp()
doc = Document()
count = {'fig': 0, 'eq': 0}


def el(tag, **attrs):
    e = OxmlElement(tag)
    for k, v in attrs.items():
        e.set(qn('w:' + k), str(v))
    return e


def para(text='', size=11.5, bold=False, italic=False, align='justify', color=None, font=None, after=5, before=0, keep=False):
    p = doc.add_paragraph()
    p.alignment = {'justify': WD_ALIGN_PARAGRAPH.JUSTIFY, 'center': WD_ALIGN_PARAGRAPH.CENTER,
                   'left': WD_ALIGN_PARAGRAPH.LEFT}[align]
    f = p.paragraph_format
    f.space_after, f.space_before, f.keep_with_next = Pt(after), Pt(before), keep
    rich(p, text, size, bold, italic, color, font)
    return p


def rich(p, text, size, bold=False, italic=False, color=None, font=None):
    for i, part in enumerate(text.split('**')):
        if not part:
            continue
        r = p.add_run(part)
        r.bold, r.italic, r.font.size = bold or bool(i % 2), italic, Pt(size)
        if color is not None:
            r.font.color.rgb = color
        if font:
            r.font.name = font
            r._r.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'), font)


def borders(table, color='000000', inside=True):
    b = el('w:tblBorders')
    for side in ('top', 'left', 'bottom', 'right') + (('insideH', 'insideV') if inside else ()):
        b.append(el('w:' + side, val='single', sz=4, color=color))
    table._tbl.tblPr.append(b)


def widths(table, inches):
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for col, w in zip(table._tbl.tblGrid.findall(qn('w:gridCol')), inches):
        col.set(qn('w:w'), str(int(w * 1440)))
    for row in table.rows:
        row._tr.get_or_add_trPr().append(el('w:cantSplit'))
        for cell, w in zip(row.cells, inches):
            cell.width = Inches(w)


def fill(cell, text, size=10.5, bold=False, align='left', color=None, font=None):
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if align == 'center' else WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_after = Pt(0)
    rich(p, text, size, bold, color=color, font=font)


def grid(rows):
    n = len(rows[0])
    t = doc.add_table(rows=len(rows), cols=n)
    borders(t)
    longest = [min(max(len(r[j]) for r in rows), 45) + 4 for j in range(n)]
    floor = 6.5 / n * 0.55
    w = [max(6.5 * x / sum(longest), floor) for x in longest]
    widths(t, [x * 6.5 / sum(w) for x in w])
    for i, row in enumerate(rows):
        for j, c in enumerate(row):
            fill(t.cell(i, j), c, 10 if n > 4 else 10.5, i == 0)
            if i == 0:
                t.cell(i, j)._tc.get_or_add_tcPr().append(el('w:shd', val='clear', fill='D9D9D9'))
            if i < len(rows) - 1 and len(rows) < 16:
                t.cell(i, j).paragraphs[0].paragraph_format.keep_with_next = True
    t.rows[0]._tr.get_or_add_trPr().append(el('w:tblHeader'))
    para(after=2)


def image(path, max_w=6.3, max_h=7.2):
    from PIL import Image
    w, h = Image.open(path).size
    width = min(max_w, max_h * w / h)
    p = para(align='center', after=2, keep=True)
    p.add_run().add_picture(path, width=Inches(width))


def figure(path, caption, max_w=6.3):
    count['fig'] += 1
    if 'confusion' in path:
        max_w = 3.9
    image(os.path.join(ROOT, path), max_w)
    para(f"Fig {count['fig']}: {caption}", 10.5, italic=True, align='center', after=10)


def equation(tex):
    count['eq'] += 1
    path = os.path.join(TMP, f"eq{count['eq']}.png")
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f'${tex}$', fontsize=13)
    fig.savefig(path, dpi=250, bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)
    from PIL import Image
    p = para(align='center', after=6)
    p.add_run().add_picture(path, width=Inches(Image.open(path).size[0] / 250 * 0.92))


def diagram():
    steps = [['Audio\nrecording', 'Mono, 16 kHz\nband-pass, 2 s', 'Log-mel\n64 x 198', 'Band mean\nand std (128)'],
             ['Speech / music\n/ noise', 'Softmax\n3 probabilities', 'Hidden layer\n32 units, ReLU', 'Standardise']]
    fig, ax = plt.subplots(figsize=(9, 2.8)); ax.set(xlim=(0, 8.4), ylim=(0, 2.6)); ax.axis('off')
    for row, y in enumerate([1.9, 0.5]):
        for i, label in enumerate(steps[row]):
            ax.text(1.0 + 2.13 * i, y, label, ha='center', va='center', fontsize=10,
                    bbox=dict(boxstyle='round,pad=0.6', fc='#EAF0FA', ec='#1F3864'))
    arrow = dict(arrowstyle='->', color='#1F3864', lw=1.5)
    for i in range(3):
        a, b = 1.0 + 2.13 * i + 0.72, 1.0 + 2.13 * (i + 1) - 0.72
        ax.annotate('', xy=(b, 1.9), xytext=(a, 1.9), arrowprops=arrow)
        ax.annotate('', xy=(a, 0.5), xytext=(b, 0.5), arrowprops=arrow)
    ax.annotate('', xy=(7.39, 0.9), xytext=(7.39, 1.5), arrowprops=arrow)
    path = os.path.join(TMP, 'diagram.png'); fig.savefig(path, dpi=200, bbox_inches='tight'); plt.close(fig)
    count['fig'] += 1
    image(path)
    para(f"Fig {count['fig']}: Processing chain of the classifier", 10.5, italic=True, align='center', after=10)


def code(path, names):
    src = open(os.path.join(ROOT, path), encoding='utf-8').read()
    nodes = {n.name: n for n in ast.parse(src).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    lines = src.split('\n')
    text = '\n\n'.join('\n'.join(lines[nodes[n].lineno - 1:nodes[n].end_lineno]) for n in names)
    para(f'**{path}**', 10.5, align='left', after=2, keep=True)
    t = doc.add_table(rows=1, cols=1)
    borders(t, '808080', inside=False)
    t.autofit = False; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t._tbl.tblGrid.findall(qn('w:gridCol'))[0].set(qn('w:w'), str(int(6.5 * 1440)))
    cell = t.cell(0, 0); cell.width = Inches(6.5)
    cell._tc.get_or_add_tcPr().append(el('w:shd', val='clear', fill='F2F2F2'))
    fill(cell, '', font='Courier New')
    r = cell.paragraphs[0].add_run(text); r.font.name = 'Courier New'; r.font.size = Pt(8)
    para(after=2)


def pitch_table():
    d = pd.read_csv(os.path.join(ROOT, 'results/shammas/pitch_error_table.csv'))
    g = d.groupby(['snr_db', 'method'])[['gpe_pct', 'mae_hz']].mean()
    rows = [['SNR', 'Autocorr. error', 'Cepstrum error', 'NCF error', 'Autocorr. MAE (Hz)', 'Cepstrum MAE (Hz)', 'NCF MAE (Hz)']]
    for snr in sorted(d.snr_db.unique(), reverse=True):
        label = 'clean' if snr == float('inf') else f'{snr:g} dB'
        rows.append([label] + [f"{g.loc[(snr, m)].gpe_pct:.1f}%" for m in ('autocorr', 'cepstrum', 'ncf')]
                    + [f"{g.loc[(snr, m)].mae_hz:.2f}" for m in ('autocorr', 'cepstrum', 'ncf')])
    grid(rows)


def robust_table():
    d = pd.read_csv(os.path.join(ROOT, 'results/shammas/robust_results.csv'))
    snrs = [float('inf'), 20, 10, 5, 0, -5]
    for model, title in [('mlp_model', 'Clean-trained network'), ('mlp_model_channel', 'Channel-trained network')]:
        para(f'**{title}: test accuracy**', align='left', after=3, keep=True)
        rows = [['Channel', 'no noise', '20 dB', '10 dB', '5 dB', '0 dB', '−5 dB']]
        for ch in d.channel.unique():
            x = d[(d.model == model) & (d.channel == ch)].set_index('snr_db')
            rows.append([ch] + [f'{100 * x.acc[s]:.1f}%' for s in snrs])
        grid(rows)


def noise_table():
    rows = [['Test SNR', 'Clean-trained', 'Noise-trained']]
    for r in csv.DictReader(open(os.path.join(ROOT, 'results/rehan/noise_test.csv'))):
        label = 'no added noise' if r['snr_db'] == 'clean' else r['snr_db'] + ' dB'
        rows.append([label] + [f"{100 * float(r[k]):.1f}%" for k in ('clean_trained', 'noise_trained')])
    grid(rows)


def metrics(path):
    d = pd.read_csv(os.path.join(ROOT, path), index_col=0)
    rows = [['Class', 'Precision', 'Recall', 'F1', 'Test clips']]
    for c in ('speech', 'music', 'noise'):
        x = d.loc[c]
        rows.append([c, f"{x['precision']:.3f}", f"{x['recall']:.3f}", f"{x['f1-score']:.3f}", f"{x['support']:.0f}"])
    grid(rows)


def rule(paragraph, side, size):
    b = el('w:pBdr'); b.append(el('w:' + side, val='single', sz=size, color='1F3864', space=4))
    paragraph._p.get_or_add_pPr().append(b)


def cover():
    t = doc.add_table(rows=1, cols=3); borders(t, '1F3864', inside=False); widths(t, [1.2, 4.1, 1.2])
    for i, logo in [(0, 'nust'), (2, 'ceme')]:
        p = t.cell(0, i).paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(os.path.join(HERE, 'assets', logo + '.png'), width=Inches(0.85))
    cell = t.cell(0, 1)
    fill(cell, 'National University of Sciences\nand Technology (NUST)', 10, True, 'center', NAVY, 'Calibri')
    p = cell.add_paragraph('\nCollege of Electrical & Mechanical\nEngineering (CEME)'); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in p.runs:
        r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(9), True, 'Calibri', NAVY
    para(after=24)
    para('DEPARTMENT OF COMPUTER AND SOFTWARE ENGINEERING', 12, True, align='center', font='Calibri', after=3)
    para('SIGNALS & SYSTEMS', 13, True, align='center', after=3)
    para('DE-46-CE, Semester 5', 12, align='center', font='Calibri', after=3)
    para('Fall 2026', 12, align='center', font='Calibri', after=3)
    para('Instructor(s)-in-charge: Engg. Mudassir Hussain', 12, True, align='center', after=30)
    para('Submitted by:', 12, True, align='center', color=NAVY, font='Calibri')
    t = doc.add_table(rows=3, cols=3); borders(t); widths(t, [2.45, 2.0, 1.55])
    for i, row in enumerate([('Shammas Nasir', '519469', 'B'), ('Rehan Saqib', '514082', 'B'), ('Abdullah Baig', '503508', 'B')]):
        for j, v in enumerate(row):
            fill(t.cell(i, j), v, 12, True, 'center')
    rule(para(after=18, before=40), 'bottom', 16)
    rule(para('Semester Project', 14, align='center', color=NAVY, font='Calibri', after=16), 'bottom', 6)
    para('Audio Classification: Speech, Music and Noise', 13, True, align='center', font='Calibri', before=8)
    para('Submission date: 15 December 2026', 11, align='center', font='Calibri')
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def page_setup():
    s = doc.sections[0]
    s.page_width, s.page_height = Inches(8.5), Inches(11)
    s.left_margin = s.right_margin = Inches(1)
    s.top_margin = s.bottom_margin = Inches(0.9)
    b = el('w:pgBorders', offsetFrom='page')
    for side in ('top', 'left', 'bottom', 'right'):
        b.append(el('w:' + side, val='single', sz=8, space=24, color='1F3864'))
    s._sectPr.insert_element_before(b, 'w:lnNumType', 'w:pgNumType', 'w:cols', 'w:formProt', 'w:vAlign',
                                    'w:noEndnote', 'w:titlePg', 'w:textDirection', 'w:bidi', 'w:rtlGutter', 'w:docGrid')
    normal = doc.styles['Normal']
    normal.font.name = 'Times New Roman'; normal.font.size = Pt(11.5)
    foot = s.footer.paragraphs[0]; foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = el('w:fldSimple', instr='PAGE'); foot._p.append(field)


def heading(level, text):
    style = doc.styles[f'Heading {level}']
    style.font.name = 'Times New Roman'
    rf = style.element.rPr.rFonts
    for a in ('asciiTheme', 'hAnsiTheme', 'eastAsiaTheme', 'cstheme'):
        rf.attrib.pop(qn('w:' + a), None)
    style.font.size = Pt({1: 13, 2: 12}[level]); style.font.color.rgb = RGBColor(0, 0, 0)
    p = doc.add_heading(text, level)
    p.paragraph_format.space_before = Pt(14 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(6)


def build():
    page_setup(); cover()
    rows, first = [], True
    for line in open(os.path.join(HERE, 'content.md'), encoding='utf-8').read().split('\n') + ['']:
        if line.startswith('|'):
            if not set(line) <= set('|-'):
                rows.append([c.strip() for c in line.strip('|').split('|')])
            continue
        if rows:
            grid(rows); rows = []
        m = re.match(r'\{\{(\w+)(?::\s*(.*))?\}\}$', line)
        if not line:
            continue
        elif m:
            kind, arg = m[1], m[2]
            if kind == 'eq':
                equation(arg.strip())
            elif kind == 'fig':
                figure(*[a.strip() for a in arg.split('|')])
            elif kind == 'code':
                path, names = arg.split(' : ')
                code(path.strip(), [n.strip() for n in names.split(',')])
            elif kind == 'metrics':
                metrics(arg.strip())
            else:
                {'diagram': diagram, 'pitchtable': pitch_table, 'robusttable': robust_table, 'noisetable': noise_table}[kind]()
        elif line.startswith('# '):
            heading(1, line[2:])
        elif line.startswith('## '):
            heading(2, line[3:])
        elif line.startswith('- ') or re.match(r'\d+\. ', line):
            style = 'List Bullet' if line.startswith('- ') else 'List Number'
            p = doc.add_paragraph(style=style); p.paragraph_format.space_after = Pt(3 if style == 'List Bullet' else 0)
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            rich(p, line.split(' ', 1)[1], 11.5 if style == 'List Bullet' else 10.5)
        else:
            para(line, keep=line.endswith(':'))
    out = os.path.join(HERE, 'final', 'SNS_report.docx')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    doc.save(out)
    print(f"wrote {out}: {count['fig']} figures")


if __name__ == '__main__':
    build()
