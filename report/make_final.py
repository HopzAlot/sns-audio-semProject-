"""Build report/final/SNS_report.docx from the three section files."""
import os, re
import pypandoc, docx
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.shared import Inches

HERE = os.path.dirname(os.path.abspath(__file__))


def sections(name):
    """{number or title: body} for each '## ' block of a section file."""
    text = open(os.path.join(HERE, name), encoding='utf-8').read()
    out = {}
    for block in re.split(r'^## ', text, flags=re.M)[1:]:
        title, body = block.split('\n', 1)
        key = re.match(r'(\d+)\.\s*(.*)', title)
        out[int(key[1])] = (key[2], re.sub(r'^---\s*$', '', body, flags=re.M).strip())
    return out


B, R, S = sections('baig_section.md'), sections('rehan_section.md'), sections('shammas_section.md')
BREAK = '\n```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```\n'


def sub(number, title, body):
    body = re.sub(r'^### [\d.]+\s*', '#### ', body, flags=re.M)
    body = re.sub(r'^### ', '#### ', body, flags=re.M)
    return f'\n## {number} {title}\n\n{body}\n'


def chapter(title, parts):
    n = chapter.n = chapter.n + 1
    TITLES.append(f'{n}. {title}')
    return f'\n# {n}. {title}\n' + ''.join(sub(f'{n}.{i}', t, b) for i, (t, b) in enumerate(parts, 1))


chapter.n = 1
TITLES = ['1. Introduction']
white = R[9][1]
white_table = '''Before the channel models were built, a simpler test added white noise to the recording before preprocessing. It compares the clean-trained model with one that also saw each training clip with white noise at 0 to 20 dB SNR.

| Test SNR | Trained on clean clips | Trained on clean and noisy clips |
|---|---|---|
| no added noise | 97.8% | 98.2% |
| 30 dB | 98.0% | 98.5% |
| 20 dB | 96.9% | 98.7% |
| 10 dB | 35.2% | 97.8% |
| 0 dB | 15.6% | 90.3% |'''

body = [
    chapter('Literature Review', [('Audio structure, pitch and mel-frequency coefficients', B[1][1])]),
    chapter('Data Collection, Preprocessing and Features', [('Dataset', B[2][1]), ('Preprocessing', B[3][1]),
                                                            ('Feature extraction and augmentation', B[4][1]), ('Figures', B[5][1])]),
    chapter('Pitch Detection and Pitch Shifting', [S[1], S[2]]),
    chapter('Classification', [R[1], R[2], R[3], R[4], R[5], R[6], R[7], R[8], R[10]]),
    chapter('Testing under Noise and Fading', [S[3], S[4], ('White-noise training experiment', white_table)]),
    chapter('Demonstration', [S[5]]),
    chapter('Conclusion and Future Work', [('Summary', S[6][1])]),
]
refs = [
    'S. B. Davis and P. Mermelstein, "Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences," IEEE Trans. Acoust., Speech, Signal Process., vol. 28, no. 4, 1980.',
    'L. R. Rabiner, "On the use of autocorrelation analysis for pitch detection," IEEE Trans. Acoust., Speech, Signal Process., vol. 25, no. 1, 1977.',
    'A. M. Noll, "Cepstrum pitch determination," J. Acoust. Soc. Am., vol. 41, no. 2, 1967.',
    'J. L. Flanagan and R. M. Golden, "Phase vocoder," Bell Syst. Tech. J., vol. 45, 1966.',
    'E. Scheirer and M. Slaney, "Construction and evaluation of a robust multifeature speech/music discriminator," Proc. ICASSP, 1997.',
    'G. Tzanetakis and P. Cook, "Musical genre classification of audio signals," IEEE Trans. Speech Audio Process., vol. 10, no. 5, 2002.',
    'J. Salamon, C. Jacoby and J. P. Bello, "A dataset and taxonomy for urban sound research," Proc. ACM Multimedia, 2014.',
    'V. Panayotov, G. Chen, D. Povey and S. Khudanpur, "LibriSpeech: an ASR corpus based on public domain audio books," Proc. ICASSP, 2015.',
    'M. Nakagami, "The m-distribution: a general formula of intensity distribution of rapid fading," in Statistical Methods in Radio Wave Propagation, 1960.',
    'A. V. Oppenheim and A. S. Willsky, Signals and Systems, 2nd ed., Prentice Hall.',
]
TITLES += ['References', 'Appendix: Source Code']

front = '''---
title: "Audio Classification: Speech, Music and Noise"
subtitle: "Signals and Systems Lab, Semester Project, Fall 2026"
author:
  - "NUST College of Electrical and Mechanical Engineering, 46-CE"
  - "Rehan Saqib (Reg. No. ________)"
  - "Abdullah Baig (Reg. No. ________)"
  - "Shammas Nasir (Reg. No. ________)"
date: "15 December 2026"
---
''' + BREAK + '''
# Abstract

We built a system that labels a 2 s audio clip as speech, music or noise. Recordings from LibriSpeech, GTZAN and UrbanSound8K are resampled, band-pass filtered and turned into 64-band log-mel spectrograms. A small neural network on the mean and standard deviation of each mel band reaches 97.8% accuracy on 455 unseen clean clips. A network trained only on clean audio fails at 10 dB signal-to-noise ratio. Training on clips passed through AWGN, Rayleigh and Nakagami-m channels keeps the clean accuracy and gives about 90% to 97% at 10 dB across the channels tested. We also compare three pitch detectors and two pitch-shifting methods.

# Contents

''' + '\n\n'.join(TITLES) + BREAK + '''
# 1. Introduction

The task is to separate speech, music and noise using signal processing and a neural network, and to test how the system behaves under noise. The report follows the order of the processing chain: literature, data and features, pitch analysis, classification, testing under noise and fading, and demonstration. All code is written in Python.
'''
appendix = '''
# Appendix: Source Code

The full source code is submitted as a zip file.

| File | Purpose |
|---|---|
| baig/py/sns_baig.py | preprocessing, features, augmentation |
| baig/py/make_dataset.py, build_features.py | clips, splits and feature files |
| shammas/detect_pitch.py, shift_pitch.py | pitch detection and shifting |
| shammas/apply_channel.py, run_robustness.py | channel models and testing |
| rehan/train.py, evaluate.py, classify.py | classifier |
| demo/classify_wav.py, shammas/run_demo.py | demonstration |
'''
md = front + ''.join(body) + '\n# References\n\n' + '\n'.join(f'{i}. {r}' for i, r in enumerate(refs, 1)) + '\n' + appendix
md = re.sub(r'(!\[[^\]]*\]\([^)]*\))', r'\1{width=6in}', md)
out = os.path.join(HERE, 'final', 'SNS_report.docx')
os.makedirs(os.path.dirname(out), exist_ok=True)
pypandoc.convert_text(md, 'docx', format='markdown+lists_without_preceding_blankline', outputfile=out, extra_args=['--resource-path', HERE])

d = docx.Document(out)
for t in d.tables:
    borders = OxmlElement('w:tblBorders')
    for side in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        e = OxmlElement(f'w:{side}')
        e.set(qn('w:val'), 'single'); e.set(qn('w:sz'), '4')
        borders.append(e)
    t._tbl.tblPr.append(borders)
    if len(t.columns) == 7:          # robustness table
        widths = [1.6] + [0.8] * 6
        t.autofit = False
        for col, width in zip(t._tbl.tblGrid.findall(qn('w:gridCol')), widths):
            col.set(qn('w:w'), str(int(width * 1440)))
        for row in t.rows:
            for cell, width in zip(row.cells, widths):
                cell.width = Inches(width)
d.save(out)
print('wrote', out)
