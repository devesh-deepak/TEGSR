"""Re-compute the NTIRE x4-SR 'perceptual score' from the per-metric columns of Table 1 of a challenge report
and compare with the published score column.  Usage:
    python -I refaudit_check_ntire_table1.py <report.pdf>        (needs `pdftotext` on PATH)
Reads only the PDF path given; writes nothing.  Used by revision/docs/ntire2025_perception_score.md.
"""
import re
import subprocess
import sys


def parse_rows(text):
    pat = re.compile(
        r'^\s*(\S[\S&\- ]*?)\s{2,}(\d+|N/A)\s+(\d+|N/A)\s+' + r'\s+'.join([r'([\d.]+)'] * 9) + r'\s*$'
    )
    rows = []
    for line in text.splitlines():
        m = pat.match(line[:220])
        if m:
            rows.append(m.groups())
    return rows


def main(pdf):
    text = subprocess.run(['pdftotext', '-layout', pdf, '-'], capture_output=True, text=True, check=True).stdout
    rows = parse_rows(text)
    worst = 0.0
    for name, r1, r2, psnr, ssim, lp, di, niqe, mani, musiq, clip, score in rows:
        lp, di, niqe, mani, musiq, clip, score = map(float, (lp, di, niqe, mani, musiq, clip, score))
        calc = (1 - lp) + (1 - di) + clip + mani + musiq / 100 + max(0.0, (10 - niqe) / 10)
        worst = max(worst, abs(calc - score))
        print(f'{name:18s} published={score:.4f} recomputed={calc:.4f} diff={calc - score:+.5f}')
    print(f'rows={len(rows)}  max|diff|={worst:.6f}')


if __name__ == '__main__':
    main(sys.argv[1])
