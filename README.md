# Trustworthy evaluation of generative super-resolution (TEGSR)

Code, results and supporting data of the article

> Trustworthy evaluation of generative super-resolution with human agreement, reference flaws and semantic errors.<br>
> Devesh Kumar, Geeta Sikka, Samayveer Singh.

The study audits 29 image quality metrics and A-FINE on 17 super-resolution (SR) models, 5 benchmarks and 4 human-rated datasets with four diagnostics: agreement with human opinion (D1), sensitivity to flawed references (D2), sensitivity to semantic errors, measured with one-glyph text edits read by OCR (D3), and the fragility of composite scores (D4).

## Contents

| Folder | Content |
|---|---|
| `code/` | Python scripts of the study: metric engine, SR runners, text-probe generator, OCR evaluation, analyses, figures and the writer of the supporting data |
| `results/` | per-image metric values and analysis outputs (CSV, JSON) behind the numbers of the article |
| `supplementary_data/` | Supplementary Data S1, the evidence of the article as 58 documented CSV files. Start with `README.txt` |
| `figures/` | figures of the article (PNG), the two diagrams as vector PDF and the image crops they show |
| `docs/` | pre-specified analysis plan, metric catalogue, reports on the probes, the SR runs and the vision-language scorers, audits of the numbers and figures, results digest and image credits |
| `workdir/data/` | manifests and provenance of the benchmark data and of the text probe |

## Quick start

Python 3.12, no GPU and no images needed.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements_light.txt
cd code
python -I make_figures.py         # data figures of the article from results/
python -I make_d2_intervals.py    # bootstrap intervals of the reference-flaw experiment
python -I an_digest.py            # docs/results_digest.md
```

Scripts are run with `python -I` from `code/`. The full pipeline (SR models, metrics, OCR and vision-language scorers) needs a GPU, the datasets and the environments in `requirements_main.txt`, `requirements_vlm.txt` and `requirements_round4.txt`. Large intermediates are written to `workdir/` or to the folder set by `SRQ_SCR`.

## Not included

* The LaTeX sources of the article.
* Benchmark images, SR outputs, model weights and the human opinion scores of the rated datasets, because their licences do not allow redistribution. Their sources are listed in the Supplementary Material of the article. `code/make_supplementary_data.py` needs these opinion scores and the article source to rerun its checks, so the package it wrote is provided in `supplementary_data/`.

## Licence

Code under the MIT licence (`LICENSE`). Results, supporting data, figures and documentation under CC BY 4.0 (`LICENSE-DATA.md`).

## Citation

Please cite the article, see `CITATION.cff`.
