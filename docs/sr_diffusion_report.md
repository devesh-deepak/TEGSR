# SR-DIFFUSION agent report: x4 outputs of diffusion / generative SR models

Agent: SR-DIFFUSION (GPU 1, `CUDA_VISIBLE_DEVICES=1`).  Protocol: Evaluation Protocol v1 (x4, synthetic bicubic LR from
`srq_common.make_lr`, 512-px centre crops, core subset = 139 images).  Status block and the completion table are at the end
of section 1; everything below was produced by the commands in section 5.

## 1. Status

<<STATUS>>

## 2. Produced files (absolute paths)

SR outputs (8-bit RGB PNG, exactly 4x the LR, same stems as `HR/LR`):

* `$SCR/sr/<model>/<dataset>/<id>.png` with `SCR=$SRQ_SCR`, model ids
  `ldm_sr, sd_x4, seesr, osediff, resshift` (+ second-seed runs `ldm_sr_s2, sd_x4_s2, osediff_s2, resshift_s2` [+ `seesr_s2` if listed in the completion table]).
* Flags: `$SCR/sr/READY_diffusion_core` (core subset of all 5 models complete, created 20:35), `$SCR/sr/READY_diffusion`,
  `$SCR/sr/READY_diffusion_textprobe_p1` (every model has the first 300 text-probe images), `$SCR/sr/READY_diffusion_textprobe`
  (see section 1 for what these mean at the time they were created), `$SCR/sr/STATUS_diffusion.txt` (completion table at flag time).

Code (all in `$SRQ_ROOT/code/`):

| file | purpose |
|---|---|
| `run_sr_diffusion.py` | dataset-agnostic runner (`--model M --lr-dir D --out-dir O` or `--dataset ID ...`, `--subset core`, `--shard k/n`, resumable, per-image seed / seconds log); re-executes itself with the interpreter of the user's conda env for `seesr` / `osediff` |
| `run_sr_diffusion_all.sh`, `sr_diffusion_sched.py` | drivers (core first, then rest; the scheduler keeps the total VRAM of my processes <= ~23 GiB) |
| `sr_diffusion_check.py` | sanity check: completeness, exact-4x size, Y-PSNR / LPIPS-Alex / LR-consistency / colour diagnostics |
| `sr_diffusion_collect.py` | aggregates logs -> `results/sr_diffusion_runlog.csv`, `sr_diffusion_summary.json` |
| `sr_diffusion_weights.py` | URL / revision / SHA-256 / licence of every weight file -> `results/sr_diffusion_weights.json` |
| `sr_diffusion_seedvar.py` | seed-to-seed variance of outputs and metrics (second-seed runs) |
| `sr_diffusion_repro_timing.py` | re-run determinism check + clean timing |
| `sr_diffusion_tables.py` | model table -> `results/sr_diffusion_model_table.csv` |
| `sr_diffusion_qual.py` | qualitative figures |

Results (`$SRQ_ROOT/results/`): `sr_diffusion_model_table.csv`, `sr_diffusion_weights.json`,
`sr_diffusion_runlog.csv` (one row per output: seed, LR size, seconds under load, RAM/DAPE tags + full prompt for SeeSR / OSEDiff),
`sr_diffusion_summary.json`, `sr_diffusion_sanity.csv` (per image, core, 5 diffusion models + bicubic + 6 CNN/GAN reference models),
`sr_diffusion_seedvar.csv`, `sr_diffusion_seedvar_summary.csv`, `sr_diffusion_repro.csv`, `sr_diffusion_timing.json`.
Figures (`.../revision/figures/`, PNG + PDF): `qual_diffusion_text`, `qual_diffusion_faces`, `qual_diffusion_colour_structure`,
`qual_diffusion_textprobe`.  Logs: `.../revision/logs/sr_diffusion_*.log`; per-image JSONL logs and the per-model settings JSON
(sampler settings, package versions) in `$SCR/work/sr_diffusion/logs/`.

<<REST>>
