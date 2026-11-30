# Submission checklist — handbook §17.1

Everything below is in this repository. Tick off before submitting to Moodle/GitHub.

## Required files

| # | Requirement (handbook §17.1) | Where | Status |
|---|---|---|---|
| 1 | All Python source files + texture assets | `worm_garden_3d/` (18 modules), `main.py`, `assets/` (13 PNG) | done |
| 2 | README with install, run command, controls, tested versions | `README.md` | done |
| 3 | Technical report, PDF or DOCX, 6–10 pages | `report/Worms_Garden_3D_Report.docx` and `.pdf` — **9 pages**, 9 figures, 9 tables | done |
| 4 | 2–4 minute screen recording | *record it yourself* using `docs/DEMO_SCRIPT.md` | **TODO — you must record this** |
| 5 | Screenshots folder + small test folder | `screenshots/` (13 PNG), `tests/` (71 tests) | done |
| 6 | Statement of external code/assets | `statement/EXTERNAL_ASSETS.md` | done |

## Before you submit

- [ ] Fill in **name, Neptun code, date** on the report cover
      (edit `tools/build_report.py` → `title_page()`, then rebuild).
- [ ] Fill in the same on `statement/EXTERNAL_ASSETS.md`.
- [ ] Complete the **AI-assistance paragraph** in the statement (§5) in your own words.
- [ ] **Record the demo video** (2–4 min) following `docs/DEMO_SCRIPT.md`.
      Keep it under ~50 MB and link it in the README (a GitHub release asset or
      an unlisted YouTube link is fine).
- [ ] Push to GitHub with a sensible commit history
      (the lecturer asks to review the GitHub account).
- [ ] Confirm it runs on a clean machine:
      `pip install -r requirements.txt` then `python main.py`.

## Regenerating anything

```bash
python -m unittest discover -s tests -v     # 71 tests
python main.py --shots screenshots          # all screenshots
python tools/export_assets.py               # assets/*.png
python tools/benchmark.py                   # tools/benchmark.json
python tools/build_report.py                # report/*.docx
python tools/to_pdf.py                      # report/*.pdf  (needs MS Word)
python main.py --numba                      # optional compiled fast path
```

## Performance (report §7.2)

| Backend | 672×420 full maze | Note |
| --- | --- | --- |
| Pure NumPy (default) | ~1.58 s (0.63 fps) | reference implementation, what the tests exercise |
| `--numba` | ~0.30 s (3.35 fps) | 5.3× faster, identical coverage |

The handbook allows Numba as an optional CPU optimisation as long as a
separately runnable pure-NumPy version exists — it does, and it stays the
default. Say this explicitly if asked: the maths is the deliverable, the speed-up
is a bonus. `tests/test_numba_path.py` proves both back-ends produce the same
coverage.

If the lecturer wants smoother interaction still, run `--quality fast --numba`
(292 ms, ~3.4 fps) or mention that the per-triangle cost is the fundamental
limit of a 16k-triangle scene in Python.
