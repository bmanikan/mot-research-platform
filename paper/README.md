# Paper Draft — Motion-Only MOT Cross-Domain Asymmetry

Draft produced by autoresearch skill on 2026-04-16.

## Status
- `main.tex`: complete first draft with abstract, introduction, method, 3 results tables, cross-domain transfer map, discussion, conclusion
- `neurips.sty` / `extra_pkgs.tex` / `Makefile`: NeurIPS 2025 template scaffolding (can swap to ICCV/CVPR/ICLR via templates in `~/.orchestra/skills/20-ml-paper-writing/templates/`)
- All citations are `PLACEHOLDER_*` — **MUST** be resolved via Semantic Scholar before any submission (40% AI hallucination rate on unverified citations)

## To complete before submission
1. Verify every citation: SORT, ByteTrack, OC-SORT, Hybrid-SORT, SparseTrack, UCMCTrack, YOLOX, HOTA metric paper
2. Produce `references.bib` from Semantic Scholar API (`pip install semanticscholar`; see `~/.orchestra/skills/20-ml-paper-writing/references/citation-workflow.md`)
3. Swap \cite{PLACEHOLDER_*} for real keys
4. Re-run MOT17/MOT20 tests if final detector/params change
5. Upload test zips to https://motchallenge.net for portal-reported numbers to add to Table 1

## Headline numbers (val-half HOTA, motion-only)
- MOT20: **78.41** (+9.51 vs SparseTrack SOTA 68.9) — main contribution
- DanceTrack: 62.74 (vs Hybrid-SORT 63.0, −0.26)
- MOT17: 69.27 (vs UCMCTrack+ 72.97, −3.70)

## Key artifacts referenced
- `../research/final_results_table.md` — all numbers
- `../research/findings.md` — narrative
- `../output/mot17_test/mot17_test.zip` — MOT17 portal-ready predictions
- `../output/mot20_test/mot20_test.zip` — MOT20 portal-ready predictions
- `../postprocess/pipeline.py::valhalf_pipeline` — minimal safe postprocess
