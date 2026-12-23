# Preprint

Source of the LM-ContextProbe preprint: `main.tex`, `references.bib` and the compiled `main.pdf`.

```bash
python paper/scripts/ablate_alignment_test.py   # Table 4: writes generated/alignment_ablation.csv (under a minute)
python paper/scripts/make_assets.py             # figures/*.pdf and generated/*.tex, from docs/simulation/*.csv
cd paper && latexmk -pdf main.tex
```

The scripts need numpy, pandas, scipy and matplotlib. Figures 2 to 6 and Tables 3, 4 and 7 are generated. Numbers in the text are typed, so check them against the CSVs if the simulation is run again.

To submit to arXiv, upload `main.tex`, `main.bbl`, `figures/` and `generated/*.tex`.

Before submission, the author still needs to add an affiliation and contact address, and funding and competing-interest statements (marked `AUTHOR` in `main.tex`).
