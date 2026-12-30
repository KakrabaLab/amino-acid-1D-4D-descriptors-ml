# Revision files for the amino acid descriptor repository
- data/amino_acid_descriptors_corrected_7123.csv: corrected table (supersedes the 6,977-column file; glutamic acid structure corrected, 4D MoRSE block complete)
- data/sensitivity_*.csv: results behind Table 6 and Fig. 6
- code/generate_descriptors_corrected.py: descriptor generation, all variants (needs RDKit 2026.03.x)
- code/revision_analysis.py: clustering, validation, consensus and permutation functions
- code/revision_analyses.ipynb: record of all revision runs with outputs (paths are those of the machine it ran on)
- figures/: Figs. 1-7 at 400 dpi
