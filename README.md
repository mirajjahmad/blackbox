# Organ toxicity benchmark

A retrospective benchmark for predicting FDA drug-label concern categories on held-out groups of marketed drugs.

## First experiment

Use DICTrank for a binary pilot. Most and Less concern are positive, No concern is negative, and Ambiguous is excluded. The target represents labeling concern. The underlying clinical risk depends on factors beyond this benchmark.

1. Pin the FDA workbook and preserve raw labels and source row references.
2. Review name-to-structure mappings and retain mapping provenance and exclusions.
3. Freeze a split manifest grouped by active ingredient and chemical similarity.
4. Fit the fingerprint baseline and compare it with the original and adapted Qwen3-4B checkpoints on the same held-out rows.
5. Report average precision, AUROC, class prevalence, and paired uncertainty. Run name-only and randomized SMILES diagnostics separately.

## Data contract

Each curated row records a stable source row ID, raw drug name, raw FDA label, reviewed ingredient identity, canonical SMILES, structure source identifier, and mapping status. Keep unresolved mappings and exclusions visible in the audit. Keep split assignment in a versioned manifest keyed by stable row ID.

Keep raw data, model weights, and run output outside Git. Record software versions, model revision, random seeds, and artifact checksums with each run.

## Run the fingerprint pilot

Export a UTF-8 reviewed CSV with one row per ingredient and columns
`ingredient_id,canonical_smiles,label`. Use unique, stable ingredient IDs and
binary labels (`0` for No concern and `1` for Most or Less concern). Exclude
Ambiguous and unresolved mappings before exporting.

```sh
uv run --locked --python 3.12 python baseline.py data/reviewed.csv runs/pilot
uv run --locked --python 3.12 pytest -q
```

The CLI sorts rows by ingredient ID. It computes stereo-insensitive charge
parents with RDKit and joins rows whose parents match or whose parent Morgan
fingerprints (radius 2, 2,048 bits, chirality disabled) have Tanimoto similarity
of at least 0.70. Connected components are assigned to five stratified group
folds with seed 42. Every fold must contain both labels, and a pairwise audit
checks for similarity leakage before training. Pairwise comparison takes
quadratic time in the number of ingredients.

The model uses chirality-enabled Morgan fingerprints (radius 2, 2,048 bits)
of the reviewed SMILES and logistic regression with C=1 and max_iter=2000.
A convergence warning fails the run.

The output directory must be new. It contains:

- `manifest.csv` with each ingredient's label, group ID (the smallest ingredient
  ID in the component), and held-out fold (1 through 5).
- `oof.csv` with one out-of-fold probability of label 1 per ingredient.
- `metrics.json` with per-fold and pooled average precision, AUROC, Brier score,
  prevalence, and row counts, plus software versions and checksums.

## FDA workbook intake

Run `uv run python intake_dictrank.py --output-dir data/intake`. Pass `--workbook` to use a local copy of the pinned download.

The importer verifies the workbook checksum and exports all source rows, binary labels, and provenance metadata. The binary export is an intermediate artifact. A reviewed ingredient and structure crosswalk is required to produce the baseline CSV.
