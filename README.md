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
