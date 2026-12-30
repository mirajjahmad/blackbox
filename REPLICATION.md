# Replication protocol

This follow-up tests representation sensitivity on the existing 888-record
provisional FDA DICTrank cohort. Checkpoint revisions, licenses, tokenization,
and architecture-specific settings are recorded before each run.

Each model receives canonical SMILES and five deterministic unique randomized
SMILES per molecule where distinct equivalent traversals are available. RDKit
must recover the same isomeric canonical structure from every representation.
All encodings use identical task wording and binary label scoring. Length
exclusions and molecules with too few distinct traversals are reported.

Report normalized two-label scores, mean absolute change, 0.5-threshold class
changes, and strict crossings that exclude exact ties. Average within a molecule
before averaging across molecules. Uncertainty resamples chemical similarity
groups from the existing manifest. Provide common-cohort results when token
limits differ across models.

Every model is frozen and evaluated using its own supported chat template.
Model size, tokenizer, quantization, and pretraining differ across families.
The experiment measures representation sensitivity of the specified systems.
Scores concern FDA label categories and are not calibrated patient risk.

The figure must identify the checkpoint and settings, disclose example selection,
and include cohort-wide results. Preserve original runs and all new raw scores.

## Generated-answer follow-up

Run generated_answers.py once per family (qwen, phi, smol) with no flag,
then with --reverse and --order separately. The GPU environment uses the
cached model revisions from multi_model_invariance.py. Results are under
runs/generated-answers. Each run samples the same ten records per fold
with seed 5070, independent of outcomes, for 30 positives and 20 negatives.
Each input uses the canonical and first randomized string. Greedy decoding
has the full vocabulary available. Only a single digit after trimming
whitespace followed by an end token within eight generated tokens counts.

With the original prompt, Qwen and Phi reached the limit on all 100 inputs
each. SmolLM gave 67 valid digits, all 1, with 25 complete pairs.
The limit leaves the eventual content of longer answers unknown.

Repeating the single-digit instruction after the molecule produced 100
valid responses per model. Exploratory controls reversed the digit mapping
and option order, yielding four explicit conditions including the original
mapping. Across 400 outputs per model Qwen and Phi always picked concern,
while SmolLM always emitted 1 regardless of its meaning. All 600 paired
comparisons agreed within condition. Repeated inputs represent only 50
distinct records. Constant answers provide no discrimination. These
observations apply to frozen NF4 checkpoints and the tested prompts.

## Does supervising the end token improve discrimination?

We repeated the one-epoch Qwen3-4B adapter experiment on the same five folds
and seed. The original objective predicted the digit only. The revised
objective averages loss on the digit and assistant end token. To reproduce
the original training use revision 97a0ec6. The revised scripts are
qwen_cv.py and qwen_paired_generation.py at 7035a54.

| Outcome | Digit only | Digit and end |
| --- | ---: | ---: |
| Valid one-digit answers on the explicit canonical pilot | 40/50 | 47/50 |
| Valid answers predicting concern | 40/40 | 47/47 |
| Pooled forced-label AUROC across 888 records | 0.524 | 0.535 |
| Average precision | 0.737 | 0.747 |
| Brier score | 0.203 | 0.207 |

Three fold-3 records (workbook rows 972, 1162 and 1196) failed all three
prompt conditions after retraining. The training prompt exhausted the
eight-token budget. Both explicit variants terminated with malformed
answers. Counting these as missing leaves zero no-concern recall among
valid responses. The same 50 drugs were reused for this exploratory check.

AUROC improved in folds 3 and 5 and declined in folds 1, 2 and 4. The
pooled difference was +0.011 (95% percentile interval −0.033 to +0.056,
5,000 paired resamples of 827 chemical groups, seed 5070). This estimates
evaluation-sample uncertainty conditional on the fitted checkpoints.
Multiple training seeds would be needed to assess training variability.
