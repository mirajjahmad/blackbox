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

## Provisional FDA structure crosswalk

Use the pinned [FDA Table S1 workbook](https://www.fda.gov/media/178811/download?attachment=)
as the label source. Structures and match names come from Srijit Seal et al.,
*Insights into Drug Cardiotoxicity from Biological and Chemical Data: The First Public
Classifiers for FDA DICTrank*, [Figshare v1](https://doi.org/10.6084/m9.figshare.24312274.v1).
Save [DICTrank_binarised.csv.gz](https://ndownloader.figshare.com/files/42691171)
as `42691171` and [DICTrank_unique_ambiguous_compounds..csv](https://ndownloader.figshare.com/files/42691174)
as `42691174` in `data/seal`. Save the workbook as `data/dictrank.xlsx`.
The exporter checks the SHA-256 of all three inputs.

```sh
uv run --locked --python 3.12 python export_dictrank.py --workbook data/dictrank.xlsx --seal-dir data/seal --output-dir data/provisional
uv run --locked --python 3.12 python baseline.py data/provisional/provisional.csv runs/provisional
```

Both commands require new output directories. The export includes a baseline-ready
`provisional.csv`, a `provenance.jsonl` entry for each FDA row, and an `audit.json`
summary with source and output checksums. Provenance records the FDA raw row and label,
both joins, candidate Seal records and source structures, label disagreements, and
the disposition. Seal concern is used in the disagreement audit. FDA concerns alone
determine eligibility by label and supply the target.

The join compares Trade Name, Generic/Proper Name(s), and Active Ingredient(s)
after Unicode NFKC normalization, case folding, and whitespace collapse. Run exact
matches within the same field and again across any of the three fields. Both
graphs include all 1,318 FDA rows and all 1,102 Seal rows, including ambiguous
records. Retain a binary FDA row only if both graphs give the same reciprocal
one-to-one match and normalized active ingredient fields agree.

To screen for explicit combinations and lists, exclude any of the six name
cells containing slash, semicolon, plus, ampersand, a line break, a comma
followed by whitespace, or the standalone words “and” or “with.” This also
excludes some aliases and presentation lists. An active name must contain a
letter, have equal counts of opening and closing parentheses, and differ
from the placeholders listed in the exporter. Require a nonblank,
whitespace-free standardized SMILES that parses in RDKit as a nonempty,
single-fragment molecule without wildcard atoms. Its generated standard InChI
must match the Seal value. Canonicalize the retained SMILES with stereochemistry
and exclude all eligible rows in any repeated canonical SMILES or InChI group.
The InChI identifies the provisional structure in the baseline CSV.

A targeted source-row review excluded five additional mappings from this pinned
workbook. They were polymyxin B sulfate (row 31, one peptide without sulfate),
the gallium-68 and technetium-99m kits (197 and 235, metal-free ligands),
ferric ferrocyanide (447, represented by C#N), and pentosan polysulfate sodium
(595, a finite fragment without sodium). Among retained rows, 115 have FDA
generic names that differ from their active names. Remaining possible mismatches
include stripped counterions or hydrates (row 12, cabotegravir sodium), and
formulation labels attached to a single chemical component (row 207,
Vaprisol Dextrose in Plastic Container). The exact-name and structure checks can
also miss brands with implicit combinations, ingredient mixtures, and erroneous
single-molecule assignments shared across sources. The crosswalk is provisional.

### Pilot results

The staged exact-join audit reproduced row by row. Same-field matching yielded
1,045 candidates, 111 shared matches, 4 multiple matches, and 158 unmatched rows.
Any-field matching yielded 1,039 candidates, 123 shared matches, 4 multiple
matches, and 152 unmatched rows. The two audits found 13 and 17 disagreement
edges respectively, each on a distinct FDA row.

The exporter retained 888 rows (243 Most, 399 Less, 246 No) and excluded 430.
The first applicable exclusion was ambiguous FDA concern (107), unmatched (137),
shared match (107), multiple matches (3), cross-field conflict (6), unresolved
active name (22), possible combination or name list (22), invalid structure (21),
or a reviewed identity mismatch (5).

The baseline formed 827 groups with a maximum group size of 5. At the 0.70
threshold and seed 42, every fold held both classes. The split audit found zero
shared standardized parents and zero threshold violations among 315,416
cross-fold pairs. Maximum cross-fold Tanimoto was 0.69697.

| Fold | Positive | Negative | Average precision | AUROC | Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 50 | 0.8550 | 0.7492 | 0.1636 |
| 2 | 129 | 49 | 0.8684 | 0.7061 | 0.2032 |
| 3 | 127 | 49 | 0.8635 | 0.7141 | 0.1906 |
| 4 | 129 | 49 | 0.8703 | 0.7193 | 0.1920 |
| 5 | 129 | 49 | 0.8494 | 0.7309 | 0.1774 |
| Pooled | 642 | 246 | 0.8570 | 0.7225 | 0.1854 |

Pooled positive prevalence was 0.7230. See
`runs/provisional/manifest.csv`, `runs/provisional/oof.csv`, and
`runs/provisional/metrics.json` for the split, predictions, and full metrics.

### Sensitivity to differing FDA generic and active names

```sh
uv run --locked --python 3.12 python sensitivity_dictrank.py data/provisional runs/provisional runs/provisional-name-sensitivity
```

The command uses the row-level `FDA generic differs from active` provenance
flag and verifies it against the exporter's normalized name comparison. It
found 151 flagged FDA rows, including 115 in the 888-row baseline cohort.
Removing those 115 (75 positive, 40 negative) left 773 rows (567 positive,
206 negative, prevalence 0.7335). The run preserves all retained rows' original
fold and group IDs. Each refit uses the same Morgan logistic regression and
trains only on retained rows in the other four folds. Every fold retained both
classes, with zero cross-fold shared standardized parents and zero cross-fold
Tanimoto pairs at or above 0.70.

| Evaluation | Rows | Average precision | AUROC | Brier |
| --- | ---: | ---: | ---: | ---: |
| Original baseline, all rows | 888 | 0.8570 | 0.7225 | 0.1854 |
| Original out-of-fold predictions, retained rows | 773 | 0.8712 | 0.7350 | 0.1763 |
| Sensitivity refit, same retained rows | 773 | 0.8694 | 0.7227 | 0.1810 |

The paired comparison holds the evaluation rows and folds fixed. Removing the
flagged training rows changes training size, class mix, and chemical composition
together, so the score differences cannot isolate a causal effect of mapping
errors. Matching generic and active names also leaves formulation, mixture, and
structure assignment errors possible. The retained links remain provisional.

The new output directory contains per-fold and pooled scores in `metrics.json`,
both held-out probabilities and frozen assignments in `paired_oof.csv`, and
excluded FDA row IDs and original folds in `excluded.csv`.

## Withdrawn Qwen3-4B pilot

The archived fold 3 script asked about liver injury while training and scoring
against DICTrank cardiac labels. This invalidates the reported Qwen comparison.
Exclude this run and adapter from cardiac results. The original local files
remain under `runs/qwen-fold3` for audit. The fingerprint baseline uses FDA
cardiac labels directly and is independent of the language model prompt.

The replacement protocol uses a cardiac prompt and the original five folds.
Each fold starts from the same pretrained checkpoint. The input budget is
1,024 tokens to accommodate long structures without truncation.

## Corrected five-fold cardiac results

Each fold started from Qwen3-4B with thinking disabled. The corrected prompt
asks for FDA drug-induced cardiotoxicity concern from canonical SMILES.
All 888 provisional records received one held-out prediction per method.
The longest prompt with label was 975 tokens. No inputs were truncated.

| Method | Average precision | AUROC | Brier |
| --- | ---: | ---: | ---: |
| Fingerprint logistic regression | 0.8570 | 0.7225 | 0.1854 |
| Qwen3-4B | 0.7142 | 0.4833 | 0.2682 |
| Qwen3-4B with QLoRA | 0.7369 | 0.5239 | 0.2027 |
| Training-fold prevalence | 0.7217 | 0.4971 | 0.2003 |

Scores pool held-out predictions across folds. The prevalence control assigns
every test record the fraction of positives in its four training folds.
The control is constant within each fold. Its pooled AUROC can differ from
0.5 because the training fractions vary slightly. Lower Brier is better.
The results apply to provisional FDA label mappings and a single training seed.
Local predictions and prompt metadata are under `runs/qwen-cardiac`.
