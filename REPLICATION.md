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
