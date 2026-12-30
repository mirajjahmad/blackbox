# Matched SMILES invariance

Qwen/Qwen3-4B at revision `1cfa9a7208912126459214e8b04321603b3df60c` scored 888 provisional records with thinking disabled and NF4 quantization. Each point pairs the canonical and randomized SMILES scores for the same record under identical prompt wording. RDKit canonical isomeric SMILES agreed for every pair. The normalized class score for FDA drug-induced cardiotoxicity concern is the softmax of the class 1 logit over the class 0 and class 1 logits. The diagonal marks equal scores. Dashed lines mark the 0.5 threshold. Strict flips have one score below 0.5 and the other above 0.5. Scores equal to 0.5 do not count as strict flips.

The illustrative molecule is the strict flip with absolute change closest to the median among strict flips, breaking ties by lexicographic ingredient ID. The median absolute change among strict flips is 0.496753. Selected ingredient ID is `inchi:InChI=1S/C18H20FN5O4/c1-28-22-14-8-23(6-9(14)5-20)17-13(19)4-11-15(25)12(18(26)27)7-24(10-2-3-10)16(11)21-17/h4,7,9-10H,2-3,5-6,8,20H2,1H3,(H,26,27)`.

Prediction CSV SHA-256 is `4869246a230873726266d031aba726b8d19cbbc01546e507e8a53710ed2ceac9`.

Exact prompt template used for both inputs

```text
Classify FDA drug-induced cardiotoxicity concern from the SMILES. Reply with 1 for concern or 0 for no concern.
{smiles}
```

## Answer extraction limitation discovered during replication

The multi-traversal Qwen replication found median combined probability mass of
0.0023% on the two class tokens. Its most likely first token was "To" in
5,303 of 5,323 scored prompts. This figure measures conditional two-token
scores. It does not establish that unconstrained generated classifications
flip at the displayed rate. Validate answer extraction before using it as
evidence about generated-answer behavior.
