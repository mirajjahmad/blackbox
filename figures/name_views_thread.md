1/4

I thought three language models ranked drugs better by name than by molecular structure.

Then I changed how I measured it.

On 888 FDA DICTrank records, the apparent advantage went three ways. Names led for Qwen, structures led for Phi, and SmolLM was close to even.

2/4

My first test compared the odds of the next token being 0 or 1. Qwen usually wanted to start with “To.”

So I froze each model and trained a simple classifier on its internal representation of either a generic name or a molecular string (SMILES).

3/4

I kept chemically similar drugs together across five folds. Name vs. SMILES AUROC on 888 provisional FDA DICTrank records:

Qwen 0.675 vs 0.629
Phi 0.583 vs 0.634
SmolLM 0.614 vs 0.621

All three 95% intervals for the difference included zero.

4/4

Did names help more for drugs mentioned often in PubMed? I found no consistent pattern across models.

For drug discovery, I’d report the input and scoring method alongside every number. Whether these results transfer to new compounds is still open.
