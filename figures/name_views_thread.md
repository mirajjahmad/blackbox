1/3

I thought three language models ranked drugs better by name than by molecular structure.

Then I changed how I measured it.

On 888 FDA DICTrank records, the apparent advantage went three ways. Names led for Qwen, structures led for Phi, and SmolLM was close to even.

2/3

My first test compared the odds of the next token being 0 or 1. Qwen usually wanted to start with “To.”

So I froze each model and trained a simple classifier on its internal representation of either a generic name or a molecular string (SMILES).

3/3

I kept chemically similar drugs together across five folds. All three uncertainty intervals included zero.

The two tests ask different questions. What a classifier can learn from a model’s features can differ from what the model will say in a prompt.
