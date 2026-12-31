1/3

Can LLMs predict drug-induced cardiotoxicity from a drug’s name alone?

I benchmarked 3 open-weight LLMs across 888 drugs from FDA DICTrank.

Interestingly, Qwen3-4B embeddings of generic drug names outperformed embeddings of their molecular structures (0.675 vs 0.629 AUROC).

2/3

I trained logistic regression classifiers on frozen embeddings of generic names, SMILES and randomized drug IDs using 5-fold chemical similarity splits.

I also tried using just the last 2–6 letters of each drug’s name.

That alone achieved 0.609 AUROC.

3/3

The name advantage varied across models, with no statistically significant difference between names and SMILES.

Curious how much of the predictive signal comes from pharmaceutical naming conventions, therapeutic class associations or knowledge acquired during pretraining.
