1/4

I fine-tuned Qwen3-4B twice to predict which drugs carry an FDA cardiotoxicity concern.

Same 50 held-out drugs. Same chemical structures. Same prompt.

I changed the training seed. The models disagreed on 21 of 50 drugs.

2/4

About 72% of my training data had a concern label. With the original class mix, every valid answer was “concern.”

I tried sampling both classes equally during training. That got the model to use both labels. So I repeated the experiment.

3/4

Both balanced runs gave valid one-digit answers for all 50 drugs. No token restrictions.

16 switched from concern to no concern.
5 switched the other way.
Only 1 drug got “concern” from both runs.

The seed affects which training examples get repeated and the adapter initialization.

4/4

I also checked ranking across 888 records using relative scores for 0 and 1. Balancing raised AUROC from .535 to .568 in one run and lowered it from .563 to .537 in the other.

Two seeds, one model, provisional DICTrank mappings. I’d hesitate to report either run alone.
