1/5

What’s more useful to an LLM trying to flag cardiac safety concerns — a drug’s name or its chemical structure?

I tested Qwen3-4B, Phi-3.5-mini and SmolLM2-1.7B on FDA DICTrank.

All three initially ranked drugs better by name. Then I checked how I was scoring them.

2/5

I asked for 1 if a drug raised concern and 0 otherwise, then compared the probabilities of those two tokens.

On 5,303 of 5,323 structure prompts, Qwen’s most likely first token was “To”. Comparing 0 and 1 told me little about how it would actually answer.

3/5

I tried a second test. I kept each model’s weights fixed and trained a classifier on its embeddings of drug names or SMILES (molecular structures written as text).

I used the same 888 drugs for both inputs and kept similar structures together in five-fold cross-validation.

4/5

AUROC by input, generic name vs. SMILES (0.50 = chance)

Qwen3-4B: 0.675 vs. 0.629
Phi-3.5-mini: 0.583 vs. 0.634
SmolLM2: 0.614 vs. 0.621

The name advantage varied by model. All three 95% confidence intervals for the difference included zero.

5/5

Why does this matter for drug discovery?

Early in discovery, you can have a molecular structure long before you have a generic name.

For screening new compounds, I’d want to see performance on unfamiliar structures. This retrospective test leaves that question open.
