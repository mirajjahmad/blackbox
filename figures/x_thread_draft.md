# Working X thread

On hold. The generated-answer pilot in REPLICATION.md did not reproduce
the forced-score flips as changes in completed one-digit responses.

1/4
I tested three small open models on equivalent molecular strings.

A forced 0/1 readout looked unstable for Qwen3-4B. Across five equivalent SMILES per drug, 68.9% of molecules had at least one strict threshold crossing.

Then I checked the full token distribution.

2/4
For Qwen, the median combined probability of the two answer tokens was only 0.0023%.

Its most likely first token was "To" in 5,303 of 5,323 scored prompts.

The large flip rate describes conditional scores between two tokens. Generated-answer behavior needs a separate test.

3/4
Across 885 matched drugs, mean flip frequencies were 36.1% for Qwen, 11.2% for Phi-3.5-mini, and 0% for SmolLM2-1.7B.

SmolLM selected concern on every canonical input. Zero flips alone tells us little about predictive quality.

4/4
All three canonical AUROCs were near chance. Names gave stronger rankings in these runs.

Equivalent structures are a useful stress test, and answer extraction needs its own validation. These experiments used NF4 checkpoints and provisional FDA mappings.
