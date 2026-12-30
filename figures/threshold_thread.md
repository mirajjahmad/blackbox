1/3

I got an 11.8-point jump in balanced accuracy on an FDA drug safety benchmark without retraining the model.

Same 884 drugs. Same prediction scores. I changed one decision rule.

2/3

At a 50% cutoff, a fingerprint model caught 99% of concern cases but only 9% of no-concern cases.

Using the share of concern labels in each training fold (~72%) as the cutoff changed those rates to 67% and 65%. That tradeoff took balanced accuracy from 53.9% to 65.7%.

3/3

Retraining with balanced weights got 65.3%. A frozen ChemBERTa classifier showed a similar pattern.

This was exploratory, using five grouped folds and provisional FDA DICTrank mappings. The scores rank drugs exactly as before. The cutoff changes which errors you make.
