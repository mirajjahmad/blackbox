# Working X thread

Pending multi-model and repeated-traversal replication.

1/4
I gave Qwen3-4B the same molecules written two equivalent ways.

On 888 provisional FDA DICTrank records, 32.2% of normalized class scores crossed the 0.5 threshold. Same cardiac concern prompt. Same molecular structures.

This run used NF4 with thinking disabled.

2/4
RDKit verified that every SMILES pair encoded the same structure.

Scores shifted by 0.260 on average. The figure highlights a representative crossing, selected closest to the median change among strict flips.

Exact 0.5 ties are excluded from the flip count.

3/4
Drug names also ranked FDA concern labels better than SMILES.

But a trained logistic regression using just name endings reached 0.609 AUROC, close to frozen Qwen's 0.613 on full names.

This leaves several possible explanations for the name advantage.

4/4
These are model class scores for retrospective FDA label categories. Structure mappings remain provisional.

The next checks use multiple equivalent strings per drug and two additional model families. Results and reproducible code will accompany the final post.
