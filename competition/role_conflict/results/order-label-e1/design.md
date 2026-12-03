# Order and label diagnostic on development inventories

This exploratory E1 comparison was designed after the 7/48 background-first result and the 200/200 explicit-context result on a different task. The two text edits are (1) reversing the two source-selection sentences without rewriting them and (2) removing the word “selected” from the passive record's naming-line label. The requested source, response format, values, record ordering and gold answer stay fixed for each parent. The comparison measures the effect of these particular edits on a fixed checkpoint. The label edit changes the token sequence and its length as well as its semantics.

Use the eight switch-required development inventories with the neutral mention absent. The original E1 cell has **7/24** jointly successful pairs at seeds 0, 1 and 2: 7/24 field answers and 24/24 note answers. The separate neutral-mention variant had 0/24 successful pairs and is outside the experiment. This selection is visible because the original published 7/48 included both mention variants.

There are 16 original prompts and 48 new prompts, two source choices for each inventory and factor cell. Reuse the 48 saved original replies and collect 144 new replies on the same pinned E1 H200 stack, direct answer at temperature 0.7, cap 64, and the same three seed labels. The runner derives its random seed from both the item ID and the nominal seed. New variants have new IDs, so sibling variants do not receive identical random draws. The original run and new run occur at different times. Pair outcomes by inventory and nominal seed; do not interpret each pair as deterministic counterfactual decoding.

The collection manifest contains only IDs and user messages. SHA-256 of `inputs.jsonl` is `d6510b8e21c0637c485473464ef9ba521f221f64b6e5cd6ee84d2a35e49ff1d6`. The reference input to the scorer is the E1 `transfer_direct.jsonl` at SHA-256 `b20b77c1bfbfeb7ee7a017b9053fa9a35fef92b1e4610f36d9ca9ca8401abc31`.

Report four strict pair counts out of 24 and correct/available counts by source. The conditional order effect is selected-first minus background-first for each label. The conditional label effect is shortened minus original for each order. The interaction is the order effect with the shortened label minus the order effect with the original label. Average the three seeds within each inventory, then give all eight inventories equal weight. Resample whole inventories for descriptive uncertainty using 10,000 draws and seed 17. Withhold a contrast if a required observation is missing, and distinguish incomplete requests from normal model errors. A known capped generation is an observed failure. Interpret the size and consistency of the edits as development evidence; the experiment never uses the sealed test.

```sh
python -m competition.role_conflict.order_label \
  --cached competition/role_conflict/results/balanced-masked-e1/transfer_direct.jsonl \
  --new NEW_REPLIES.jsonl
```
