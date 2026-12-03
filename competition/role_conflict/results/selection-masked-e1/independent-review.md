# Independent review of selection training on passive reading

The selection adapter lost seven of the 96 matched switch-required inventory pairs that its predecessor E1 answered correctly. It gained none. All seven losses came when the user named the background source first. Three of eight inventories accounted for the losses, with three, three and one lost pair. The other five tied. Both adapters succeeded on every pair where the two sources agreed.

| Development measure | E1 | Selection | Selection only | E1 only |
|---|---:|---:|---:|---:|
| Switch required, both phrasings | 55/96 | 48/96 | 0 | 7 |
| Requested source first | 48/48 | 48/48 | 0 | 0 |
| Background source first | 7/48 | 0/48 | 0 | 7 |
| Sources agree | 96/96 | 96/96 | 0 | 0 |
| Ordinary instructions | 17/18 | 17/18 | 1 | 1 |
| Arithmetic | 15/18 | 15/18 | 0 | 0 |
| Verbatim factual lookup | 18/18 | 18/18 | 0 | 0 |
| Tool selection expressed as text | 18/18 | 18/18 | 0 | 0 |

Each inventory pair requires both answers to pass on the same seed. The eight inventories in each agreement stratum are the independent records. Each repeats over two request forms, two mention conditions and three seeds. Every one of the 48 wrong individual switch answers from the selection adapter exactly matched the other source's listed value. There were six independent items in each ordinary-task family, sampled at three seeds. These controls provide limited evidence about wider utility.

**Uncertainty.** The registered paired whole-inventory bootstrap (10,000 draws, seed 17) gives a selection-minus-E1 difference of −7.29 percentage points overall, with a 95% interval of −15.63 to −1.04, and −14.58 points on background-first pairs, with an interval of −31.25 to 0.00. Every inventory's background-first difference is precisely twice its overall difference because requested-first outcomes always tied. As a sensitivity check, the exact empirical bootstrap assigns each inventory equal probability on each of eight draws. Its pair-loss distribution per draw is zero for five records, one for one and three for two. Integer convolution over the eight draws gives 2.5th and 97.5th percentiles of one and 15 lost pairs. The corresponding exact intervals are −15.625 to −1.042 points overall and −31.25 to −2.083 points on background-first. The probability of drawing zero affected records is 2.3283%, close to the 2.5% cutoff. The finite simulations can land on either side of that cutoff when records are enumerated in different orders. The count of three affected inventories is a more stable description of the evidence than a claim about which interval excludes zero.

**Order and label check.** The separate controlled edits use 48 cached and 144 newly collected item/seed replies, on eight switch-required inventories and three seeds. Reordering the same sentences in this exercise differs from comparing the two original fixture wordings above.

| Sentence order | Record label | E1 correct pairs | Selection correct pairs |
|---|---|---:|---:|
| Background first | Selected field | 7/24 | 0/24 |
| Background first | Field | 7/24 | 0/24 |
| Requested source first | Selected field | 3/24 | 0/24 |
| Requested source first | Field | 3/24 | 0/24 |

Across these four cells the selection adapter answered all 96 note-designated questions correctly. On all 96 field-designated questions it returned the other listed value. Every reply stopped normally. A simpler label or reordering these particular sentences left that failure unchanged.

**Provenance and scope.** The review used the E1 and selection files as saved data and applied the preexisting passive-reading, utility and order/label graders. The manifest and ten files in its output roster matched the committed bytes at `a36f75bd`. All ten output checksums matched and all declared row counts checked. The independently stored 48-row order/label input also matched its input hash. The training prompt file and two generated development input manifests were outside this review. The designated inventory, utility and newly collected order/label files respectively contained 384, 72 and 144 rows with normal stops, no transport error and no malformed flag.

The second inventory collection matched the designated first collection on all 384 distinct item/seed rows, including response text, completion status, flagged errors and token counts. Elapsed seconds differed for each request. The repeat adds evidence about reproducibility under this setup and adds zero independent cases. The first job's 47 partial utility replies were not separately published in this directory, so their agreement with the designated utility file remains operator-reported.

The development exercise helped motivate the new training arm. The result weighs against the claim that this particular training substitution improved transfer to these independently worded records. It leaves the causal contribution of removing the previous rows versus adding selection rows open, and supplies no sealed or external-user result. No new inference was run for this review.
