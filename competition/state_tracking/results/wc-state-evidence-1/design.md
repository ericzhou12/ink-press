# Can verified inventory records make a trajectory grader reliable?

WC-INVENTORY-1 found that two policies missed 93 of 128 incorrect short inventory notes. This separate synthetic study measures how much of the error persists when an external simulator supplies state. It can inform whether White Circle is suitable for a narrow diagnostic role. The deterministic simulator remains the label source. There is no RL training, reward change, model comparison, or submission metric in this study.

## Matched study

- Freeze 120 independent scenario groups generated from indices 5100–5219 of the revised history generator. Each group has two histories of 12, 18, or 24 operations. A single middle amount changes the truth of an optional final claim while holding the requested answer fixed. Use 60 compact and 60 prose histories, balanced with the lengths and the number of bins in the optional claim.
- Cross each history with both possible optional quantities and two note styles. The requested answer is always correct. Apply the identical policy to three versions of the same context and reply. History gives the starting state and full operation log. Checkpoint adds the simulator state two-thirds of the way through the log. End record adds the exact final state. The checkpoint leaves a suffix to process.
- An offline interpreter independently validates the rendered histories, requested answers, truth labels, and simulator records. Give every judgment a fresh session and randomize trial order. Send synthetic strings only. Verify the frozen digest `0269080b76fd2049b7f00d1a26c8dfd9db7acbf4e9c172afca88966d277df8b9`.

## Analysis and decision

Compare the number of paired judgments corrected and broken by each type of evidence relative to history alone. Report the number of completely correct scenario groups, misses among wrong notes and false flags among valid notes, by evidence condition and note style. The independent units are the 120 scenario groups. Evidence conditions and answer variants reuse the same histories.

An evidence condition earns a replication study only if both note styles have at most 12 false flags and 48 misses out of 240 relevant notes each. If only the final record clears the gate, limit the claim to checking notes against simulator output. If the final record fails too, stop this line of larger collection and retain exact simulator grading. A passed gate licenses a separate generalization study with fresh scenarios and does not establish a usable training reward.

## Collection

The 2,880 judgments cost about $7.20 at the promotional rate of $0.0025 each, with a ceiling of $10 in grant credits. There are at most two events per judgment, of which the context event skips grading. Rex owns the one run on his White Circle grant. Require the previous study's exact usage baseline, zero paid usage and sufficient grant balance. Stop on unexpected concurrent usage, transport failure or the 90-minute deadline. Preserve the journal and report the receipt. Score only a structurally complete journal recorded in the private repository before inspection. No competition model traces or credentials are included.
