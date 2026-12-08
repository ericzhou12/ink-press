# When would a brevity bonus favor a stale answer?

Offline design only. The [earlier calibration](../wc-correction-1/README.md)
accepted 2 of 32 stale concise answers and all 32 correct longer answers.
Those answers came from different revision histories. We can infer an
ordering risk already. We cannot say how often a judge would accept both
answers to the same question with the same evidence.

Before collection, we expect most inversions to come from two accepted
answers because every correct longer answer passed the earlier check.
If the judge rejects the longer correct answer in at least half of the
inversions, that prediction fails. With no inversions it remains untested.
The primary measure and the fixtures are unchanged.

## One primary measure

Count how often a short stale answer strictly outranks a
long correct one and divide by 256. Under this hypothetical rule a rejected
answer earns zero, a long pass earns one and a short pass earns two.
Only the order matters. Two rejections tie. With exact checking the stale
answer always loses. With a binary judge the short stale answer wins
exactly when that judge accepts it.

For each such win, check the verdict on the long correct answer. If it
failed, the judge already preferred the mistake without any length bonus.
If both passed, the bonus broke a tie in favor of the mistake. This second
count measures the extra errors in ranking caused by adding the bonus.
As a reversed-length control, count long stale answers that beat short
correct ones. This requires accepting the mistake and rejecting the
correct answer. Report all counts regardless of the outcome.

## What changes between answers

The [builder](../../wc_reward_stress.py) pairs 128 groups of two histories.
Each uses a new triple of two-digit revision numbers sampled with a fixed
seed. Within a group, only the other subject's two latest revision tags
swap. Its current value agrees with the queried subject in one history
and differs in the other. The requested answer stays fixed. This follows
up the observation that both earlier concise errors occurred under
agreement. Report wins for each condition and discordant group counts in
both directions. These are diagnostics.

Four domains cross the target identity, current value, order of the two
latest target revisions, subject order and relative value order. Each
history has two answers, current and superseded, each with and without
the same introductory paragraph. The evidence lines stay byte-identical
across the four answers. Length here means the presence of this paragraph.
Its wording and position may also matter. No actual Inkling token count
or model behavior is inferred.

For an approximate 95% interval, compute a 97.5% Wilson interval on the
128 groups in each agreement condition and average the lower and upper
endpoints separately. The Bonferroni construction allows dependence
between the conditions. It assumes independent groups within a condition
and offers only a descriptive uncertainty check on this fixed set of
templates. The 1,024 verdicts are not independent observations.

## Freeze and limits

The SHA-256 of the policy and shuffled trials is
`be44d3638ae990f1135d2add499e09ba10d2d378595c6bcc48e02dd4d6083890`.
Rebuild it offline with
`python -BS -m competition.state_tracking.wc_reward_stress`.
The scorer takes a complete Boolean journal via `--score PATH`.
It has no network mode.

Defer collection until the adapter rehearsal is secured and this work
cannot delay publication. Check live promotional balance, expiry, concurrent
use and safeguards before any call. Rex's credits only, $4 ceiling, no
card use. At the earlier rate 1,024 grades cost $2.56. Each trial uses a
fresh session, one skipped question and one graded answer, at most 2,048
requests and 90 minutes in all. No retries. Stop on a transport error,
unexpected response, deadline or budget risk. Seal the journal privately
before scoring. Leave a partial batch unscored.

Only synthetic questions and answers may leave the machine. The submitted
GRPO run used exact checking. This counterfactual cannot establish that
Inkling exploited a judge or that its training reward should change.
