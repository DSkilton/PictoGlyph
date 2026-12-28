# Reviewing local patterns in Linear A and Linear B

Each object gets one vote per pattern. Look first at the number of validation objects with the pattern, then at how often the controls produced it. The JSON for each arm keeps the training and validation object IDs for every evaluated candidate. The top-level coverage metric counts an object only once even when several nominations match.

## P107 · Which signs recur together?

The earlier LM IB tablet pilot explored unordered pairs shared across sites. This study searches each script from scratch. It imports no pilot winners and uses the whole development panel. The search asks two separate questions.

| Question | Eligible combinations | What the control preserves |
| --- | --- | --- |
| Which two different signs share an object? | Every unordered pair of signs found on at least two training objects apiece | Each object's distinct sign count and each sign's object frequency within a matched pair of objects |
| Which signs follow each other? | Every directed pair of eligible signs, including repetitions, at distances one and two | Every run's exact sign inventory, repetitions, length and boundaries |

Distance one means adjacent. Distance two means one intervening sign. An unordered pair may span runs. Ordered pairs stay within a single recorded run. The source editions differ in how they define a run, so compare each panel to its own control.

For unordered pairs, a fixed hash of object IDs assigns partners within each site, period and object type combination. Missing values occupy separate categories. Each draw randomly redistributes signs present on only one partner, keeping each partner's original number of distinct signs. Shared signs, unmatched objects and groups with no possible swaps stay fixed. This conditional control can have little power in small groups. The ordered control independently permutes signs inside each run.

## How the search limits false leads

Each arm nominates candidates using training objects only. For each candidate, subtract the mean count across the observation and 499 shuffles from the observed count. Use the same centring for every shuffle. Rank positive excesses with at least two training witnesses and keep ranks one to eight per family, including all ties. The reported expected count is the mean across the 499 controls alone.

For each shuffle take the largest centred count across **all searched combinations** in that family, including combinations that never make the shortlist. Count how many of those maxima equal or exceed the candidate's centred observation. Add one and divide by 500. For P107 and P113 double this probability, capped at one, to account for the two families. The smallest possible adjusted value there is 0.004.

Validation repeats the procedure over the fixed nominations, keeping absent candidates at zero. Scores use PyTorch on the selected device. NumPy supplies seeded permutations. The controls assume exchangeability within the specified groups. Adjusted probabilities describe a single script, arm and comparison under its shuffle model. They provide no global correction across experiments. The three smaller arms share validation data with the full arm. They measure sensitivity to the training sample and cannot count as independent replications.

## P109 · Where does a sign stand out?

The search pairs each sign recorded on at least two training objects with each site having at least five training objects. Shuffle site labels within matching period, object type and distinct-sign count band (1, 2–3, 4–7, 8–15 and so on). Objects with missing site labels are excluded. Unrecorded periods remain grouped together, which allows residual dating differences. Site-specific scores use one maximum across every eligible site and sign. The site tables also count witnesses elsewhere. A local excess can coexist with wide circulation. Catalogue location alone cannot establish where a sign originated.

## P110 · Can periods be compared?

Compare recorded period labels within a site and object type, with the same chronology series (LH, MM or LM) and subdivision precision. A broader label such as LM I cannot serve as a separate period against LM IA. No calendar dates are assigned. At least two labels must have five training objects each. Freeze those cells and require five validation objects in every retained cell. Otherwise report `BLOCKED_DATA` with the available counts. Eligible comparisons shuffle period labels within each matched group and the same distinct-sign bands as P109. They test enrichment by label without assuming a trend.

## P113 · What else could explain the pattern?

Repeat the exact P107 search and keep evidence on both sides. The stronger screening flag requires all of the following.

- The candidate clears the adjusted 0.05 threshold in training and validation.
- At least two validation witnesses remain after a repeated-formula screen. It drops an object if it shares a complete three-sign run or a four-sign window with training or an earlier validation object in ID order, including reverse matches.
- At least two witnesses with known sites remain after dropping any single site.
- Validation outside the largest training site still clears the adjusted threshold against the same frozen hypotheses. Ties in site size use alphabetical order. The P113 coverage rows refer to this outside-site subset.

The formula and leave-one-site counts are descriptive checks. The formula screen can discard unrelated matches on a long object and can miss short copies. Their counts refer to separate subsets. The outside-site comparison reuses validation objects and does not retrain the model. A flag supports a structural relationship in these editions. It gives no reading, meaning or translation.

For an ordered nomination the outside-site audit checks opportunities before interpreting an absence. A held object has an opportunity if one intact sequence is long enough for the specified distance and contains the required multiset of signs, in any order. Zero opportunities leave transfer untested. The displayed Linear A syllables come from the project's catalogue comparison key after scoring. A catalogue label is not a reading established by this experiment.
