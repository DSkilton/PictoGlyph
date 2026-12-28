# What the structural matches can tell us

## P108 · Do comparable roles persist on other objects?

Each of six corpora supplies independent training and validation parents. An observation is a catalogue sign, letter or transcribed syllabogram. The editions differ in how they divide runs. Start and end mean the recorded order, including catalogue order in Indus. They do not determine reading direction. The parent split removes exact copies upstream. Similar formulae and related texts can still recur.

Each sign needs at least three distinct parents to get a profile, separately in each partition. The profile contains six fractions.

- How often an occurrence starts or ends a run.
- How often the sign recurs in that run or touches an identical sign.
- Distinct incoming and outgoing neighbours divided by the number of available edges in each direction. The ratio is zero when that direction has no edges.

Edges stop at run boundaries. The model compares these numbers only. The similarity is one minus the mean absolute difference. Within each of the 15 script pairs, every supported training sign nominates its nearest counterpart in the other script. All tied best candidates share the vote.

The validation panel contains every sign with sufficient validation parents, in both directions. The score is the fraction of other eligible validation targets that the nominated sign beats on fresh profile similarity. Tied comparisons give half credit. A sign without a training profile, or a nomination without a validation profile, receives 0.5. This keeps all arms on the same queries. The report counts the supported fraction of votes separately as `covered_weight`. A pair needs at least two eligible signs in each split of each script.

The control uses the exact average over permutations of training target labels within powers-of-two occurrence bands. For example, targets with 4–7 occurrences exchange labels. A singleton band remains fixed. Compare the model with this matched baseline, which can itself score well above 0.5.

The example in `p108.json` is the closest training nomination that also has measurable validation support, across both directions. Ties in the illustration use first encounter order. The percentile is specific to its recorded direction. A stable role can reflect segmentation or frequency. It does not identify a sound, meaning, translation or common ancestry.

## P111 · Can the paired sections recover unseen editorial word links?

The strict P27 Rosetta reader verifies the pinned Ugarit XML and omits English and bracketed restorations. The six directions use H for hieroglyphic Egyptian, D for Demotic Egyptian and G for Ancient Greek. For each direction, three contiguous folds cover all shared sections once. The selected arms use the legacy P27 half-sample of the other sections, rounded down. The full arm uses all other sections. The reported training count sums section appearances over folds.

The model receives only two streams of separately indexed training words grouped into corresponding sections. Neither word links nor reverse or third-stream links enter the graph. Word spellings are never compared. Each type has a vector of training counts across sections, normalised to unit length. Unseen types have zero vectors. The projected word–section–word score is cosine similarity minus its average across every circular alignment, including the true alignment. The shuffled comparison averages retrieval credit across all nonzero circular shifts. It preserves both vocabularies, marginal counts and the order inside each section.

For each held source occurrence the candidates are **all** target positions in the supplied parallel section. This task assumes section alignment. The cues use fixed weights.

- Position is −5 times the absolute difference in fractional midpoint positions.
- Frequency is the smaller divided by the larger training rate. Each rate uses the type count plus one divided by the stream token count.
- Combined adds the graph score, position and one quarter of frequency. Separate cue and paired cue rows show how much the other terms contribute.
- Shuffled keeps position and frequency and changes only the graph. Chance chooses uniformly. Site, date and object cannot discriminate positions on this single decree.

Only after scoring does the evaluator consult the editorial links. A source with several acceptable targets counts once. Tied top candidates split credit uniformly. Queries without a link are unscored. The audit gives the eligible and linked counts, seen-type coverage and total credit per section.

For review, the example with the largest unique winning margin must have a positive graph contribution and beat both the position and position-plus-frequency choices. Selection ignores the editorial links. The audit then reveals forms, P99 word IDs, zero-based positions, training token counts and the editorial result. A missing credit means the source had no retained link. The margin measures the score gap to the next candidate. A match in one occurrence does not establish a general word equivalence.
