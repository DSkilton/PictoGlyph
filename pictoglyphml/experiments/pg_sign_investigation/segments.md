# Recurring units and blind checks

Both studies use the existing [development groups, credits and licence terms](../pg_discovery_research/sources.md). Training uses the selected quarter or the full set of training groups. Every arm scores the same validation objects. The comparisons are exploratory. Objects may belong to related textual traditions.

## P61 · Which sign strings recur on other objects?

Each sign ID is an indivisible token. A candidate must occur in at least two distinct training groups. Search lengths two through eight within uninterrupted runs, retaining at most 24 positive scores per length for each of three rules.

| Rule | What earns a high rank? |
| --- | --- |
| N-gram support | Many distinct parent objects contain the sequence. |
| Cohesion | Even the weakest internal split connects two pieces that co-occur more often than expected. For each split, take the base-two log of observed over expected frequency. Use the prefix and suffix frequencies at the same width and the same set of valid starts. |
| Compression | Replacing disjoint occurrences with one symbol would save space after paying for a dictionary entry. At width *w* with *d* disjoint matches, the saving in symbols is *(w − 1)d − w − 1*. Count matches left to right, separately for each candidate. |

Break ties by object support, then total occurrences, then first observation. Each rule ranks on its own. The **consensus** takes candidates selected by at least two rules. These rules share evidence and can favour the same common strings. The compression score measures one possible substitution at a time.

Freeze the lists before searching validation. For each object, count the share of all signs touched by any match, counting overlaps once. Average these fractions with equal weight per object. A second metric counts the fraction of objects with a match. Both include zero-hit objects. A lack of eligible adjacent signs blocks evaluation. A valid search with no qualifying candidates scores zero.

Repeat the entire search 19 times with signs shuffled independently within each training run, preserving lengths, frequencies and every original break. Compare against the mean control on unchanged validation. Dictionary sizes may differ between searches. The paired interval resamples validation parents with replacement 999 times and compares consensus coverage with the same parents' average control coverage. It describes sampling variation conditional on the fitted lists and controls.

Open `{source}-segments.json` to inspect all retained candidates, including those that fail to recur. Each example gives the group ID, zero-based run and zero-based starting sign. The file also records training support, validation counts, rankings, object coverage, individual shuffled scores and the paired interval. In P61, some publishers' runs already end at words, especially in Linear B. A recurring string can be a substring, formula, spelling convention or editorial artefact. Recurrence alone cannot establish word boundaries or meaning.

## P66 · What can anonymous signs recover?

Training sees integer IDs assigned in first-observation order and a list of uninterrupted streams. It never receives word locations, spellings within a sign ID, role labels, translations, document IDs or sign-family keys. The model counts adjacent signs and estimates each sign's left and right neighbour distributions, adding one observation distributed according to the training sign frequencies. The two square-root probability vectors give each sign a context profile. Profile similarity averages the left and right dot products.

| Source | Hidden boundary reference | Sign-family reference used only to score pairs |
| --- | --- | --- |
| I.Sicily Greek | Adjacent letters in simple, certain `w` elements of the verified primary Greek editions. The two letters may belong to different marked words. | Seven vowels and 17 consonants from the [P49 inventory](../pg_symbol_research/blind.py). |
| DĀMOS Linear B | Adjacent intact hyphenated words on one line, using the P57 syllabogram filter. Unsupported words and separators stop the stream. | Final written vowels of simple vowel and consonant-vowel transcriptions. Complex and numbered forms are excluded from scoring. |
| UD Coptic Scriptorium | Spaces between Coptic letter groups in sentence text. These may group multiple grammatical units. | The seven vowel letters and 17 consonant letters of the Greek-derived subset. |

Rebuild the Linear B and Coptic streams from the pinned development sources and check their flattened IDs against P57. The P57 word lists alone cannot distinguish an adjacent word from one following missing text. Greek follows [the editorial exclusions](../pg_symbol_research/language.md), keeps visible unmarked letters available for training and breaks at gaps, ambiguity, punctuation, low certainty, excluded markup, lines and blocks. Score boundaries only when both letters have an explicit word reference. Isolated marked words can contribute inside-word gaps.

- **Boundary AUC** ranks possible breaks by the log of the next sign's overall probability divided by its probability after the preceding sign. A positive score predicts a break for the separate F1 check. Read F1 alongside the number of actual breaks. Linear B has very few unambiguous between-word gaps under this filter.
- **Family pair AUC** asks whether different sign types in the same reference family have more similar profiles than pairs from different families. Each eligible validation sign type appears once in the inventory.
- **Greek role pair AUC** compares the first sign's profile at the starts of simple editorial spans, using pairs from different parent groups. References include personal names within `persName`, numbers, places, offices and organisations. The scorer checks whether two starts have the same category. This limited test cannot locate complete spans or assign a role to an unseen name.

AUC gives ties half credit. Cases with unseen sign IDs remain in the evaluation at a neutral score of zero for breaks and 0.5 for similarity. Panels lacking positive or negative references are blocked. The shuffled control averages 19 fits with order randomised within each training stream. The frequency control compares sign-frequency ratios for similarity and uses combined sign rarity for breaks, with the median rarity across all ordered type pairs as its F1 threshold. Many pairs share signs or objects. Pair counts are not independent sample sizes.

Each `{source}-blind.json` records the validation support, positive and unseen counts, family and role references, scores and shuffled draws. All inputs and results stay subject to their source terms. A model can recover structure in a known script without learning a dictionary, a translation or an unknown script's language.
