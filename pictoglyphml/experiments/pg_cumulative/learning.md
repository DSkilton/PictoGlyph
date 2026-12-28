# P100–P106 · What should a specialist keep?

This is a development experiment on the **Linear A** panel. It reopens the small P97 sign-context models. A query consists of the sign before and after a hidden position in one intact run. Predicting the middle sign does not establish the word's meaning. There is no cross-script label mapping.

The knowledge graph is for finding leads and inspecting evidence. Graph edges, suggested readings, prior validation predictions and model-generated labels never enter these fits. P97 provides the training bank, vocabulary and four checkpoints. Each selected or full arm only receives its own artifacts and its original cohort. The study checks the previous plan, result checksums, training lineage, vocabulary, feature shapes and evaluation panel fingerprints. The parent study must have completed P97. Keep the previous study in its original location.

## How to read the report

- `old` means Haghia Triada. `new` means other recorded sites pooled together. These names describe the simulated learning order. They do not date an inscription.
- `equal_parent_top1` gives each evaluated object one vote. `top1` weights individual sign positions equally. A correct answer in a tie of size k gets 1/k credit. Unseen answers stay in the denominator.
- Read each panel separately. The three selected fits share the full fit's validation questions. Neither repeated arms nor the replay in P106 give new witnesses.
- Each phase stores a compact summary, for example `P103-full/p103.json`, and a private `predictions.jsonl` with queries, choices and outcomes. Where retrieval is used, its sources include the training object and zero-based run and position indices. The source keys in P100 separate exact and embedding neighbours.
- The 95% intervals use 1,999 paired bootstrap samples of evaluation parents with fixed seed 10601. They describe variability across those objects, conditional on the split, fitted models and fixed control permutations. They do not cover model-training uncertainty or correct for testing multiple studies.

## Decisions and controls

### P100 · Can the model use similar examples?

Compare the P97 adapted model with two retrieval options. Both give a quarter of the vote to the earlier training bank and retain the adapted prediction when no evidence is available. The exact method requires identical left and right IDs. The embedding method concatenates the frozen parent's two learned context-weight rows, omitting the intercept, then uses cosine similarity. A missing row contributes zeros. If both are missing there is no positive similarity vote.

Each training parent offers its nearest positive match, splitting its vote across tied occurrences. Retrieve the five closest parents including cutoff ties and give each parent equal weight. Distinct scores use a tolerance of 1e-12 throughout. Check the number of retrieved queries together with accuracy. Broader coverage can introduce poor matches.

### P101 · Which specialist should answer?

With an attested site, route Haghia Triada queries to the frozen parent and queries from other sites to the later-only specialist. Compare with an equal mixture of both probability distributions over the union of training labels. Additional references exchange the specialists or use P97's pooled fit. The site rule is specified in advance and relies on known site metadata. It is not an origin predictor.

### P102 · What happens when specialists disagree?

Compare site routing to taking the distribution with the larger raw maximum probability, averaging distributions on ties. Inspect `disagreements`, `route_better`, `confidence_better` and `neither_correct`. Disagreement means the sets of top choices differ. Scores retain all evaluation positions. These specialist probabilities are uncalibrated and each model has its own training vocabulary. Confidence alone may be misleading.

### P103 · Does replay prevent forgetting?

Reopen the frozen parent and perform 48 updates of 128 samples with P97's optimiser settings and deterministic parent-balanced draws. Every fourth later sample is replaced by an earlier one. The result is 1,536 earlier examples and 4,608 later examples with replacement. The control is P97's saved adapted model with 6,144 later samples. This holds update count fixed but trades some exposure to the newer data for older examples. The P97 pooled reference had a different schedule. Each arm saves its own `replay.npz` without modifying the parent.

### P104 · Does the sign correspondence matter?

Reopen the Haghia Triada checkpoint and disrupt its sign-to-weight assignment using nine seeded random single-cycle permutations of the vocabulary. Each permutation maps every sign to a different slot while retaining the trained weight values. Adapt each control to the same later examples in the original order. Compare the real adapted checkpoint with the **mean accuracy** of the nine permuted models, scoring each separately. The controls retain the inherited sign inventory. Per-row `permuted_choices` lists their choices. Compare the later panel with fresh training too. Better performance than scrambled transfer alone does not imply a gain over a fresh start.

### P105 · Can earlier objects challenge a decision?

Start with site routing. Look for exact flanking signs in the earlier training bank. Each distinct parent has one vote, divided between its occurrences. Change the answer only if there are at least two parents and the same unique winner survives removal of any one parent. Also report the less restrictive `always_retrieve` control that uses any available vote. Each eligible parent can already have influenced the earlier model's weights. This is an internal disagreement check, not independent confirmation.

### P106 · Would we replace the specialists?

Repeat the fixed P103 replay recipe independently from the original training artifacts. This lets jobs run in any queue order. Compare replay against P101's two specialist choices, then inspect pooled and adapted references. `retention.worst_delta` is the smaller of the two paired differences from the corresponding specialists. A negative value identifies a panel where replay lost accuracy. Report whether both point estimates and both interval lower bounds are non-negative. These are descriptive screens with a zero margin. No method is automatically promoted and no reserved test is opened.
