# Predicting the next sign and measuring retention

P112 asks whether a learned graph model beats simply counting which sign comes next. P114 asks which earlier links are worth carrying forward. Each study runs separately within each script, using the development partitions. The task concerns recorded order. A prediction cannot establish reading direction, sound, meaning or translation.

## What is hidden

For a validation run `A B C`, the two questions are “What follows A?” and “What follows B?”. Each prediction sees just one predecessor. No query changes the graph. A repeated pair can already be known from a different training object. The extra P112 `unseen_pairs` diagnostic scores only pairs absent from that arm’s training graph. Its denominator changes with training size, so it is unsuitable for comparing arms.

No edges cross a run or parent boundary. A parent with no adjacent signs contributes no queries. Exact duplicates were screened by the source preparation. Related formulae and near copies can still occur. The eligible parent IDs and query counts are recorded in the panel. A fingerprint covers every parent, run, position, predecessor and true answer, independently of the training vocabulary.

A missing predecessor or one with no outgoing edge falls back to destination frequency. A target outside the training graph earns zero. A tie among three top candidates earns one third if the true sign is among them. Scores within 1e-7 of the maximum count as tied. The primary score averages these credits within each validation parent, then averages parents equally. For example, one long document and one short document each get half the vote.

## P112 · Comparing graphs

All methods use the same directed, occurrence-weighted training transitions. The models have width 24 and train for 40 full-batch Adam steps at 0.03. The seed is fixed independently of the arm. PyTorch performs the learned transformations, loss and updates on the requested device.

| Method | What it learns or counts |
| --- | --- |
| frequency | Most frequent destination across all transitions |
| neighbours | Most frequent direct successor of this sign |
| node2vec | Eight biased walks per sign, each up to eight steps. The next edge is weighted by count, multiplied by 2 for a return, 1 for a direct neighbour of the previous node and 0.5 otherwise. Dead ends stop. Forward contexts up to two steps away train a full-softmax skip-gram model. |
| rgcn | A relational graph convolution with separate learned maps for outgoing neighbours, incoming neighbours and self. Each direction uses row-normalised counts. An ELU activation and a learned decoder give successor scores. |
| gat | Single-head graph attention over outgoing neighbours and a self-loop. Learned additive attention with LeakyReLU is weighted by edge multiplicity before normalisation. An ELU activation and learned decoder give successor scores. |

The two graph neural networks predict the observed training edges. Node2Vec predicts walk contexts. Compare their validation scores, since their losses use different targets. The shuffled versions permute training destinations while preserving the weighted in- and out-degrees. This is one fixed diagnostic shuffle. Frequency is invariant under it. A shuffle that leaves the graph unchanged is marked unavailable.

## P114 · Carrying earlier evidence forward

“Earlier” and “later” describe exposure to training evidence. Linear A uses Haghia Triada first, then other known sites. Missing or visibly uncertain sites are excluded and listed. The other scripts use a fixed hash of each parent ID, with even and odd groups in separate tranches. This tests transfer between samples without assuming a historical sequence. Both validation panels remain fixed across arms.

| Method | Training evidence |
| --- | --- |
| frozen | Earlier graph alone |
| fresh | Later graph alone |
| cumulative | Later graph plus earlier directed pairs found on at least two distinct earlier training parents. Each qualifying pair keeps its original occurrence count. |
| shuffled | Same as cumulative with only the retained earlier destinations shuffled |
| pooled | Every edge from both tranches |
| pooled_neighbours | Direct successor counts from both tranches |

Each learned condition fits the same R-GCN from a fixed initialisation rule. The reusable state is graph evidence. This study measures retention after rebuilding a predictor with that evidence. It cannot isolate forgetting during sequential weight updates. Compare cumulative with frozen on earlier parents to check retention, and with fresh on later parents to check transfer. Check shuffled, pooled and pooled_neighbours before attributing a gain to selective replay.

## Audit and reuse

The phase JSON records the settings and one entry per script. The `models` section contains training-only vocabularies, predictions, fallback choices, graph sizes and learned losses. The `panels` section records eligible parents, query count, fallback use, unseen targets, per-parent credits and occurrence-weighted `top1`. Paired differences use the same parent order, with 999 paired parent bootstrap resamples for descriptive 95% intervals when two or more parents are available. Intervals do not address multiple comparisons or dependence between related objects.

Each P114 arm also writes `p114-<script>-memory.json`. Its two training sections contain group IDs, an ordered-transition fingerprint and rows of predecessor, successor, occurrence count and distinct supporting parent count. The run verifies and reloads the saved state before fitting. For reuse, call `load_memory(path, digest, script, arm)` with the expected digest from a verified run. Keep these files with their original arm and source permissions. Validation outcomes never enter replay.
