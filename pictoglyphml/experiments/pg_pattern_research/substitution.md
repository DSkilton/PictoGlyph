# P93 · Substitution in shared frames

Can a second sign that occurs between the same neighbours help predict a masked sign on a different tablet? This study searches all training frames independently of the P91 shortlist. It uses the existing ordered Linear A sign runs. Each interior position in every validation run supplies one question, even when its answer never appears in training. No context crosses a break.

## Building a candidate list

Record every distinct immediate left and right pair for each central sign in training. Two signs receive a link for a shared frame only when they can be witnessed on different training parents. Their weight is the number of qualifying frames divided by the size of the union of their frame inventories. Normalise each sign's outgoing weights to sum to one. A sign without a link keeps its own vote.

The `candidates` list in `p93.json` gives these training pairs, their shared frames and weights before query-specific exclusions. There are no aligned image observations for this panel. Signs in similar list slots can denote entirely different things.

## Masking and controls

For every question, use up to five consecutive signs centred on the mask, shifting the window to stay inside its run. Where at least three other signs are visible, exclude any training parent containing this exact visible pattern in either direction, regardless of its hidden sign. Refit all methods on the remaining parents for this question. The `omitted` field lists exclusions. This check addresses local repetitions. It cannot rule out paraphrases or shorter formulae.

| Method | Evidence |
| --- | --- |
| frequency | Relative frequency of each training sign |
| counts | Immediate left and right counts pooled with two frequency votes, then exact frame counts with two votes from that pooled prediction |
| substitution | Keep 70% of the counts distribution and redistribute 30% along training links |
| matched | Average scores over 19 deterministic permutations of sign identities in the link matrix within the same dominant training site and power-of-two frequency band. Missing sites and singleton strata stay fixed |

The matched baseline is a sensitivity check. Dominant site ties are settled by name. Small strata may leave some links unchanged.

## Interpreting results

A top tie shares one credit across signs within 1e-12 of the maximum. Unseen answers and queries without donors score zero. The `top1` row weights each position equally. The `parent_top1` row weights each parent equally after averaging its positions. The audit gives paired differences with 1,000 parent bootstrap draws, conditional on this fitted panel. Check both scores against counts and the matched control before pursuing a pair. A single aggregate gain cannot validate any particular substitution or reading.
