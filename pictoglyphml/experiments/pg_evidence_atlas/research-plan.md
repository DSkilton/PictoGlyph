# P91–P98 proposal · From independent search to prospective tests

## The decision

Can PictoGlyph nominate a reproducible relationship between anonymous signs or their contexts, then use the relationship to make a better prediction on separate objects?

The [Linear A pilot](leads.md) is a preview. It fixes the relationship family and lets the program find the pairs. It uses previously explored development material. P91–P98 remain proposed experiments.

## Proposed experiments

| Study | What the system searches for | What would count against the result |
|---|---|---|
| P91 · Repeated sequences | Scan anonymous runs for motifs two to five signs long, including repeats. Record distinct parents and rank by excess recurrence. | Shuffle inside runs, keeping gaps, length and inventory. Measure each candidate against the strongest result across all lengths in each shuffle. |
| P92 · Roles in a sequence | Discover where motifs occur, including starts, endings, interiors, runs around dividers and longer repeated forms. Reveal editorial boundaries only after ranking. | Compare with patterns matched for support, length and document type. Keep unknown boundaries separate. Drop the proposed role if position alone explains it. |
| P93 · Substitutions | Find different signs that occupy the same left and right frames. Compare their behaviour on unseen parents and their visual similarity where aligned images exist. | Match frequency and site and leave repeated formulae together. A shared position may reflect different entries in a list. A proposed substitution must improve masked prediction. |
| P94 · Metadata | Test which combinations of site, date interval, material, object type and hand predict the occurrence of a frozen candidate. Report field coverage, opportunity counts and abstentions. | Compare with text alone, leave one field out, permute metadata by parent inside appropriate strata, then hold whole sites or hands out. Mark a test with insufficient outside opportunities as inconclusive. |
| P95 · Relations involving quantities | Search a short, predeclared family of roles such as repeated amount, difference, subtotal or ratio across all eligible markers. Keep the exact arithmetic and the failing cases. | Compare with position and list length, shuffle amounts within compatible units and correct for the full rule search. Reject arithmetic across incompatible units. |
| P96 · Transfer and challenge | Run the same searches on known-script controls, then on Linear A and Indus independently. Hide readings and analyst-chosen candidates during fitting. | Withhold entire families of similar objects. Compare with frequency and order-preserving controls. Measure how often false relationships survive on known material. |
| P97 · Does memory help? | Compare a fresh model, retrieval of prior eligible evidence, a compatible parent checkpoint, and both together. Use the same inputs, compute budget and evaluation objects. | Keep current evaluation parents and near duplicates out of every memory source and parent fit. If lineage is incomplete, block that comparison. Track new-task benefit and performance on earlier tasks. |
| P98 · Independent replication | Deposit the frozen shortlist, model, controls and expected direction before inspecting a separately sourced collection of genuinely new objects. Record confirmations, failures and coverage in the graph. | A different edition of an old tablet checks robustness to transcription. Only new, disjoint parents contribute independent replication. Leave existing reserved tests sealed. |

## Controls shared across studies

- Preserve selected-17, selected-42, selected-73 and full training with identical development questions. Record which candidates recur across samples. An object seen in several arms remains one witness.
- Start with the existing, pinned and permitted data. Use only attested fields. For example, do not infer trade links from the proximity of points in the viewer. Keep variants, repeated editions and physical parents in a single partition.
- Split the training material again by parent for nomination and calibration. Freeze candidates and the scoring function before opening evaluation labels. Report rank stability, opportunity counts, support by independent parent, grouped uncertainty, failed cases and controls. For predictions, report the change from baseline on the same cases and the fraction covered.
- Bind the candidate list, anonymous ID map, code, inputs and assignment hashes to the run. Publish every tested rule in the local audit, including failed searches. Report how many searches a null distribution covers and the smallest attainable probability.
- Keep evidence classes separate. An occurrence, a possible role and a proposed translation are different claims. A frequent pattern alone cannot supply a meaning. Prioritise a proposed function only when it makes a testable prediction and survives alternatives.

## A reusable memory

A small versioned index can point to immutable run directories. Give each entry a stable ID, study, snapshot, partition, physical parents, source hashes, model version, rule, provenance, support, counterexamples, uncertainty and reuse permission. Store model weights, fitted vocabulary and preprocessing settings together. Do not put raw images or private notebooks in the repository.

Use two retrieval modes. Research browsing can inspect exploratory development evidence and failures. Training retrieval should return only eligible, independently sourced training records with verifiable lineage. Freeze a retrieval snapshot before evaluation. Record the IDs actually used in each prediction. A model's own output does not provide a fresh independent label.

For the first test, nominate patterns blind and then inspect whether closing positions, document type or site explain their recurrence. The present SA-RA₂ and A-DU results motivate these checks. Treat both as previously seen examples and report novel candidates separately.
