# P82 · Blind comparisons in Coptic and Egyptian

Can word forms with similar neighbours share an editorial category? This is a transfer of the **method** in [P74](../pg_semantic_discovery/known.md). Each corpus has its own vocabulary and model. No weights, labels or translations cross languages.

## Inputs

P82 uses the pinned [P57 sources](../pg_discovery_research/sources.md), preserving their document splits, duplicate filters and selected samples. Only the following files are needed.

- **Coptic Scriptorium** · UD train and development CoNLL-U files. Use published developer annotations for reference labels. Omit Sahidica and the publisher test set.
- **Ancient Egyptian Sentences** · The BBAW tomb texts file. Treat the P57 text ID as the parent. Several texts may share a tomb. There is no guarantee of independence at tomb level.

The loader verifies each file digest. Keep the private output with the source credits in the plan.

## Five checks

| Panel | Form seen during training | Scoring key from held documents |
|---|---|---|
| Coptic entity | Exact FORM on an integer token row | Entity type on a single closing annotation, including single-token mentions |
| Coptic POS | Same | Universal part of speech |
| Egyptian gloss | Ordered Unicode glyphs of one edited word | Exact cotext_translation |
| Egyptian lemma | Same | Exact lemmaID |
| Egyptian POS | Same | Part of speech |

Coptic training keeps alphabetic Coptic forms. Sentence breaks, non-letters, empty nodes and gaps interrupt adjacency. Multiword ranges are wrappers around component rows and contribute no extra token. Coptic entity scoring ignores opening-only annotations, multiple close markers and identity suffixes. A final token of an annotated mention may be a modifier. It need not identify the referent on its own.

Egyptian processing uses only complete, single-line, unambiguous sign sequences retained by P57. Every kept sentence must match the original parent. Repeats on the same text count once. Discard sentences with conflicting word segmentation. Repeated copies can contribute conflicting reference labels. Missing values, uncertainty marked by a question mark and placeholders are excluded from scoring keys. Omit forms with more than one retained reference value for the task. Ignore unannotated forms at scoring time. This restriction does not filter training text.

## Reading the outputs

Open `p82-*.json` in each arm. Training maps forms to opaque integers and fits the P74 distribution of immediate neighbours on the left and right, including boundaries. A word's frequency, position and editorial segmentation remain available in this design. CUDA computes the pair similarities. The controls use frequency similarity and 39 seeded shuffles within the original runs. Reference labels are used to score those similarities.

The primary pair AUC gives half credit to ties and to comparisons involving an unseen form. The held panel and its digest include the reference labels and parent IDs. They remain fixed across training sizes. A score of 0.5 can reflect missing evidence. Check `comparison_coverage`, the share of comparisons between matching and contrasting pairs in which all forms have training support. The supported-only scores apply to a changing subset. Interpret them as diagnostics.

`strongest` and `counterexamples` include pairs for inspection. Graph observations use the first ten supported pairs in descending similarity order, with lexical ordering inside score ties. Each side cites one example parent. The full list of parent references is in `reference_parents`. Forms and documents recur across pairs. Counts of pairs are unsuitable as independent sample sizes. This experiment tests agreement with editorial categories. It does not demonstrate translation, cross-script equivalence or transfer to an undeciphered language.
