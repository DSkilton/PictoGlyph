# P57 · Neo-Assyrian cuneiform

The question is whether neighbouring signs help recover a hidden sign on a different tablet. The source is a known script encoded by editors. It provides no evidence of reading wedges in photographs, translating Akkadian or discovering sound values.

## Edition and reuse

Simo Parpola, *The Correspondence of Sargon II, Part I. Letters from Assyria and the West*, State Archives of Assyria 1 (1987). The [SAAo 1 edition](https://oracc.org/saao/saa01/) credits Simo Parpola and the Neo-Assyrian Text Corpus Project (1987), with lemmatisation by Mikko Luukko (2009–11) for the AHRC-funded University College London correspondence project AH/F016581/1. The archive captures the 21 June 2017 ORACC export.

The [mirror](https://github.com/ckanchan/oraccjsonmirror/tree/ef683b52a6805f39474572fecc954a9b28cfa811) README and the catalogue credits identify the annotated edition as [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The per-file export headers separately state CC0. Retain the attribution and apply CC BY-SA 3.0 to any shared adaptation of the annotated edition. This study filters the edition, removes repeated annotations and extracts runs of signs. No corpus is bundled with the code.

The [pinned source ZIP](https://codeload.github.com/ckanchan/oraccjsonmirror/zip/ef683b52a6805f39474572fecc954a9b28cfa811) occupies 38,001,255 bytes. Its SHA-256 is `a0c93dd85c19fd5958f1f3e8b95235f2a2361d71ac523383ad2cff17a1397442`. The reader opens only the SAAo 1 catalogue and the eligible SAAo 1 tablet entries inside it. It verifies the archive before use.

## What reaches the model

- Retain catalogue entries marked public with a P-number and an unambiguous museum number. Reject duplicate normalised museum identifiers. Split by tablet in the common P57 loader.
- Read the ordered top-level grapheme descriptions of Neo-Assyrian Akkadian. Keep only simple, unmarked, single-code-point cuneiform values in the main Unicode cuneiform block. Neither transliterations nor meanings enter the sequence.
- Stop at line breaks, missing word positions, non-word events, damaged, qualified or uncertain signs, composites, nested groups, and unencoded material. Each stop begins a fresh run. The resulting sample favours well-preserved and simply encoded text.
- Count adjacent repeated word references with identical graphemes only once. Reject inconsistent repetitions or references outside their line. Different tablets can still share formulaic language.

With the pinned archive the parser reads 211 tablets, 5,990 runs, 15,408 sign occurrences and 218 distinct sign values before splitting. There are 5,720 internal positions with two visible neighbours across the whole inventory. Only validation positions that meet the experiment's query definition count towards its score.
