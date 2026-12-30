# Viking Age runes as an independent benchmark

**Proposed study.** No runic inscriptions were used in P148–P151. Keep the existing panels stable. Use a separate snapshot for a future transfer evaluation.

A useful starting point is the 16-rune Younger Futhark. Store the source's language or language variety separately, including uncertainty. The [Viking Ship Museum](https://www.vikingeskibsmuseet.dk/en/professions/education/viking-age-people/runes) explains the transition from Elder to Younger Futhark. The [Swedish National Heritage Board](https://www.raa.se/kulturarv/runor-och-runstenar/att-lasa-runor-och-runinskrifter/) describes how a k-rune can represent k or g. It also illustrates long-branch and short-twig forms and later dotted variants.

## What to collect

* Start with [RuneS-DB inscription data, version 1.0.0](https://doi.org/10.5281/zenodo.21788307), published by the Göttingen Academy under CC BY-SA 4.0. Check its TEI elements for explicit rune occurrences, order, historical period, damage and source IDs before deciding which tasks it supports. The publisher lists the archive. An HTTP 403 prevented local inspection during the design review.
* [The Scandinavian Runic-text Database](http://www.nordiska.uu.se/forskn/samnord.htm) at Uppsala provides another potential source. Read its [terms for application use](https://www.uu.se/en/department/scandinavian-languages/research/research-projects/scandinavian-runic-text-database/) before integrating it. Link repeated editions of the same stone.
* Keep the actual sign, visual variant, diplomatic transliteration, normalisation, translation and interpretation on separate records. Use [the National Heritage Board's transcription principles](https://www.raa.se/hitta-information/runor/begrepp-och-principer-for-translitterering/). A letter in a normalised transcription cannot safely reconstruct a carved form. Record the source, editor and uncertainty of each observation. Keep modern tracings separate from photographs.
* Record fragment joins, inscription bands, reading direction, date intervals, region, material, findspot, present location and attributed carver separately. Exclude uncertain order from sequence inference. Break windows at uncertain signs or damage. Verify that each image belongs to the same physical object and occurrence before combining modalities.

## A falsifiable first comparison

1. Mask a well-documented rune in an intact sequence. Compare counts, an independently trained runic specialist and a shared reader adapted using exactly the same amount of runic training data. Use a fresh vocabulary for the runic stream. Keep the held-out answers, normalised text and translations hidden. Compare at matched training exposure.
2. Keep all editions and images of an object on one side. Group near-identical memorial formulae into families and report transfer to unseen formula families separately. Check for memorised names. Test an unseen region or attributed carver where sufficient groups exist.
3. Add period, region and material one at a time. Compare against shuffled metadata, coverage-matched controls and missing values. Report accuracy, top-three results, uncertainty, abstentions, parent counts and failure cases. Run a separate reading task for ambiguous signs only when an editor provides aligned evidence for the reading.
4. Check whether adding runic data helps or harms the unchanged earlier streams. Preserve failed transfers. A benefit to masked-rune recovery alone cannot establish a cultural connection or a translation of another script.
