# P62 and P63 · Linear A and Linear B

Both experiments keep the [P57 and P58 parent groups](../pg_discovery_research/sources.md). Each smaller sample draws from training alone. Every arm uses the same development validation parents. A tablet and its reverse stay together. Neither study uses reserved tests.

## P62 · Can an anonymous profile recover a catalogue correspondence?

1. Assemble words of two or more signs. In [SigLA](https://sigla.phis.me), require a contiguous word index and only identified syllabograms. A blank or logogram disqualifies that group. This avoids treating a logogram and a syllabogram sharing an ID as interchangeable. In [DĀMOS](https://damos.hf.uio.no), use the existing P57 intact words.
2. Assign unrelated integer labels within each training script, by first occurrence. Keep the spelling, catalogue numbers and character shapes out of the profile fit. All observed B training types compete, even those with no known A counterpart.
3. For each sign, measure the share of occurrences at the start, at the end, in two-sign words and in words repeating that sign. Add one concentration score per direction. This is the sum of squared conditional neighbour frequencies, or zero with no neighbour. Compare the six features by squared Euclidean distance. The frequency comparison uses only squared differences in log relative frequency.
4. After distances are fixed, open the reference key. Score one question per distinct A sign in validation with a reference. An unseen A query or unseen B answer earns zero. The B validation words are recorded for reproducibility and never enter the fit or determine which answers count.

**Reference key.** The [Unicode Standard, chapter 8](https://www.unicode.org/versions/Unicode17.0.0/core-spec/chapter-8/) describes the GORILA and Wingspread numbers. The [MUSINT catalogue](https://www.aegean-museum.it/musint2/en/florence/documents.inc.php) explains the shared AB designation. Join only unsuffixed AB entries in the [Linear A chart](https://www.unicode.org/charts/PDF/U10600.pdf) to matching numbered syllables in the [Linear B chart](https://www.unicode.org/charts/PDF/U10000.pdf). For example, AB008 is paired with B008, whose B transcription is `a`. Use Python’s Unicode character names. The audit records their version and the entire resulting key. No A sound value enters the comparison. Some catalogue correspondences are disputed.

**Reading the scores.** Check `profile` against `frequency` at top three, then inspect top one and mean reciprocal rank. Ties receive the average credit over the tied positions. The shuffled control computes the exact expected score across random permutations of the B labels, holding absent answers at zero. Small numbers of distinct reference signs make percentage changes sensitive to individual cases. A profile match is a lead for review. The signs in validation may also occur in training. This tests anonymous catalogue retrieval on a fixed inventory of queries, with no claim of novel decipherment.

Open `p62-correspondence.json` to inspect the queries, support, ties, shortlist distances and scores. The separate `p62-font-control.json` compares aligned Noto glyphs by cosine similarity against a random choice. The typeface designers can already have reflected catalogue relationships. It measures a modern typographic cue and provides no independent ancient handwriting evidence.

## P63 · Where do quantities appear?

| Panel | Positive target | Visible context |
| --- | --- | --- |
| `linear-a-quantities` | A standalone positive integer in a normalized entry | The preceding token in that entry |
| `linear-a-fractions` | An attestation classified as a fraction by SigLA | The preceding sign ID on that face |
| `linear-b-quantities` | A standalone positive integer in DĀMOS | The preceding token in the same transcribed line |

SigLA does not supply cardinal amounts. Its fraction annotations support a separate location test. No fraction is assigned a magnitude. The DĀMOS panel serves as a positive control for detecting editorial quantity patterns in a known script. Differences in writing systems and editorial segmentation limit direct score comparisons.

**Additional source.** P63 fetches [pyaegean v0.85.3’s normalized text](https://github.com/ryanpavlicek/pyaegean/tree/33fea0fb41c470193a1209e0d20a322f2fb1a0d7/src/aegean/data/bundled/lineara) by commit and SHA-256. Ryan Pavlicek credits Godart and Olivier’s *Recueil des inscriptions en linéaire A* (1976–1985) and [lineara.xyz](https://github.com/mwenge/lineara.xyz/tree/568f452c7a5ec80fa292cb307ead2fc6f65d07fb), which describes the tabulation by George Douros. See the [source notice](https://github.com/ryanpavlicek/pyaegean/blob/33fea0fb41c470193a1209e0d20a322f2fb1a0d7/NOTICE). The software project identifies its bundled text JSON as Apache-2.0. SigLA (E. Salgarella and S. Castellan) and DĀMOS (F. Aurora, University of Oslo) retain CC BY-NC-SA 4.0. Keep the adapted audits for local noncommercial development.

Use only the normalized `lines` of tablets whose site code and shelf number directly identify a retained P58 parent. Allow a single optional side letter a or b. Exclude ambiguous joins, unmatched IDs and other supports. Ignore translations, pictures and supplied interpretations. These edited entries can already encode decisions about which tokens belong together.

**Location test.** Hide a single token at every eligible adjacent pair. Ignore broken links, uncertain forms and standalone punctuation. Catalogue labels such as `*123` and transcriptions such as `a2` remain labels. An ASCII positive integer must occupy a token by itself. An integer alongside a fraction is an integer component only. Train on the binary label of the hidden slot and the exact preceding token. Smooth each observed rate with two pseudo-observations at the overall training rate. Unknown contexts use that training rate.

Average precision measures how often high-ranked slots contain positives, weighting by each threshold’s increase in recall. Ties enter together. The frequency baseline gives every slot the same score, so its average precision is the positive share in validation. The shuffled comparison averages 19 refits after permuting training outcomes within each parent. This preserves the mix of positive and negative slots per object. Limited variation within tablets can make this a strong control. Scores require each class on at least two parents on each side. Inspect `p63-<panel>.json` for recurring training contexts with at least three examples, every validation decision and each control draw.

### Do the entered amounts add up?

Take consecutive normalized entries containing one or more undamaged labels and exactly one final positive integer. Any other line resets the list, including headings, fractions, gaps, bare numbers and multi-amount lines. At each prefix length of three or more, ask whether the final amount equals the sum of all preceding amounts since the break. No search over subsets or alternative starting points is allowed.

For example, 2, 3, 5 gives a match. Under a uniform reordering of those three amounts, only 5 can finish the list and match, giving expected credit of one third. In general, the exact permutation baseline is the share of amounts equal to half the prefix sum. Overlapping prefixes are dependent. The difference in rates is descriptive.

The arithmetic rule has no fitted parameters, so its validation score is identical across arms. Separately, flag first labels that occur at a matching sum on at least two different **training** tablets. The list can change with the training sample. Open `p63-linear-a-arithmetic.json` to inspect training support, all successes and failures and the number of eligible validation checks for each recurring marker. A recurring label can still be coincidental. Missing entries, mixed units, editorial choices and uncertain readings can all affect a sum. The check assigns no translation or accounting role.
