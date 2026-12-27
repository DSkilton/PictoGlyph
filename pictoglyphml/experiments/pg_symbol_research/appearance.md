# Visual families and reading damaged letters

## P46 · Do similar shapes form useful families?

The public experiment renders interior Greek letters with the P33 simulation. It trains on DejaVu Serif and evaluates on DejaVu Sans. Both splits conceal 90% of the pixels and add Gaussian noise. These are printed letters from I.Sicily readings. The separate local experiment uses the approved Hiragana manuscript crops, with each crop verified against its release checksum. It requires no reading order. Public CPU replay omits that private panel.

P46 averages each 2 × 2 pixel block, subtracts each image’s mean and normalises the resulting vector. Spherical k-means starts from sampled training images with seed 4617. Twelve updates use only training pixels. The Greek simulation uses 64 centres and Hiragana uses 256, capped at the available sample size. Empty clusters are discarded. The family assignments are frozen before the training labels name the families.

Each held-out image inherits the label counts of the nearest family. The controls use overall training frequencies and a shuffle of training labels within each manuscript or inscription. That shuffle preserves group-specific frequencies and leaves single-label groups unchanged. The correspondence between a cluster and its training labels measures visual consistency. One sign appearing in multiple clusters is a candidate for variant review. Differences in handwriting, damage, font and image preprocessing are competing explanations. Shared shape cannot establish shared meaning or ancestry.

Each panel writes a `*-families.json` file with training label counts, the number of groups and up to five example IDs per family. Inspect the `centres` array as 16 × 16 normalised patterns. Use `train_ids` and `train_cluster` to inspect further examples within the approved local release.

## P50 · Does historical evidence add to image and sequence evidence?

P50 uses the same rendered Greek cases as P46. It fits separate models for pixels, visible neighbours and catalogue fields. It compares them without adjusting weights on the held-out cases.

- Image evidence uses linear discriminant scores from 16 × 16 pooled intensities, class means and a shared within-class covariance with 0.001 added to the diagonal.
- Sequence evidence uses immediate left and right letters within a visible run. Pair counts back off to the two one-sided counts, then to the training prior, with five pseudo-observations at each step.
- Catalogue evidence uses locality, broad material class and a 200-year period only when the whole date interval fits. The calendar follows P34 and omits intervals with a year-zero endpoint. Each profile is smoothed with 50 prior observations. Unknown fields contribute zero.
- Scores start with the log training prior. Add image evidence, the log sequence probability relative to the prior, and one third of the corresponding log ratio for each catalogue field. Correlated votes can double-count evidence. Scores are rankings without a probability calibration claim.

Compare `combined` with `image_neighbours` first. Other comparisons omit individual fields or move whole profiles between training groups. The shuffle uses one seeded cycle. A difference of a few answers warrants repetition with more shuffles. The same left and right letters can appear in neighbouring queries. Each individual query hides its target from its sequence and catalogue votes.

## Inspect the results

For each panel the JSON stores group identifiers, class vocabulary, supported count and validation fingerprint. Load each NPZ archive with `allow_pickle=False`. The `ids` identify queries and `groups` index the validation groups. Method arrays contain the three leading indices into `classes`, with stable ordering for display. Tied predictions receive fractional credit at the cut-off. An unseen class has truth index −1 and earns zero. Equal-group top-1 averages over groups containing a query. Method arrays ending in `_credit` preserve single-query top-1 scores. P50 records the combined candidates’ individual votes, total score and visible neighbours.

Selected arms use one quarter of the training groups. Full uses the entire eligible development pool. P46 and P50 use the same Greek queries in each arm. Neither phase opens reserved test images. Compare results within a panel. Greek letters in a controlled modern font and isolated historical Hiragana crops answer different questions.
