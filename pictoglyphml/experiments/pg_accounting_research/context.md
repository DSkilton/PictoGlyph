# P88 and P89 · What can we predict before seeing a quantity?

Both studies reuse the SigLA tablet split and the pinned, normalised GORILA entries. All faces belonging to a parent stay together. The site control uses the catalogue prefix, a rough archive proxy. Each experiment gives all its methods the same held rows. The only query fields available to the predictor are site and an optional cue. The measurements below are exploratory because the collection and six KU-RO mismatches have already informed the questions.

## P88 · Does an attributed hand add information beyond site?

The first task predicts whether an amount includes a fraction. A second, smaller task predicts whether a KU-RO amount equals the sum of the entire compatible prefix under P75. Its audit keeps the original expected value, recorded value and signed difference. An incomplete line or change of qualifier breaks the prefix. Eligibility requires at least two preceding compatible entries.

A tablet contributes a hand only when all available faces share one site-consistent attribution such as HT Scribe 9. Ambiguous or absent attributions stay in the evaluation and use the site forecast. We also shuffle known hand assignments across whole training tablets within site. If a hand tends to write a particular type of list, that could explain an apparent improvement. These data cannot establish an individual scribe's practice or explain a mismatch by themselves.

## P89 · Do candidate commodity labels predict numerical patterns?

The two questions concern a non-integer amount and an amount of at least ten. They use identical entries. We keep an exact final label of CYP, GRA, OLE, OLIV or VIN before the quantity. Other candidate markers on the line, including compounds, disqualify the row. These labels are editorial cues. A predictive association might reflect a unit, record type or transcription convention. It cannot establish a translation or a conversion ratio.

For both tasks and P88's fraction task we use the P67 positive amount parser, preserving exact rational values. We skip uncertain or malformed rows and exclude KU-RO and PO-TO-KU-RO entries. We never carry a label over a line break. The P89 shuffle moves complete ordered label lists between training tablets with the same site and number of eligible rows. Unique lengths can remain fixed.

## How to read a result

Each training tablet has total weight one, divided equally across its eligible rows. Each site rate includes two tablet weights at the overall training rate. A cue observed on two or more training tablets at the same site gets its own estimate with two tablet weights at the site rate. Otherwise the site estimate applies. Unseen sites use the overall training rate. All settings stay fixed across the selected and full runs.

The score is one minus mean squared probability error, averaged first within tablets and then across tablets. Higher is better. A gain of 0.01 means 0.01 less squared error. It does not describe a change in classification accuracy. The shuffle score averages 99 separately scored training permutations using seed 8819. A null that rarely changes the forecast carries little information. Check the audit's `changed_forecasts` alongside `changed_draws`.

The CSV's `n` counts eligible rows. The phase JSON files show eligible and voting tablet counts, training rows, held predictions, support and per-row changes from the site control. The graph aggregates changes by tablet and cue. A panel is blocked with fewer than two training tablets, two held tablets or two held tablets with supported cues. Such a panel contributes no graph votes. A blocked audit may still include descriptive forecasts for inspection.
