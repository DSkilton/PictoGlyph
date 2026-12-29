# Reading the ResNet-18 comparisons

Each run freezes one ResNet-18 checkpoint and extracts its 512 features per labelled crop. Its original sign classifier and alphabet router stay fixed. All experimental readers see the same validation crops in the same order. The unit is a crop. Several crops can come from one manuscript or writer.

| Phase | Method | Question |
| --- | --- | --- |
| P134 | shared | How often does the original classifier identify the exact alphabet and class? |
| P134 | known | How well could the new specialist heads do if supplied the correct alphabet? |
| P135 | hard | Does trusting the router's first choice help? |
| P135 | soft | Does mixing its first two alphabets help? |
| P135 | adaptive | Should the second alphabet contribute only when the router is uncertain? |
| P136 | retrieval | Which training class has the nearest mean feature vector by cosine similarity? |
| P136 | combined | Does a mixture of shared, soft and retrieval scores help? |
| P137 | ordered, shuffled | Does seeing a preceding crop help beyond seeing a random crop from the same corpus? |
| P139 | chosen, confidence | How does the calibration winner perform on all queries and those above a confidence cutoff? |

## What gets fitted

The specialist for each alphabet is a linear head trained by backpropagation on the corresponding training rows with AdamW and the same epoch count as the supervised backbone. Retrieval uses a normalised mean of the unit training vectors per class. A class ID only has meaning within its alphabet. Two identical-looking tokens from different alphabets remain separate answers.

Temperatures for the router, specialist heads and retrieval minimise calibration log loss. The shared classifier retains its recorded temperature. The routing and mixture search uses at most 8,192 calibration rows with a cap per alphabet. Soft routing renormalises the two most likely alphabets before combining their specialist predictions. Adaptive routing uses hard above a threshold in 0.50–1.00 and soft below it. It maximises equal-alphabet accuracy less a 0.01 penalty per second-head consultation. Both heads are computed during evaluation, so this penalty models a possible cost.

The blend searches weights in steps of 0.1 that sum to one and minimise equal-alphabet log loss on supported calibration cases. The reader with highest equal-alphabet calibration accuracy is saved as the default. The known-alphabet diagnostic cannot win. Validation labels only score predictions. Unseen classes count as misses, zero-probability guesses receive no credit, and exact ties follow vocabulary order.

## P137 and real lines

The pool lacks reading order. This study replays Corpus Litterarum v2 training lines through the original parser, repeats cross-partition duplicate removal and checks all retained labels and pixels against the saved panel before applying any training subset. A pair requires consecutive positions within one line of one parent. Missing positions break a pair. No order is inferred from filenames or other alphabets. The phase reports BLOCKED_DATA when a paired comparison is unavailable.

The previous crop's predicted class supplies the cue. For training count n from that class to a candidate, and N total observed successors, multiply the candidate score by `(1 + 8n/(N+4))^w` then renormalise. Clean calibration pairs select w from 0, 0.25, 0.5, 1 and 2. Zero leaves image scores unchanged. The fixed comparisons always use 1. The shuffled control reassigns preceding crops, excluding the original predecessor and the query itself. Both clean and centre-masked trials use the same assignments. The masked trial zeros the central 8 by 8 pixels in both crops. Compare each against its corresponding image-only row and shuffled control.

## Local outputs

- `alphabets.csv` gives each method's per-alphabet scores against shared.
- `decisions.csv` pairs validation predictions, targets, confidence and preceding-row indices. Class IDs follow the concatenated vocabulary in the recorded alphabet order. A target of −1 is unseen.
- `vision.pt` stores the backbone, heads, class means, training transitions, vocabulary and calibration settings. It can run without the training archives. Use only trusted local checkpoints.
- `metrics.json` records chosen settings, router accuracy, P137 coverage and validation scores. Fixed and broken count changes relative to each row's paired control. The confidence row uses only accepted queries and gives its coverage. Its control uses those same queries.

For inference, call `vision.predict(stage, tiles, previous=None, topk=5)` on prepared 24 by 24 ink crops as a uint8 array with 576 columns. Optional preceding crops must correspond one-to-one. Each result includes candidates with scores, the original image ranking, whether context was applied and an abstention flag. The cutoff is the 20th percentile of image-only confidence on calibration, with ties accepted. A high score alone cannot establish that an unfamiliar script is represented or that a prediction is correct.
