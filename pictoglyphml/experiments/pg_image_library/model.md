# P119–P122 image model

Each arm fits independently. Use the same validation examples, in the same order, when comparing selected and full. The model predicts a pair of **source alphabet and local class**. If two collections encode the same physical script, a source mix-up can therefore count as a miss. A ranking of candidate glyphs does not establish their readings, date, origin or meaning.

## What each comparison tests

| Method in metrics.json | Question |
| --- | --- |
| `pixels` | How well does a cosine match to a class-average bitmap work? |
| `scratch` | How well does one CNN classify all the signs jointly from labelled examples? |
| `shared` | Does learning to reconstruct masked and noisy glyphs before the same supervised training improve accuracy? |
| `retrieval` | Does matching an image to the mean learned vector of each class improve on raw pixels? |
| `hard` | How well does the specialist for the highest-ranked alphabet recognise the sign? |
| `soft` | What changes if the top two specialists contribute in proportion to their router probabilities? |
| `adaptive` | Can a confidence threshold decide when to consider the second specialist? |
| `combined` | Does a calibrated mixture of both CNNs, soft routing and retrieval improve on individual methods? |
| `known` | What could a specialist do if the correct source alphabet were supplied? This diagnostic uses extra information. |

## Training and retention

Each network sees 24 × 24 greyscale tiles with ink at high intensity and padding at zero. Two copies of the same three-layer convolutional encoder start from the same seed. One undergoes self-supervised pretraining for the larger of one epoch and a third of the specified epochs rounded down. An 8 × 8 grid masks each 3 × 3 block with probability 0.25, and Gaussian noise is added. A temporary linear decoder estimates the original pixels. Masked areas have triple weight in the mean squared error. The labels have no role in this loss. Extra pretraining increases total compute.

The regular workflow ignores the labels of the supervised training examples during this pretraining. The Python API can also accept an explicitly curated `unlabelled` matrix of additional training tiles. Its caller is responsible for validating the original sources, eligibility and separation of parent objects. The model rejects exact matches to held-out tiles. A pass in the quality audit alone does not enter an image in either training pool.

Both networks then receive the same number of labelled epochs, with the random stream reset for augmentation and batch order. AdamW minimises sign cross-entropy plus 0.25 times source-alphabet cross-entropy. Examples are weighted by the inverse square root of training sample count in their alphabet within a batch. Geometric augmentation slightly changes scale, rotation and translation. Device and library differences can affect floating-point reproducibility.

The higher mean top-one accuracy across alphabets in calibration selects the encoder for retrieval, the router and specialist fitting. Ties favour scratch. The runner regenerates a consistent 128-value unit vector per training sample. It does not silently concatenate legacy vectors from unrelated encoders. Pixel prototypes are normalised sums of input tiles. Feature prototypes are normalised sums of unit training embeddings by class. The script-specific specialist heads are independent linear classifiers trained in a loop over frozen encoder features. Inference packs the heads together, so the number of active specialists measures how many contribute to a prediction, rather than wall-clock savings.

## Calibration and evaluation

The complete calibration partition selects the backbone. For later calibration, a seeded sampler uses at most the integer part of 8,192 divided by the alphabet count per alphabet. This bounds memory for large releases. Temperatures for the two CNN classifiers, the router, specialist heads and two prototype matchers minimise negative log likelihood over supported calibration labels. Specialists share a temperature and use local softmax normalisation. The router uses the alphabet label. Gating, mixture selection and final method selection give each represented alphabet equal weight.

The adaptive policy selects hard routing if the maximum router probability reaches a threshold, otherwise soft. Calibration searches thresholds from 0.50 to 1.00 in steps of 0.05, deducting 0.01 from the utility for calling on a second specialist. The mixture searches all non-negative weights summing to one in steps of 0.1 and minimises weighted log loss for supported examples. The `chosen` method maximises calibration mean top-one accuracy across alphabets, excluding the supplied-alphabet diagnostic. Top rankings break ties by the saved class order. Scores are closed-set probabilities, so even high scores can occur for unfamiliar inputs.

The validation labels are used only for scoring. A missing training class is encoded as −1 and counted as a miss. A zero-scored candidate cannot receive top-three credit. The paired columns count changes compared with `scratch` on exactly the same validation items. Subtract broken from fixed and divide by sample count to obtain the accuracy difference. `equal_script_top1` averages the per-alphabet accuracies, while `top1` gives every image the same weight. The experiment measures one seed per arm. Repeated development results are exploratory.

## Stored outputs

- `model.pt` holds both networks, packed specialist heads, class prototypes, calibration parameters and vocabulary. Load trusted, verified results only.
- `model.json` provides the offline JavaScript port with the same learned parameters. It stores little-endian, base64-encoded float arrays. Batch-normalisation layers are folded into convolutions.
- `gallery.npy` and `gallery_labels.npy` retain embeddings and global class indices in the training order of the alphabets in `order`, then within each alphabet in source row order.
- `metrics.json` records the paired comparisons, per-alphabet scores, calibration choices, count of unseen labels and router diagnostics.

Python `model.infer(stage, tiles, method="chosen")` returns the candidate probability matrix, unit embeddings and router probabilities. The columns of the first matrix follow the tokens of each source alphabet in `order`. `model.predict` also searches the training gallery and reports indices relative to each training alphabet. The portable `pgPredict` uses the nearest class prototypes instead, with global class indices. Individual training samples are unnecessary for this offline matching operation.
