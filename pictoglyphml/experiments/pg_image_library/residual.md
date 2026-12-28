# Residual image comparison

This extra experiment asks whether a deeper visual encoder with skip connections improves **joint alphabet and sign recognition**. The comparison uses the same training and validation tiles as each arm of the main study. The original method selector stays frozen throughout this comparison. A validation improvement is a reason for a later replication, and gives no automatic vote in the deployed mixture.

## Architecture and controls

The model is a small residual network trained from scratch for 24 × 24 greyscale images. A 5 × 5 convolution produces 12 feature maps at 12 × 12. Three residual blocks each have two 3 × 3 convolutions with batch normalisation. The first block has an identity shortcut. The next two use stride two and a 1 × 1 projection on the shortcut. The last feature map has shape 28 × 3 × 3. A dense layer produces 128 features for a joint sign classifier and an auxiliary source-alphabet classifier.

The residual model and the `scratch` CNN share the seed, batch sizing rule, supervised epochs, augmentation routine, dropout rate, AdamW schedule, sign and alphabet losses, and inverse square-root sample weighting described in [model.md](model.md). Their architectures and compute costs differ. This experiment tests the complete change in architecture and cannot isolate the effect of skip connections. Neither network uses external weights. This is a custom small network, distinct from ResNet-18.

## Scoring and reuse

After training, both heads for the joint sign task score each validation tile. Each class is an alphabet and its local sign identifier. Equal-script top-one averages the accuracy of each source alphabet. Top-three ties use the saved class order. A class absent from training counts as a miss. `fixed` counts examples that scratch missed and the residual model recognised. `broken` counts the reverse. The gain in percentage points is 100 times their difference divided by the validation count. The correct source alphabet is never supplied at inference.

The workflow writes `residual.json` with pooled and per-alphabet metrics and `residual.pt` with the trained parameters, alphabet order, class vocabulary, seed and epoch count. Use a verified arm and the exact development partitions from the same run. The helper checks the saved scratch metadata and panel lengths. The study's source manifest, checksums and split generation establish the identity of the individual examples.

For Python inference on a verified arm, supply an unsigned 8-bit matrix with one flattened 24 × 24 tile per row, bright ink on a black background.

```python
from pictoglyphml.experiments.pg_image_library import residual

probabilities = residual.infer(stage, tiles, device="cpu")
```

Columns follow the same alphabet and token order as `metrics.json`. Scores are uncalibrated softmax outputs over the training vocabulary. These recognition results do not determine a symbol's date, location, language or meaning.

## Optional ResNet-18

Use `residual.fit(splits, info, device, stage, epochs=epochs, seed=seed, resnet18=True)` for a second comparison. It writes `resnet18.pt` and `resnet18.json` in the same arm. Use `residual.infer(stage, tiles, resnet18=True)` to replay it. Both residual candidates are independent of one another and of the main selector.

This implementation follows the ResNet-18 basic-block layout with two blocks at each width of 64, 128, 256 and 512. Each block has two 3 × 3 convolutions. Downsampling stages use stride two in the first block with a projection shortcut. The stem is a single-channel 3 × 3 convolution with stride one. The first stage keeps all 24 × 24 pixels. The following stages produce 12 × 12, 6 × 6 and 3 × 3 maps. Global average pooling feeds the two linear classification heads. These changes to the ImageNet stem preserve more spatial detail in tiny inputs.

The model trains from scratch with the same augmentation, objective, optimiser and supervised epoch count as the other two supervised classifiers. ResNet-18 caps the batch size at 96 on CUDA and 32 on CPU to limit memory use. It can therefore take more optimisation steps per epoch. Its comparison measures the combined effect of the model and training settings. The implementation uses PyTorch directly and requires no pretrained weights, downloads or torchvision installation.

## Offline compact model

`portable.export(stage)` loads the verified compact checkpoint and returns an object that can be encoded as JSON. It folds batch normalisation into each convolution and writes the packed weights in little-endian float32 format. The standalone `residual.js` function `pgResidual(data, tile)` returns a probability for each alphabet and sign pair in the saved order. Use a flat 576-byte ink tile. The larger ResNet-18 is available through Python only.
