# APMFusion implementation notes

This project contains the APMFusion model described in the current manuscript and the minimal code path needed to train it and generate fused images.

## Manuscript-to-code mapping

| Manuscript component | Implementation | Purpose |
|---|---|---|
| FAPM | `FAPM` in `apmfusion/modules.py` | Perturbs shallow modality features during training; acts as identity during inference. |
| ISAM | `ISAM` in `apmfusion/modules.py` | Aggregates multi-receptive-field evidence with ConvLSTM and spatial competition to form semantic features. |
| MARM | `MARM` in `apmfusion/modules.py` | Mixes visible/infrared features and applies sequential cross-attention at each scale. |
| AMFG | `AMFG` in `apmfusion/modules.py` | Uses modality-conditioned responses to modulate semantic features for reconstruction and fusion. |
| Semantic head | `SemanticHeadSingleLevel` in `apmfusion/heads.py` | Predicts pixel-wise semantic labels during joint training. |
| Reconstruction head | `Decoder` in `apmfusion/heads.py` | Reconstructs each input modality during joint training. |
| Fusion head | `MultiScaleFusionHead` in `apmfusion/heads.py` | Predicts fused luminance; visible chrominance is retained for the RGB output. |

`APMFusion` in `apmfusion/model.py` runs these components in one forward pass and returns the fused image, semantic logits, and source reconstructions. In evaluation mode, only the fused image is needed by `infer.py`.

## Fixed architecture and training settings

- Three feature widths: `(32, 64, 128)`; projected feature width: `96`.
- MARM settings for the three scales `(attention width, heads, spatial-reduction ratio)`: `(32, 1, 16)`, `(64, 2, 8)`, `(96, 3, 4)`.
- FAPM samples `alpha` uniformly from `[0.3, 0.7]`, `lambda` from `[0, 1]`, and uses `r_min=0.75`.
- Complementary field scales/weights: `(2, 4, 8)` / `(0.20, 0.35, 0.45)`.
- Shared field scales/weights: `(8, 16, 32)` / `(0.15, 0.30, 0.55)`.
- Noise field scales/weights: `(16, 32, 64)` / `(0.10, 0.25, 0.65)`, amplitude `0.25`.
- Training objective: mask-weighted intensity plus 10× gradient-magnitude consistency, 0.25× semantic cross-entropy, and source reconstruction with L1 plus 0.1× SSIM. The intensity weights combine the local-variance contrast mask and semantic foreground mask with sigmoid weighting.
- Training defaults for both FMB and MSRS: 100 epochs; random scaling followed by `224×224` crops; AdamW; batch size 16; learning rate `5e-4`; weight decay `1e-4`; 5 warm-up epochs; polynomial decay power `0.9`.

## Data and checkpoints

Training expects paired RGB visible images, grayscale infrared images, and integer semantic labels under `Visible/`, `Infrared/`, and `Label/`. `train.txt` lists one image stem or filename per line. FMB uses 15 semantic classes and MSRS uses 9 by default.

`train.py` saves `last.pth` after every epoch and a dataset-named final checkpoint after the last epoch. `infer.py` takes a checkpoint and paired visible/infrared folders and writes fused RGB images. It does not require labels.

This repository does not include datasets or pretrained weights. Choose and add an open-source license before publishing, then add the repository URL to the manuscript after the repository has been created.
