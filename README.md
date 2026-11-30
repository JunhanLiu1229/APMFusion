# APMFusion

This is the source-code release project for **Appearance Perturbation and Modulation Fusion Network (APMFusion)** in the Expert Systems with Applications manuscript.

This release follows the current manuscript and keeps the model, joint training, checkpoint saving, and image-fusion inference paths.

## Model

- **FAPM** perturbs shallow visible/infrared features during training and is an identity mapping in evaluation mode.
- **ISAM** accumulates multi-receptive-field evidence with ConvLSTM, then performs spatial competition to form semantic features.
- **MARM** mixes modality features and applies sequential visible/infrared cross-attention at each scale.
- **AMFG** selects and modulates semantic response bases using modality-appearance features. A multi-scale head predicts fused luminance and combines it with visible chrominance.

The forward pass also produces semantic logits and visible/infrared reconstructions for the joint training objective.

## Install

Use Python 3.10 or 3.11. Install a PyTorch build that matches your CUDA setup, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Data layout

FMB and MSRS use paired folders and semantic labels. `train.txt` contains one image stem per line; paired files use the same stem and `.png` extension by default.

```text
Dataset/
├── Visible/    # RGB images
├── Infrared/   # grayscale infrared images
├── Label/      # integer semantic labels; 255 is ignored
└── train.txt
```

Prepare `train.txt` with the manuscript's training split: 1,220 FMB pairs or 1,083 MSRS pairs. The default class counts are 15 for FMB and 9 for MSRS.

## Train

FMB:

```bash
python train.py --dataset FMB --dataset-root /path/to/FMB
```

MSRS:

```bash
python train.py --dataset MSRS --dataset-root /path/to/MSRS
```

The defaults match the manuscript: 100 epochs, 224×224 random crops after random scaling, AdamW, batch size 16, learning rate `5e-4`, weight decay `1e-4`, 5 warm-up epochs, and polynomial decay power `0.9`. The joint loss weights are fixed to `lambda_fuse=1`, `lambda_seg=0.25`, `lambda_rec=1`, `lambda_int=1`, `lambda_tex=10`, and `lambda_ssim=0.1`.

Useful options include `--device cuda:0`, `--num-workers 4`, `--output-dir ./checkpoints/my_run`, and `--resume ./checkpoints/my_run/last.pth`. Checkpoints are saved after each epoch as `last.pth`; the final model is saved as `apmfusion_fmb_final.pth` or `apmfusion_msrs_final.pth` in the output directory.

## Generate fused images

Inference takes paired `Visible/` and `Infrared/` folders and does not require labels:

```bash
python infer.py \
  --dataset-root /path/to/dataset \
  --checkpoint /path/to/apmfusion_fmb_final.pth \
  --output-dir ./fusion_results \
  --device cuda:0
```

The checkpoint stores the semantic class count, so no model option is needed at inference. The FMB-trained model can be used directly on RoadScene and M3FD, as in the manuscript. Set `--split-file test.txt` if you want to fuse only the names listed in a split file.

## Files

```text
apmfusion/model.py       APMFusion network
apmfusion/modules.py     FAPM, ISAM, MARM, AMFG, and encoder
apmfusion/heads.py       Semantic, reconstruction, and fusion heads
apmfusion/data.py        Paired training dataset and augmentation
apmfusion/losses.py      Final joint objective
train.py                 FMB/MSRS training and checkpoint saving
infer.py                 Fused-image generation
MODEL_SPEC.md            Manuscript-to-code mapping and fixed settings
```

No datasets or trained weights are included. Add the final repository URL to the manuscript after the GitHub repository is created. Select and add the project's open-source license before publishing.
