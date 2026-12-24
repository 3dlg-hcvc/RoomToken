# RoomTokens: Masked Diffusion over Structured Tokens for Indoor Scene Synthesis

[Xiaohao Sun](https://sun-xh.github.io/)<sup>1</sup> · [Angel X. Chang](https://angelxuanchang.github.io/)<sup>1,2</sup>

<sup>1</sup> Simon Fraser University · <sup>2</sup> Alberta Machine Intelligence Institute (Amii)

[Project webpage](https://3dlg-hcvc.github.io/RoomToken/) · [Paper](https://arxiv.org/abs/2611.30219) · [Citation](#citation)

Official implementation of **RoomTokens**. We encode a 3D room as horizontal slices of semantic classes, instance colors and facing directions. MDiRT fills in furniture while keeping the input floor plan fixed.

![RoomTokens for floor-plan-conditioned scene synthesis](docs/assets/figures/teaser.webp)

## Setup

Use Python 3.11 or 3.12. Run all commands from the repository root.

```bash
./setup.sh
source .venv/bin/activate
```

## 3D-FRONT data and weights

For scientific research only. Sign in to Hugging Face and [accept the 3D-FRONT terms](https://huggingface.co/datasets/3dlg-hcvc/RoomToken-3D-FRONT) before downloading the data. Access is automatic.

| Download from Hugging Face | Save as |
| --- | --- |
| [Processed 3D-FRONT data (train, validation and test)](https://huggingface.co/datasets/3dlg-hcvc/RoomToken-3D-FRONT/resolve/main/roomtokens.h5?download=true) | `data/roomtokens.h5` |
| [Pretrained MDiRT checkpoint](https://huggingface.co/3dlg-hcvc/MDiRT-3D-FRONT/resolve/main/mdirt-3dfront.ckpt?download=true) | `checkpoints/mdirt-3dfront.ckpt` |

## Inference

Generate RoomTokens from test floor plans and save them to `outputs/samples.pt`.

```bash
python scripts/inference.py checkpoint=checkpoints/mdirt-3dfront.ckpt \
    split=test index=0 num_samples=8 num_steps=256 temperature=1.2
```

### SceneState export

Write one SceneState JSON file per room. For 3D-FUTURE retrieval, add `asset_catalog=/path/to/threed_future_model_unified.json`.

```bash
python scripts/export_scenestate.py samples=outputs/samples.pt \
    output_dir=outputs/scenestates geometry_source=slices
```

### Evaluation

Count empty rooms and measure collisions and navigability using object bounding boxes.

```bash
python scripts/evaluate.py outputs/scenestates
```

## Data preparation

Skip preprocessing if you have the processed HDF5 file. To build it from 3D-FRONT SceneState files, place them under `data/scenestate_gt/` following the paths in [split.csv](metadata/split.csv).

```bash
python scripts/preprocess.py manifest=metadata/split.csv output=data/roomtokens.h5
```

[RoomTokens settings](configs/roomtokens.yaml) define the grid resolution and slice heights in metres. The pretrained weights use eight slices.

### Visualize a room

Use the 2D semantic slices for an intermediate check after preprocessing. The preview shows instance colors, facing directions, boundary masks and instance IDs at each height.

```bash
python scripts/visualize_processed.py data/roomtokens.h5 --split val --index 0 \
    --output outputs/data_preview.png
```

## Training

Train from scratch in a new output directory. The default uses four L40S GPUs, BF16 and eight instance colors.

```bash
python scripts/train.py data.path=data/roomtokens.h5 output_dir=outputs/train \
    trainer.devices=4 trainer.max_epochs=1000
```

Training resumes from `checkpoints/last.ckpt` under the output directory. The lowest validation loss saves `checkpoints/best.ckpt`. W&B logs training and validation losses and sampled slice panels. Set `WANDB_MODE=offline` for local logging.

## Citation

```bibtex
@misc{sun2026roomtokens,
  title  = {{RoomTokens}: Masked Diffusion over Structured Tokens for Indoor Scene Synthesis},
  author = {Sun, Xiaohao and Chang, Angel X.},
  year   = {2026},
  eprint = {2611.30219},
  archivePrefix = {arXiv}
}
```
