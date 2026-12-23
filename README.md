# Editable blue-and-white floral scroll borders

[中文使用说明](开始使用.md) · [Data and model](docs/ASSETS.md) · [Licensing](docs/LICENSING.md)

A designer can retain a repeating vine, move a flower or replace a group of side branches, and render the revised border. The generator uses two registered images. A **path map** follows the vine and branches. A **flower map** locates each bloom. Both show the stems connecting the flowers to the vine.

| Before the edit | After replacing a branch group |
| --- | --- |
| ![Original border](examples/before/generated.png) | ![Edited border](examples/after/generated.png) |
| ![Original path map](examples/before/path.png) | ![Edited path map](examples/after/path.png) |

The flower map stays fixed in this example. The two images were generated with the same prompt and seed. Open `preview.html` locally to inspect the maps, original SVGs and rendered borders at full size.

## Downloads

[Release v1.0.0](https://github.com/tomatot3/Editable-Blue-and-White-Floral-Scrolls/releases/tag/v1.0.0) · [LoRA weights](https://github.com/tomatot3/Editable-Blue-and-White-Floral-Scrolls/releases/download/v1.0.0/blue_scroll.safetensors) · [868 training pairs](https://github.com/tomatot3/Editable-Blue-and-White-Floral-Scrolls/releases/download/v1.0.0/blue_scroll_training_868.zip)

For inference, save the LoRA under `model/`. For training, extract the dataset ZIP at the repository root so that `data/pairs.csv` is present. The code examples and map renderer work independently of both downloads.

## 1. Make the two maps

Use Python 3.11 or 3.12. Run commands from the repository root. The examples and map renderer work on CPU.

```bash
python -m pip install -r code/requirements.txt
python code/conditions.py examples/before/layout.svg --out outputs/before
python code/conditions.py examples/after/layout.svg --out outputs/after
```

Each output folder contains `path.png` and `flower.png`. The input is a StructVine role-layer SVG. The renderer uses three repeats in the source frame and chooses a height of 352 pixels for SW1-C and 416 for the other prototypes. Both maps are 1024 pixels wide.

## 2. Render a border

Place the adapter at `model/blue_scroll.safetensors` or pass its path with `--adapter`. The following check only reads the maps and the adapter header.

```bash
python code/infer.py --input outputs/after --check
```

For generation, use a CUDA environment with BF16 support, [AI Toolkit](https://github.com/ostris/ai-toolkit) and [FLUX.2 \[klein\] 4B Base](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B). The archived adapter records AI Toolkit 0.13.44. Install the toolkit's dependencies and make its text encoder assets available. In the examples below, replace the paths with your local folders.

```bash
python code/infer.py --toolkit /path/to/ai-toolkit --base /path/to/FLUX.2-klein-base-4B --input outputs/before --output outputs/before.png
python code/infer.py --toolkit /path/to/ai-toolkit --base /path/to/FLUX.2-klein-base-4B --input outputs/after --output outputs/after.png
```

Each run renders the entire border from the maps. Small changes in petals and brushwork can occur elsewhere. Use the same `--seed` for paired runs. The default is 42. The common text prompt is in [configs/prompt.txt](configs/prompt.txt).

## 3. Edit a structure

This optional step uses the released [StructVine](https://github.com/tomatot3/Structure-Generation-of-Interlocking-Floral-Patterns) geometry and code. Point `--structvine` at the extracted directory containing both `code/` and `data/structural_assets/`. The three commands illustrate the edits used to construct additional layouts for training.

```bash
python code/augment.py --structvine /path/to/StructVine --asset A290 --edit reconnect --out outputs/root
python code/augment.py --structvine /path/to/StructVine --asset E10V2_A290 --edit move --out outputs/flower
python code/augment.py --structvine /path/to/StructVine --asset E10V2_A290 --edit branch --out outputs/branch
```

The script exports both pairs of maps and the edited structural files. Use `outputs/root/after`, for example, as the input to `infer.py`. See [the asset guide](docs/ASSETS.md) for supported edits and input roles.

## 4. Train the adapter

The training attachment contains 733 original pairs and 135 edited pairs. Place its `data/` directory at the repository root or set `--data` to the directory containing `pairs.csv`. Use a writable copy for training because the toolkit caches latents.

```bash
python code/train.py --check
python code/train.py --toolkit /path/to/ai-toolkit --base /path/to/FLUX.2-klein-base-4B --output outputs/training
```

[The training configuration](configs/train.yaml) specifies two controls in path-first order, batch size 4, BF16, rank and alpha 16, AdamW at 0.0001 and 1,500 optimization steps. The training entry point resolves local paths and sets the seed. The adapter attachment contains the final weights.
