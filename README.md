# Mamba-GIR

Mamba-GIR uses residual vector quantization (RVQ) to assign fixed-gallery identifiers and codebook-aware visual prompting (CAVP) to condition a Mamba decoder on a query image. The repository contains dataset preparation, tokenizer training, generator training, evaluation and CAVP ablations.

## Results in the manuscript

Table II reports image R@1 (%) on four fixed galleries. The scale refers to the pretrained Mamba decoder. The values below are transcribed from the manuscript. Training with the scripts below produces a new run.

| Decoder | In-Shop | CUB | Cars | Aircraft | Average |
| --- | ---: | ---: | ---: | ---: | ---: |
| 130M | 83.9 | 87.2 | 89.1 | 83.8 | 86.0 |
| 790M | 85.6 ± 0.46 | 89.6 ± 0.53 | 92.0 ± 0.41 | 88.1 ± 0.66 | 88.8 ± 0.52 |
| 1.4B | 86.8 ± 0.51 | 90.1 ± 0.52 | 92.4 ± 0.57 | 88.4 ± 0.78 | 89.4 ± 0.60 |
| 2.8B | 87.4 ± 0.58 | 90.7 ± 0.63 | 92.7 ± 0.47 | 88.8 ± 0.74 | 89.9 ± 0.52 |

The manuscript reports the CUB query latency and peak memory comparison between IRGen and Mamba-GIR-790M on an NVIDIA RTX A6000 (FP32, batch size 1, beam width 8).

## Setup

Install PyTorch and torchvision for your CUDA environment, then run `python -m pip install -r requirements.txt`. Provide the dataset images and pretrained backbones locally. The source tree contains no model weights.

## Train and evaluate

Use the original dataset images and official metadata. The processed training, gallery and query splits are in [manifests/](manifests/README.md). The ordered gallery mappings used for the manuscript’s bucket analysis are in `mappings/`. Training exports its new identifiers and their ordered gallery members alongside each run.

| Dataset | Tokenizer and generator target pool | Searchable gallery | Evaluation queries |
| --- | ---: | ---: | ---: |
| In-Shop | 25,882 train + 12,612 gallery | 12,612 gallery | 14,218 query |
| CUB | 5,994 train | 5,994 train | 5,794 test |
| Cars196 | 8,144 train | 8,144 train | 8,041 test |
| FGVC-Aircraft | 6,667 train + validation | 6,667 train + validation | 3,333 test |

The In-Shop gallery labels are used for tokenizer supervision, same-identity pairing and the auxiliary class loss. The held-out query split is used during evaluation. `configs/paper.json` specifies the 200-epoch tokenizer, 400-epoch generator, four RVQ stages, 256 codewords per stage and the default conditioning and decoding settings. Supply the official MambaVision-B-21K `mambavision_base_21k.pth.tar` and the local pretrained Mamba directory.

```bash
export CUB_ROOT=/datasets/CUB_200_2011 CARS_ROOT=/datasets/cars196
export AIRCRAFT_ROOT=/datasets/fgvc-aircraft-2013b INSHOP_ROOT=/datasets/InShop
export VISION_CHECKPOINT=/weights/mambavision_base_21k.pth.tar
export MAMBA_MODEL="$PWD/weights/mamba-790m"
export RUN_ROOT=runs/reproduction-main
bash scripts/reproduce.sh plan
bash scripts/reproduce.sh run
```

The first command prints the plan. The second prepares all four splits, trains tokenizer and generator for seeds 3407, 3408 and 3409, evaluates the final configured epoch and aggregates means and sample standard deviations. For individual stages and overrides, use `python -m mambagir --help`. Runs record their configuration and parameter counts. Evaluation records image R@1, raw-key and collision statistics, and raw beam outputs for each run. To repeat a different decoder scale, use a matching pretrained model directory and a distinct `RUN_ROOT`.

### CAVP ablations

Use the same tokenizer and image roles per dataset and seed. The ablation script generates explicit configurations for the ten conditioning controls, trains each variant, evaluates the four datasets and summarizes per-dataset and equal-weight mean R@1.

```bash
python scripts/reproduce_ablations.py --run-root "$RUN_ROOT" \
  --mamba-model "$MAMBA_MODEL" --output runs/ablation-790m
```

Add `--execute` to run the plan. Use `--variants patch_attention levelwise full_cavp` to run the two core comparisons. Generic patch attention uses a common head and alignment summary. Level-wise prompting selects the matching stage summary while keeping the same prediction memory. Full CAVP adds prompt-to-codebook attention. The no-code-memory control removes that attention and uses decoder embeddings for prediction and alignment.

### Additional evaluation commands

- `python -m mambagir.reproduction --help` exports portable splits and paired key mappings from a trained tokenizer.
- `python -m mambagir.diagnostics --help` computes raw-key and ranking diagnostics from saved training-workflow predictions.
- `python -m mambagir.benchmark --help` profiles latency and peak memory for a training-workflow checkpoint.
- `python -m unittest discover -s tests -v` runs the implementation checks.

For the reference Transformer, set `decoder.family` to `transformer`.

## Licenses

The original Mamba-GIR code is MIT licensed. The MambaVision architecture retains the NVIDIA Source Code License-NC. See NOTICE and the licenses directory for attribution and terms. Obtain benchmark images from the respective dataset providers.
