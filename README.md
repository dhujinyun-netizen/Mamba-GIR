# Mamba-GIR

Mamba-GIR uses residual vector quantization (RVQ) to assign fixed-gallery identifiers and codebook-aware visual prompting (CAVP) to condition a Mamba decoder on a query image. The repository contains dataset preparation, tokenizer training, generator training, evaluation and CAVP ablations.

## Results in the manuscript

Table II reports image R@1 (%) on four fixed galleries.
The scale refers to the pretrained Mamba decoder.
The table reproduces the values printed in the manuscript.

| Decoder | In-Shop | CUB | Cars | Aircraft | Average |
| --- | ---: | ---: | ---: | ---: | ---: |
| 130M | 83.9 | 87.2 | 89.1 | 83.8 | 86.0 |
| 790M | 85.6 ± 0.46 | 89.6 ± 0.53 | 92.0 ± 0.41 | 88.1 ± 0.66 | 88.8 ± 0.52 |
| 1.4B | 86.8 ± 0.51 | 90.1 ± 0.52 | 92.4 ± 0.57 | 88.4 ± 0.78 | 89.4 ± 0.60 |
| 2.8B | 87.4 ± 0.58 | 90.7 ± 0.63 | 92.7 ± 0.47 | 88.8 ± 0.74 | 89.9 ± 0.52 |

The manuscript reports the CUB query latency and peak memory comparison between IRGen and Mamba-GIR-790M on an NVIDIA RTX A6000 (FP32, batch size 1, beam width 8).

## Setup

Install PyTorch and torchvision for your CUDA environment, then run `python -m pip install -r requirements.txt`. Provide the dataset images and pretrained backbones locally. The source tree contains no model weights.

### Inference with 790M weights

Download the [790M inference package](https://github.com/dhujinyun-netizen/Mamba-GIR/releases/tag/weights-790m-v1) for your dataset and unzip it. Each package includes `USAGE.txt`, a dataset manifest and matching identifiers. Use `python -m mambagir.infer --help` for the command options. The `recall` field in `metrics.json` gives image recall at ranks 1, 4 and 8 as fractions. Multiply by 100 for percentages. The separate `raw_key_hit` field measures hits before filtering and expanding identifiers.

## Train and evaluate

The default reproduction protocol uses five independent runs per dataset
for the 790M, 1.4B and 2.8B configurations. The 130M configuration uses one
run per dataset.

For each run, Average is the equally weighted mean of R@1 across the four
datasets. The script then computes the mean and sample standard deviation
across the five run averages. All values are rounded after aggregation.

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
export DECODER_SCALE=790M
export RUN_ROOT=runs/reproduction-main
bash scripts/reproduce.sh plan
bash scripts/reproduce.sh run
```

The first command prints the plan. The second prepares the four splits, trains each tokenizer and generator, and evaluates the final configured epoch. The default seeds are 3407 through 3411. Set `DECODER_SCALE=130M` to use only 3407. Set `MAMBA_MODEL` to the matching pretrained decoder and choose a separate `RUN_ROOT` for each scale. To select other seeds, set `SEEDS` to a space-separated list of distinct integers.

Each run saves its configuration, parameter counts, retrieval metrics and raw beam outputs locally. The script writes `average_seed<seed>.json` for each matched set of four datasets. With two or more seeds it also writes each dataset's `summary.json` and the overall `average_summary.json`. Use `python -m mambagir --help` for individual stages.

### CAVP ablations

The 790M ablation script trains each of the twelve Table IV variants with the corresponding main-run tokenizer for each dataset and seed. Ten variants use all five seeds. The embedding-only head and learnable prompt memory each use the first seed once per dataset. Single-run outputs include the four-dataset average and omit the sample standard deviation.

```bash
python scripts/reproduce_ablations.py --run-root "$RUN_ROOT" \
  --mamba-model "$MAMBA_MODEL" --output runs/ablation-790m
```

Add `--execute` to run the plan. If you set `SEEDS` above, pass the same list with `--seeds`. To run just the two single-run controls, add `--variants embedding_only_head learnable_prompt_memory`. The embedding-only head retains codebook attention in the prompts and uses decoder embeddings for prediction and alignment. Learnable prompt memory replaces the prompt-side RVQ vectors with trainable slots while retaining RVQ vectors in the head.

### Additional evaluation commands

- `python -m mambagir.reproduction --help` exports portable splits and paired key mappings from a trained tokenizer.
- `python -m mambagir.diagnostics --help` computes raw-key and ranking diagnostics from saved training-workflow predictions.
- `python -m mambagir.benchmark --help` profiles latency and peak memory for a training-workflow checkpoint.
- `python -m unittest discover -s tests -v` runs the implementation checks.

For the reference Transformer, set `decoder.family` to `transformer`.

## Licenses

The original Mamba-GIR code is MIT licensed. The MambaVision architecture retains the NVIDIA Source Code License-NC. See NOTICE and the licenses directory for attribution and terms. Obtain benchmark images from the respective dataset providers.
