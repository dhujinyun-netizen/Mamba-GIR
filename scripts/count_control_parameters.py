"""Count CUB models using layer shapes only. No checkpoint, data or GPU needed."""
import argparse
import json
from pathlib import Path
import sys
import torch
from transformers import MambaConfig, MambaModel

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mambagir.decoder import MambaDecoder
from mambagir.model import MambaGIR
from mambagir.runtime import load_config, parameter_counts
from mambagir.vision import VisualEncoder


def counts(*, include_native_width=False):
    # Parameter-bearing dimensions from state-spaces/mamba-790m-hf/config.json
    config = MambaConfig(vocab_size=50280, hidden_size=1536, num_hidden_layers=48,
                         state_size=16, time_step_rank=96, expand=2, conv_kernel=4,
                         use_bias=False, use_conv_bias=True)
    settings = load_config()
    encoder = VisualEncoder(settings["vision"]["variant"])
    widths = [settings["tokenizer"]["rvq_dim"]]
    if include_native_width and encoder.feature_dim not in widths:
        widths.append(encoder.feature_dim)
    levels, vocab = settings["rvq"]["levels"], settings["rvq"]["codebook_size"]
    report = {}
    with torch.device("meta"):
        decoder = MambaDecoder.from_backbone(MambaModel(config), adaptation="lora",
                                             rank=8, alpha=32, dropout=.1)
        for width in widths:
            rows = {}
            for name in ("standard", "embedding_only_head", "learnable_prompt_memory",
                         "fixed_gaussian_prompt"):
                model = MambaGIR(encoder, decoder, torch.empty(levels, vocab, width), 200,
                                 independent_tokenizer=(width != encoder.feature_dim),
                                 memory_control=name)
                rows[name] = parameter_counts(model)
            assert rows["standard"] == rows["fixed_gaussian_prompt"] == rows["embedding_only_head"]
            for key in ["trainable", "total"]:
                delta = rows["learnable_prompt_memory"][key] - rows["standard"][key]
                assert delta == levels * vocab * width
            report[width] = rows
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-native-width", action="store_true",
                        help="also count the original unprojected encoder width")
    print(json.dumps(counts(**vars(parser.parse_args())), indent=2))
