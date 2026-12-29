"""Count CUB models using layer shapes only. No checkpoint, data or GPU needed."""
import json
from pathlib import Path
import sys
import torch
from transformers import MambaConfig, MambaModel

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mambagir.decoder import MambaDecoder
from mambagir.model import MambaGIR
from mambagir.runtime import parameter_counts
from mambagir.vision import VisualEncoder


def counts():
    # Parameter-bearing dimensions from state-spaces/mamba-790m-hf/config.json
    config = MambaConfig(vocab_size=50280, hidden_size=1536, num_hidden_layers=48,
                         state_size=16, time_step_rank=96, expand=2, conv_kernel=4,
                         use_bias=False, use_conv_bias=True)
    encoder = VisualEncoder("B")
    report = {}
    with torch.device("meta"):
        decoder = MambaDecoder.from_backbone(MambaModel(config), adaptation="lora",
                                             rank=8, alpha=32, dropout=.1)
        for width in (768, encoder.feature_dim):
            rows = {}
            for name in ("standard", "embedding_only_head", "learnable_prompt_memory",
                         "fixed_gaussian_prompt"):
                model = MambaGIR(encoder, decoder, torch.empty(4, 256, width), 200,
                                 independent_tokenizer=(width != encoder.feature_dim),
                                 memory_control=name)
                rows[name] = parameter_counts(model)
            assert rows["standard"] == rows["fixed_gaussian_prompt"] == rows["embedding_only_head"]
            for key in ["trainable", "total"]:
                delta = rows["learnable_prompt_memory"][key] - rows["standard"][key]
                assert delta == 4 * 256 * width
            report[width] = rows
    return report


if __name__ == "__main__":
    print(json.dumps(counts(), indent=2))
