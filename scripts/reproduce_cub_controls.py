"""Table V. One common initialization, five CUB controls, and paired hit counts."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

CONTROLS = {
    "off_embeddings": ("no_code_memory", "standard"),
    "on_embeddings": ("cavp", "embedding_only_head"),
    "off_rvq": ("levelwise", "standard"),
    "on_rvq": ("cavp", "standard"),
    "on_gaussian": ("cavp", "fixed_gaussian_prompt"),
}


def settings(base, seed, decoder):
    config = deepcopy(base)
    config["seed"] = seed
    config["decoder"].update(family="mamba", model_path=str(decoder))
    config["generator"].update(epochs=10, batch_size=64, lr=1e-4)
    config["evaluation"].update(beam_size=8, gallery_prefix_tree=False)
    config["model"].update(head_prompt_mode="stage", conditioning="cavp",
                           memory_control="standard", slot_seed=seed)
    return config


def indicators(pred):
    import torch
    first = pred["ranks"][:, 0]
    valid = first >= 0
    hit = valid & (torch.as_tensor(pred["gallery_labels"])[first.clamp_min(0)]
                   == torch.as_tensor(pred["query_labels"]))
    return valid, hit


def compare(left, right):
    a, x = left
    b, y = right
    shared = a & b
    delta = x.long() - y.long()
    return {
        "common_valid": int(shared.sum()),
        "left_hits_common": int(x[shared].sum()), "right_hits_common": int(y[shared].sum()),
        "net_hits_one_valid": int(delta[a ^ b].sum()), "net_hits": int(delta.sum()),
    }


def run(config, manifest_path, tokenizer_path, output, device):
    import torch
    from mambagir import runtime as rt

    output.mkdir(parents=True, exist_ok=False)
    rt.seed_everything(config["seed"])
    manifest = rt.Manifest.load(manifest_path)
    artifact = rt._load_tokenizer(tokenizer_path, manifest)
    model = rt.build_generator(config, artifact, device)
    shared = rt._trainable_state(model)
    del model, artifact
    results, masks = {}, {}
    reference = None
    for name, (mode, control) in CONTROLS.items():
        cfg = deepcopy(config)
        cfg["model"].update(conditioning=mode, memory_control=control)
        directory = output / name
        checkpoint = rt.train_generator(cfg, manifest_path, tokenizer_path, directory / "generator",
                                        device, paired_initial_state=shared)
        report = rt.evaluate(checkpoint, manifest_path, directory / "evaluation", device)
        pred = torch.load(directory / "evaluation" / "predictions.pt", map_location="cpu", weights_only=True)
        signature = tuple(pred[key] for key in ("query_paths", "gallery_paths", "query_labels",
                                                "gallery_labels", "tokenizer_id"))
        if reference is not None and reference != signature:
            raise ValueError("query order, gallery, labels or tokenizer differ across controls")
        reference = signature
        valid, hit = masks[name] = indicators(pred)
        n = len(valid)
        if (abs(int(hit.sum()) / n - report["recall"]["1"]) > 1e-6 or
                abs(int(valid.sum()) / n - report["beam_valid_coverage"]) > 1e-6):
            raise ValueError("ranks disagree with retrieval metrics")
        results[name] = dict(queries=n, valid=int(valid.sum()), hits=int(hit.sum()),
                             trainable=report["parameter_counts"]["trainable"])
    if results["on_rvq"]["trainable"] != results["on_gaussian"]["trainable"]:
        raise ValueError("unequal trainable parameter budgets")
    pairs = {name: compare(masks["on_rvq"], masks[name]) for name in masks if name != "on_rvq"}
    summary = dict(seed=config["seed"], results=results, on_rvq_minus=pairs)
    (output / "controls.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "tokenizer", "mamba-model", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/paper.json")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    cfg = settings(json.loads(args.config.read_text()), args.seed, args.mamba_model.resolve())
    print(json.dumps({"controls": CONTROLS, "config": cfg}, indent=2))
    if args.execute:
        run(cfg, args.manifest, args.tokenizer, args.output, args.device)


if __name__ == "__main__":
    main()
