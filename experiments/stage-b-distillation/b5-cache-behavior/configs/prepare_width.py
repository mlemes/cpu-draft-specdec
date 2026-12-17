"""Reuse the B5 controls, binary and traces for the wider SwiGLU probe."""
import json
from pathlib import Path
import shutil
import sys

from prepare_depth import H, QUANT, export, inventory, sha
from measure.manifest import write_manifest
from train_width import BASE

HERE = Path(__file__).resolve().parent
CONTROL = HERE / "depth-inventory.json"
FORMATS = ("Q8_0", "Q5_K_M", "Q4_K_M")
WIDTHS = (2560, 3072)


def prepare(directory):
    previous = json.loads(CONTROL.read_text())
    controls = previous["extra"]
    original = H / "runs" / previous["run_id"]
    baseline = json.loads((BASE / "manifest.json").read_text())
    checkpoints = {}
    sources = [Path(__file__), HERE / "prepare_depth.py", HERE / "train_width.py", CONTROL, QUANT]
    for width in WIDTHS:
        run = directory / f"ffn-{width}"
        train = json.loads((run / "manifest.json").read_text())
        if not train["end_time"] or train["data_index_sha256"] != baseline["data_index_sha256"]:
            raise ValueError(f"incomplete or mismatched training for {width}")
        for key in ("loss", "data", "tokens", "batch_seqs", "grad_accum", "seq_len", "lr",
                    "min_lr_frac", "warmup", "weight_decay", "seed", "device", "compile"):
            if train["args"][key] != baseline["args"][key]:
                raise ValueError(f"mismatched {key} for {width}")
        checkpoints[f"W{width}"] = run / "final.pt"
        sources.extend([run / "manifest.json", run / "final.pt", run / "metrics.jsonl",
                        directory / f"host-{width}.jsonl", directory / f"init-{width}.pt"])
    inputs = directory / "traces.json"
    if sha(original / "traces.json") != controls["traces_sha256"]:
        raise ValueError("reference traces changed")
    shutil.copyfile(original / "traces.json", inputs)
    shutil.copy2(original / "draft_probe", directory / "draft_probe")
    models = {k: v for k, v in controls["models"].items()
              if k.split("-")[0] in ("L12", "L18") and k.split("-")[1] in FORMATS}
    export(directory / "models", checkpoints, FORMATS)
    for width in WIDTHS:
        for quant in FORMATS:
            key = f"W{width}-{quant}"
            m = inventory(directory / "models" / f"{key}.gguf")
            expected = models["L12-Q8_0"]["parameters_excluding_input"] + 12*3*512*(width-1536)
            if m["parameters_excluding_input"] != expected:
                raise ValueError(f"wrong parameter count for {key}")
            models[key] = m
    if len(models) != 12 or len({m["map_sha256"] for m in models.values()}) != 1:
        raise ValueError("missing arm or mismatched output vocabulary")
    write_manifest(directory, run_id=directory.name, files=[inputs, *sources],
                   extra=dict(stage="preparation only", sweep="ffn_width", models=models,
                              traces_sha256=sha(inputs), llama_commit=controls["llama_commit"],
                              screened_training_sources=controls["screened_training_sources"]))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]).resolve())
