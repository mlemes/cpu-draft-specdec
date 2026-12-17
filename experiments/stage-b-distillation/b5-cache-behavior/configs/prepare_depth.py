"""Inventory post-training quantizations and freeze inputs. Never runs inference."""
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

import gguf
from measure.manifest import write_manifest
from data.emc2_prompts import verify_inputs

H = Path("/mnt/hdd1/cpu-draft-specdec")
SOURCE = H / "runs/dev-emc2-20261215T162239Z"
PROMPTS = H / "runs/emc2-20261215/prompts"
LLAMA = Path("third_party/llama.cpp")
QUANT = LLAMA / "build/bin/llama-quantize"
DEPTH = {12: "kd-pruned-prose45json23-20261122T105044Z", 18: "kd-pruned-L18-20261122T135232Z"}
QUANTS = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def export(directory, checkpoints=None, quants=QUANTS):
    if checkpoints is None:
        checkpoints = {f"L{n}": H / "runs/b2" / name / "final.pt" for n, name in DEPTH.items()}
    directory.mkdir()
    for label, checkpoint in checkpoints.items():
        fp = directory / f"{label}-F16.gguf"
        subprocess.run([sys.executable, "-m", "models.export_student_gguf",
                        "--ckpt", checkpoint, "--ref-gguf",
                        H / "gguf/Qwen3-8B-Q4_K_M.gguf", "--out", fp, "--dtype", "f16"], check=True)
        for quant in quants:
            out = directory / f"{label}-{quant}.gguf"
            with out.with_suffix(".log").open("x") as log:
                subprocess.run([QUANT, fp, out, quant, "4"], stdout=log, stderr=log, check=True)


def inventory(path):
    reader = gguf.GGUFReader(str(path))
    tensors = {t.name: t for t in reader.tensors}
    emb = tensors["token_embd.weight"]
    mapping = tensors["output_vmap.weight"]
    if mapping.tensor_type.name != "I32" or mapping.n_elements != 151936:
        raise ValueError("invalid output map")
    total = sum(t.n_bytes for t in reader.tensors)
    row = emb.n_bytes // 151936
    return dict(path=str(path), sha256=sha(path), stored_tensor_bytes=total,
                parameters_excluding_input=sum(t.n_elements for t in reader.tensors)
                - emb.n_elements - mapping.n_elements,
                map_sha256=hashlib.sha256(mapping.data).hexdigest(),
                output_type=tensors["output.weight"].tensor_type.name,
                lookup_bytes=mapping.n_bytes, embedding_row_bytes=row,
                estimated_active_bytes=total - emb.n_bytes + row,
                estimated_five_token_union_max_bytes=total - emb.n_bytes + 5 * row)


def traces():
    archive = SOURCE / "responses.jsonl"
    if sha(archive) != "b6cc671f19cd1c5bf4cc61dbf2bc0b440195d3b94b7f02ca5d59397570c6dc36":
        raise ValueError("wrong reference archive")
    with archive.open() as f:
        refs = {r["prompt_id"]: r for r in map(json.loads, f)
                if r["state"] == "warm" and r["arm"] == "none:0" and r["repeat"] == 0}
    if len(refs) != 600:
        raise ValueError("incomplete reference set")
    manifest = PROMPTS / "prompts_manifest.json"
    if sha(manifest) != "c504850ecbb5f493617d85196aa1d1670bd50d7f26452803718e0507b2cf2c50":
        raise ValueError("wrong prompt manifest")
    rng = random.Random(1234)
    rows = []
    for domain, info in json.loads(manifest.read_text())["files"].items():
        path = PROMPTS / info["file"]
        if sha(path) != info["sha256"]:
            raise ValueError("wrong prompt set")
        prompts = list(map(json.loads, path.read_text().splitlines()))
        rng.shuffle(prompts)
        for p in prompts[:5]:
            ref = refs[p["id"]]
            if ref["domain"] != domain or not 2 <= len(ref["tokens"]) <= 64:
                raise ValueError("invalid teacher trajectory")
            rows.append(dict(id=p["id"], domain=domain, prompt=p["prompt"],
                             prompt_n=ref["prompt_n"], tokens=ref["tokens"]))
    # Matched suffix in two contexts. Concatenated IDs exercise memory only.
    stream = [t for k in sorted(refs) for t in refs[k]["tokens"]]
    fixed = [dict(id=f"fixed-{n}", domain="synthetic", prompt_n=n-64,
                  prefix=stream[2048-n+64:2048], tokens=stream[2048:2113]) for n in (256, 2048)]
    return fixed + rows


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--inventory-only", action="store_true", help="use already exported models")
    args = parser.parse_args()
    d = args.directory.resolve()
    if not args.inventory_only:
        export(d / "models")
    inputs = d / "traces.json"
    samples = traces()
    training = [H / "runs/b2" / name / "manifest.json" for name in DEPTH.values()]
    if json.loads(training[0].read_text())["data_index_sha256"] != json.loads(training[1].read_text())["data_index_sha256"]:
        raise ValueError("training data differ")
    screened = verify_inputs(samples[2:], training[0])
    with inputs.open("x") as f:
        json.dump(samples, f)
    paths = {f"L{n}-{q}": d / f"models/L{n}-{q}.gguf" for n in DEPTH for q in QUANTS}
    paths["paper-Q8_0"] = H / "gguf/students/ds-kd-pruned-json23-96M-Q8_0.gguf"
    models = {k: inventory(v) for k, v in paths.items()}
    if len({m["map_sha256"] for m in models.values()}) != 1:
        raise ValueError("token maps differ")
    sources = [H / "runs/b2" / name / file for name in DEPTH.values() for file in ("manifest.json", "final.pt")]
    write_manifest(d, run_id=d.name, files=[inputs, QUANT, Path(__file__), *sources],
                   extra=dict(stage="preparation only", models=models, traces_sha256=sha(inputs),
                              screened_training_sources=screened,
                              llama_commit=subprocess.check_output(["git", "-C", LLAMA, "rev-parse", "HEAD"], text=True).strip()))
