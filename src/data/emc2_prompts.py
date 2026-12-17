"""Build six development workloads for the frozen JSON23 draft. Never writes the sealed pool."""
import gzip
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_sealed_pool import (HERMES_ALL, JSON_SOURCE, hermes_human_turns,
                               json_mode_rows, json_prompt_rows, load_banned_prompts, norm, prompt_user)
from prepare_prompts import qwen_chat, write_jsonl

ROOT = Path(__file__).resolve().parents[2]
HDD = Path("/mnt/hdd1/cpu-draft-specdec")
A4 = ROOT / "experiments/stage-a-feasibility/a4-reference-draft/configs"
TRAIN = HDD / "runs/b2/kd-pruned-json23-20261122T041545Z/manifest.json"
SOURCES = {
    "HumanEval.jsonl.gz": ("https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz",
                          "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef", "MIT"),
    "test.jsonl": ("https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
                   "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14", "MIT"),
    "pg11.txt": ("https://www.gutenberg.org/cache/epub/11/pg11.txt",
                 "01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e", "Project Gutenberg #11"),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_overlap(rows, documents):
    keys = {}
    for row in rows:
        prompt = row['prompt']
        key = norm(prompt_user(prompt) or prompt)
        if not key or key in keys:
            raise ValueError(f"duplicate or empty prompt {row['id']}")
        keys[key] = row['id']
    # NUL keeps separate training documents from forming an artificial match.
    text = "\0".join(norm(doc) for doc in documents)
    for key, pid in keys.items():
        if key in text:
            raise ValueError(f"training collision: {pid}")


def verify_inputs(rows, train_manifest=TRAIN):
    hashes = {}
    for directory, expected in json.loads(train_manifest.read_text())["data_index_sha256"].items():
        index = Path(directory) / "index.json"
        if sha(index) != expected:
            raise ValueError(f"teacher index changed: {index}")
        info = json.loads(index.read_text())
        path = Path(info["input"])
        if sha(path) != info["input_sha256"]:
            raise ValueError(f"teacher input changed: {path}")
        with path.open() as fh:
            check_overlap(rows, (json.loads(line)["text"] for line in fh))
        hashes[path.name] = info["input_sha256"]
    return hashes


def build():
    c = HDD / "corpora"
    public = c / "emc2-public-20261215"
    for name, (_, digest, _) in SOURCES.items():
        if sha(public / name) != digest:
            raise ValueError(name)
    rng = random.Random(20261215)
    sets = {}
    for domain in ("general", "pt_fin"):
        path = A4 / f"prompts_{domain}.jsonl"
        if sha(path) != json.loads((A4 / "prompts_manifest.json").read_text())["sets"][domain]["sha256"]:
            raise ValueError(path)
        sets[domain] = [{k: row[k] for k in ("id", "domain", "prompt", "source")}
                        for row in map(json.loads, path.read_text().splitlines())]

    banned = {norm(x) for name in HERMES_ALL
              for x in hermes_human_turns(c / "hermes_json" / (name + ".json"))}
    existing = load_banned_prompts([HDD / "referee/pool-prompts", HDD / "b11/feedback-prompts"])
    parquet = c / "json_mode_verifiable/train.parquet"
    if sha(parquet) != "8123caf9a7c75a5c07310cbfc9d3a0fded911faf265d12b63cd4c28cfeeaf312":
        raise ValueError(parquet)
    candidates = json_prompt_rows(json_mode_rows(parquet), banned, 500, rng)
    sets["json"] = [r for r in candidates if norm(r["prompt"]) not in existing
                    and len(r["prompt"].encode()) <= 1800][:100]
    with gzip.open(public / "HumanEval.jsonl.gz", "rt") as f:
        code = [r["prompt"] for r in map(json.loads, f)]
    math = [qwen_chat("Solve this math problem step by step.", json.loads(line)["question"])
            for line in (public / "test.jsonl").read_text().splitlines()]
    book = (public / "pg11.txt").read_text().split("\nCHAPTER I.\n", 1)[1].split("THE END")[0].split()
    translation = [qwen_chat("Translate the passage into Brazilian Portuguese. Return only the translation.",
                             " ".join(book[i:i+80])) for i in range(0, len(book)-79, 80)]
    for domain, values, name in (("code", code, "HumanEval.jsonl.gz"), ("math", math, "test.jsonl"),
                                 ("translation", translation, "pg11.txt")):
        sets[domain] = [dict(id=f"{domain}-{i:03}", domain=domain, prompt=p, source=SOURCES[name][0])
                        for i, p in enumerate(rng.sample(values, 100))]
    if any(len(group) != 100 for group in sets.values()):
        raise ValueError("incomplete workload")
    return sets


def main(out):
    sets = build()
    rows = [r for group in sets.values() for r in group]
    hashes = verify_inputs(rows)
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    for domain, group in sets.items():
        path = out / f"prompts_{domain}.jsonl"
        files[domain] = dict(file=path.name, rows=len(group), sha256=write_jsonl(path, group), source=group[0]["source"])
    manifest = dict(status="development", seed=20261215, files=files, sources=SOURCES,
                    json_source=JSON_SOURCE, teacher_inputs=hashes, training_manifest_sha256=sha(TRAIN),
                    normalized_substring_collisions=0)
    (out / "prompts_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(len(rows), "development prompts checked against", len(hashes), "teacher inputs")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
