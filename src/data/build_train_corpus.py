"""Build the Stage B training corpus (docs/specs/stage-b-tooling.md section 1).

Runs locally (pyarrow):
    uv run -q --no-project --with pyarrow python -I src/data/build_train_corpus.py \
        --corpora /mnt/hdd1/cpu-draft-specdec/corpora --out /mnt/hdd1/cpu-draft-specdec/corpora/train-corrected

Evaluation material is excluded: WikiText test split, Copom minutes 262-282, and every Hermes row whose
normalised user turn matches one of the committed A4 json evaluation prompts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_prompts import copom_texts, hermes_rows, qwen_chat, wikitext_articles  # noqa: E402
from build_sealed_pool import norm, prompt_user  # noqa: E402

DEFAULT_JSON_PROMPTS = Path(__file__).resolve().parents[2] / (
    "experiments/stage-a-feasibility/a4-reference-draft/configs/prompts_json.jsonl"
)


def take(docs: list[str], budget_chars: int, rng: random.Random) -> list[str]:
    """Whole documents in seeded random order until the character budget is reached."""
    order = list(range(len(docs)))
    rng.shuffle(order)
    out, total = [], 0
    for i in order:
        if total >= budget_chars:
            break
        if docs[i].strip():
            out.append(docs[i])
            total += len(docs[i])
    return out


def ptwiki_texts(paths: list[Path]) -> list[str]:
    import pyarrow.parquet as pq

    texts: list[str] = []
    for p in paths:
        texts.extend(pq.read_table(p, columns=["text"]).column("text").to_pylist())
    return texts


def hermes_training_texts(rows: list[dict], prompts_path: Path) -> list[str]:
    """Exclude actual A4 user turns, regardless of schema, answer or prior RNG draws."""
    seen_ids, users = set(), set()
    with prompts_path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"invalid prompt at {prompts_path}:{lineno}")
            pid, prompt = row.get("id"), row.get("prompt")
            if not isinstance(pid, str) or not pid.strip() or pid in seen_ids:
                raise ValueError(f"missing or duplicate prompt id at {prompts_path}:{lineno}")
            seen_ids.add(pid)
            if not isinstance(prompt, str) or prompt.count("<|im_start|>") != 3:
                raise ValueError(f"invalid chat prompt {pid}")
            system = prompt.removeprefix("<|im_start|>system\n").split("<|im_end|>", 1)[0]
            user = prompt_user(prompt)
            if not system.strip() or not norm(user) or prompt != qwen_chat(system, user):
                raise ValueError(f"invalid chat prompt {pid}")
            users.add(norm(user))
    if not users or users - {norm(r["user"]) for r in rows}:
        raise ValueError("empty or unmatched Hermes evaluation set")
    ordered = list(rows)
    random.Random(0).shuffle(ordered)
    return [qwen_chat(r["system"], r["user"]) + r["answer"] + "<|im_end|>"
            for r in ordered if norm(r["user"]) not in users]


def write_domain(path: Path, domain: str, docs: list[str]) -> dict:
    h = hashlib.sha256()
    with path.open("w", encoding="utf-8") as f:
        for i, text in enumerate(docs):
            line = json.dumps({"id": f"{domain}-{i:07d}", "domain": domain, "text": text}, ensure_ascii=False) + "\n"
            f.write(line)
            h.update(line.encode("utf-8"))
    return {"file": path.name, "documents": len(docs), "chars": sum(map(len, docs)), "sha256": h.hexdigest()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--general-chars", type=int, default=60_000_000)
    ap.add_argument("--pt-general-chars", type=int, default=60_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json-prompts", type=Path, default=DEFAULT_JSON_PROMPTS)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    c = args.corpora
    sets = {
        "general": take(wikitext_articles(c / "wikitext103/train/train-00000.parquet")
                        + wikitext_articles(c / "wikitext103/train/train-00001.parquet"), args.general_chars, rng),
        "pt_general": take(ptwiki_texts(sorted((c / "ptwiki").glob("train-*.parquet"))), args.pt_general_chars, rng),
        "pt_fin": copom_texts(c / "copom/atas", 232, 261),
    }
    hrows = hermes_rows(c / "hermes_json/json-mode-singleturn.json")
    prompts_sha = hashlib.sha256(args.json_prompts.read_bytes()).hexdigest()
    if args.json_prompts.resolve() == DEFAULT_JSON_PROMPTS:
        a4 = json.loads(DEFAULT_JSON_PROMPTS.with_name("prompts_manifest.json").read_text())
        if prompts_sha != a4["sets"]["json"]["sha256"]:
            raise ValueError("A4 JSON prompts do not match their manifest")
    sets["json"] = hermes_training_texts(hrows, args.json_prompts)

    manifest = {"seed": args.seed, "domains": {}, "json_prompts": {
        "path": str(args.json_prompts), "sha256": prompts_sha,
    }, "sources": {
        "general": "Salesforce/wikitext wikitext-103-raw-v1 train (CC-BY-SA-3.0)",
        "pt_general": "wikimedia/wikipedia 20231101.pt shards 0-1 (CC-BY-SA-4.0)",
        "pt_fin": "Banco Central do Brasil, atas do Copom 232-261 (dados abertos); 262-282 held out",
        "json": "NousResearch/hermes-function-calling-v1 json-mode-singleturn (Apache-2.0), excluding rows whose normalized user turn matches the committed A4 evaluation prompts_json.jsonl",
    }, "parse_special": {"json": True}}
    for name, docs in sets.items():
        manifest["domains"][name] = write_domain(args.out / f"{name}.jsonl", name, docs)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: (v["documents"], v["chars"]) for k, v in manifest["domains"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
