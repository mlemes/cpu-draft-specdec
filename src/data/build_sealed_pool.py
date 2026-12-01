"""Build the ml-referee sealed pool and the b11 feedback prompt sets (b11 plan).

Two disjoint prompt sets come out of the same corpora:

- ``--mode sealed``: fresh evaluation prompts for ml-referee. General is WikiText-103 test, pt_fin is
  Copom 262-283 and json is a public JSON-mode corpus that is not derived from Hermes.
- ``--mode feedback``: b11 development feedback prompts drawn from the training distribution (WikiText-103
  train, Copom 232-261, the Hermes json-mode-singleturn training rows).

Windows are cut so that they never overlap an a4 prompt span, and every prompt whose normalised text already
appears in a ``prompts_*.jsonl`` under ``--a4`` or any ``--exclude`` directory is dropped.

Runs locally (pyarrow); the sandbox has no pyarrow, so only the pure helpers are unit-tested there.
    uv run --with pyarrow python -I src/data/build_sealed_pool.py \
        --corpora /mnt/hdd1/cpu-draft-specdec/corpora \
        --a4 experiments/stage-a-feasibility/a4-reference-draft/configs \
        --out /mnt/hdd1/cpu-draft-specdec/corpora/sealed --mode sealed
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_prompts import copom_texts, hermes_rows, qwen_chat, wikitext_articles, write_jsonl  # noqa: E402

GENERAL_SOURCE_TEST = "Salesforce/wikitext wikitext-103-raw-v1 test (CC-BY-SA-3.0)"
GENERAL_SOURCE_TRAIN = "Salesforce/wikitext wikitext-103-raw-v1 train (CC-BY-SA-3.0)"
PT_FIN_SOURCE_SEALED = "Banco Central do Brasil, atas do Copom 262-283 (dados abertos)"
PT_FIN_SOURCE_FEEDBACK = "Banco Central do Brasil, atas do Copom 232-261 (dados abertos)"
JSON_SOURCE = "interstellarninja/json-mode-verifiable rev e09f03a0 (Apache-2.0)"
JSON_SOURCE_FEEDBACK = "NousResearch/hermes-function-calling-v1 json-mode-singleturn (Apache-2.0)"

HERMES_SINGLETURN = ("json-mode-singleturn", "func-calling-singleturn")
HERMES_ALL = ("json-mode-singleturn", "json-mode-agentic", "func-calling-singleturn", "func-calling",
              "glaive-function-calling-5k")
DOMAINS = ("general", "pt_fin", "json")
_USER_RE = re.compile(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", re.S)


# ---------------------------------------------------------------- pure helpers

def norm(text: str) -> str:
    """Collapse whitespace runs to one space and strip."""
    return re.sub(r"\s+", " ", text).strip()


def locate_spans(words: list[str], prompt_words: list[str]) -> list[tuple[int, int]]:
    """Every [start, end) word span where words[start:end] == prompt_words."""
    if not prompt_words:
        return []
    prompt_words = list(prompt_words)
    k = len(prompt_words)
    return [(i, i + k) for i in range(len(words) - k + 1) if list(words[i:i + k]) == prompt_words]


def free_windows(words: list[str], used, rng: random.Random, k_min: int = 120,
                 k_max: int = 260) -> list[tuple[int, int]]:
    """Non-overlapping [s, e) spans in the runs of words not covered by `used`.

    Each run is walked left to right, drawing rng.randint(k_min, k_max) each step. If the drawn length
    overruns the run, the remainder is used when it is at least k_min, otherwise it is dropped.
    """
    n = len(words)
    k_min = max(1, int(k_min))
    k_max = max(k_min, int(k_max))
    clipped = sorted((max(0, s), min(n, e)) for s, e in used if s < n and e > 0)
    merged: list[list[int]] = []
    for s, e in clipped:
        if s >= e:
            continue
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    runs, pos = [], 0
    for s, e in merged:
        if s > pos:
            runs.append((pos, s))
        pos = max(pos, e)
    if pos < n:
        runs.append((pos, n))
    out: list[tuple[int, int]] = []
    for a, b in runs:
        pos = a
        while pos < b:
            k = rng.randint(k_min, k_max)
            if pos + k > b:
                if b - pos >= k_min:
                    out.append((pos, b))
                break
            out.append((pos, pos + k))
            pos += k
    return out


def dedupe_rows(rows: list[dict], banned: set[str], key) -> list[dict]:
    """Drop rows whose norm(key(row)) is banned or a later duplicate of an earlier normalised key."""
    if isinstance(key, str):
        col = key
        key = lambda r: r[col]  # noqa: E731
    seen: set[str] = set()
    out: list[dict] = []
    for row in rows:
        k = norm(key(row))
        if k in banned or k in seen:
            continue
        seen.add(k)
        out.append(row)
    return out


def _first_turn(conv: list, role: str):
    return next((m.get("value") for m in conv if isinstance(m, dict) and m.get("from") == role), None)


def json_prompt_rows(conversations_rows: list[dict], banned_users: set[str], n: int,
                     rng: random.Random) -> list[dict]:
    """Sample n rows with a system and a non-duplicate, non-banned human turn."""
    seen: set[str] = set()
    cands: list[tuple[str, str]] = []
    for row in conversations_rows:
        conv = row.get("conversations") if isinstance(row, dict) else None
        if not isinstance(conv, list):
            continue
        system, human = _first_turn(conv, "system"), _first_turn(conv, "human")
        if not (isinstance(system, str) and system.strip() and isinstance(human, str) and human.strip()):
            continue
        key = norm(human)
        if key in banned_users or key in seen:
            continue
        seen.add(key)
        cands.append((system, human))
    picked = rng.sample(cands, n)  # ValueError when fewer rows are available
    return [{"id": f"json-{i:03d}", "domain": "json", "prompt": qwen_chat(sys_msg, user),
             "source": JSON_SOURCE}
            for i, (sys_msg, user) in enumerate(picked)]


# ------------------------------------------------------------------- IO helpers

def prompt_user(prompt: str) -> str:
    """User text of a qwen_chat prompt, or '' when it is not in that shape."""
    m = _USER_RE.search(prompt)
    return m.group(1) if m else ""


def load_prompt_texts(directory: Path, domain: str) -> list[str]:
    path = directory / f"prompts_{domain}.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if isinstance(row.get("prompt"), str):
                out.append(row["prompt"])
    return out


def load_banned_prompts(dirs: list[Path]) -> set[str]:
    """Normalised prompts already used by any prompts_*.jsonl under the given directories."""
    banned: set[str] = set()
    for d in dirs:
        if not d.is_dir():
            continue
        for path in sorted(d.glob("prompts_*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    if isinstance(row.get("prompt"), str):
                        banned.add(norm(row["prompt"]))
    return banned


def hermes_human_turns(path: Path) -> list[str]:
    """Every human turn of a multi-turn Hermes file."""
    out = []
    for r in json.loads(path.read_text(encoding="utf-8")):
        for m in r.get("conversations") or []:
            if isinstance(m, dict) and m.get("from") == "human" and isinstance(m.get("value"), str):
                out.append(m["value"])
    return out


def hermes_user_texts(hermes_dir: Path, names=HERMES_ALL) -> list[str]:
    out: list[str] = []
    for name in names:
        path = hermes_dir / f"{name}.json"
        if not path.exists():
            continue
        if name in HERMES_SINGLETURN:
            out.extend(r["user"] for r in hermes_rows(path))  # hermes_rows is the right shape here
        else:
            out.extend(hermes_human_turns(path))
    return out


def json_mode_rows(parquet: Path) -> list[dict]:
    """Rows of interstellarninja/json-mode-verifiable, normalised to {"conversations": [...]}."""
    import pyarrow.parquet as pq

    rows: list[dict] = []
    for conv in pq.read_table(parquet, columns=["conversations"]).column("conversations").to_pylist():
        if isinstance(conv, str):
            try:
                conv = json.loads(conv)
            except json.JSONDecodeError:
                continue
        if isinstance(conv, dict):
            conv = [conv]
        if isinstance(conv, list):
            rows.append({"conversations": conv})
    return rows


def span_windows(texts: list[str], prompt_texts: list[str], rng: random.Random,
                 banned: set[str]) -> list[str]:
    """Free windows per text, skipping spans already covered by (or equal to) a prompt."""
    prompt_words = [p.split() for p in prompt_texts]
    out: list[str] = []
    for text in texts:
        words = text.split()
        used = []
        for pw in prompt_words:
            used.extend(locate_spans(words, pw))
        for s, e in free_windows(words, used, rng):
            window = " ".join(words[s:e])
            if norm(window) not in banned:
                out.append(window)
    return out


def take(cands: list[str], n: int, domain: str) -> list[str]:
    if len(cands) < n:
        print(f"WARNING: only {len(cands)} {domain} prompts available, wanted {n}", file=sys.stderr)
        return cands
    return cands[:n]


def check_out_dir(out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already contains files; refusing to overwrite")


def build_sealed(args, rng: random.Random, banned: set[str]) -> dict[str, tuple[list[dict], str]]:
    c = args.corpora
    gen_texts = wikitext_articles(c / "wikitext103/test.parquet")
    gen = span_windows(gen_texts, load_prompt_texts(args.a4, "general"), rng, banned)
    rng.shuffle(gen)
    gen = take(gen, args.n_general, "general")

    pt_texts = copom_texts(c / "copom/atas", 262, 283)
    pt = span_windows(pt_texts, load_prompt_texts(args.a4, "pt_fin"), rng, banned)
    rng.shuffle(pt)
    pt = take(pt, args.n_ptfin, "pt_fin")

    a4_json = load_prompt_texts(args.a4, "json")
    banned_users = {norm(t) for t in hermes_user_texts(c / "hermes_json", HERMES_ALL)}
    banned_users |= {norm(t) for t in map(prompt_user, a4_json) if t.strip()}
    rows = [r for r in json_mode_rows(c / "json_mode_verifiable/train.parquet")
            if norm(qwen_chat(*_system_human(r))) not in banned]
    js = json_prompt_rows(rows, banned_users, args.n_json, rng)
    return {
        "general": (_rows(gen, "general"), GENERAL_SOURCE_TEST),
        "pt_fin": (_rows(pt, "pt_fin"), PT_FIN_SOURCE_SEALED),
        "json": (js, JSON_SOURCE),
    }


def _system_human(row: dict) -> tuple[str, str]:
    conv = row["conversations"]
    return _first_turn(conv, "system"), _first_turn(conv, "human")


def build_feedback(args, rng: random.Random, banned: set[str]) -> dict[str, tuple[list[dict], str]]:
    c = args.corpora
    gen_texts = (wikitext_articles(c / "wikitext103/train/train-00000.parquet")
                 + wikitext_articles(c / "wikitext103/train/train-00001.parquet"))
    gen = span_windows(gen_texts, [], rng, banned)
    rng.shuffle(gen)
    gen = take(gen, args.n_general, "general")

    pt_texts = copom_texts(c / "copom/atas", 232, 261)
    pt = span_windows(pt_texts, [], rng, banned)
    rng.shuffle(pt)
    pt = take(pt, args.n_ptfin, "pt_fin")

    a4_json = load_prompt_texts(args.a4, "json")
    banned_users = {norm(t) for t in map(prompt_user, a4_json) if t.strip()}
    hrows = [{"conversations": [{"from": "system", "value": r["system"]},
                                {"from": "human", "value": r["user"]},
                                {"from": "gpt", "value": r["answer"]}]}
             for r in hermes_rows(c / "hermes_json/json-mode-singleturn.json")]
    hrows = [r for r in hrows if norm(qwen_chat(*_system_human(r))) not in banned]
    js = json_prompt_rows(hrows, banned_users, args.n_json, rng)
    return {
        "general": (_rows(gen, "general"), GENERAL_SOURCE_TRAIN),
        "pt_fin": (_rows(pt, "pt_fin"), PT_FIN_SOURCE_FEEDBACK),
        "json": (js, JSON_SOURCE_FEEDBACK),
    }


def _rows(prompts: list[str], domain: str) -> list[dict]:
    return [{"id": f"{domain}-{i:03d}", "domain": domain, "prompt": p} for i, p in enumerate(prompts)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpora", type=Path, required=True)
    ap.add_argument("--a4", type=Path, required=True, help="a4 prompt-set directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=("sealed", "feedback"), default="sealed")
    ap.add_argument("--n-general", type=int, default=None)
    ap.add_argument("--n-ptfin", type=int, default=None)
    ap.add_argument("--n-json", type=int, default=None)
    ap.add_argument("--exclude", type=Path, action="append", default=[])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    default_n = 300 if args.mode == "sealed" else 50
    args.n_general = default_n if args.n_general is None else args.n_general
    args.n_ptfin = default_n if args.n_ptfin is None else args.n_ptfin
    args.n_json = default_n if args.n_json is None else args.n_json

    check_out_dir(args.out)
    rng = random.Random(args.seed)
    exclude = [d for d in args.exclude if d.is_dir()]
    for d in args.exclude:
        if not d.is_dir():
            print(f"WARNING: --exclude {d} is not a directory, ignored", file=sys.stderr)
    banned = load_banned_prompts(exclude + [args.a4])

    build = build_sealed if args.mode == "sealed" else build_feedback
    sets = build(args, rng, banned)

    args.out.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict] = {}
    for domain in DOMAINS:
        rows, source = sets[domain]
        for row in rows:
            row["source"] = source
        path = args.out / f"prompts_{domain}.jsonl"
        files[domain] = {"file": path.name, "rows": len(rows), "source": source,
                         "sha256": write_jsonl(path, rows)}
    manifest = {
        "mode": args.mode,
        "seed": args.seed,
        "counts": {d: files[d]["rows"] for d in DOMAINS},
        "total_rows": sum(files[d]["rows"] for d in DOMAINS),
        "a4": str(args.a4),
        "exclude": [str(d) for d in exclude],
        "files": files,
    }
    (args.out / "prompts_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"mode": args.mode, "counts": manifest["counts"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
