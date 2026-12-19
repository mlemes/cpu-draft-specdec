# Does a CPU Draft Need Specialists? Sequential Speculative Decoding on a Desktop

[V] **EMC² 2027 work in progress · December 18, 2026.** [Named preprint](preview/paper.pdf) · [Evidence ledger](evidence-ledger.md) · [Author checklist](easychair.md) · [AI assistance](ai-assistance.md)

[V] The revised paper reports two development comparisons using the same 360 final prompts across 12 workloads, five repeats and a 256-token cap. Both use greedy Qwen3-8B Q4_K_M on an RTX 3070 and sequential CPU drafting on a Ryzen 5 5500X3D. Each comparison has its own GPU-only timing baseline.

- [Tables 1 and 2](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/notes.md#four-guesses-across-21-conditions) cover the specialist study. Shared Q8 averaged 1,900 ms and six balanced specialists 1,910 ms against 1,945 ms target-only. The shared-to-balanced ratio was 0.994 [0.985, 1.003]. Fourteen banks missed the coverage threshold.
- [Tables 3 and 4](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/notes.md#two-four-and-six-guesses) report two, four and six guesses with shared Q8. Two guesses gave the lowest mean, 1,884 ms versus 1,945 ms target-only. The speedup interval includes parity and p95 increased. Exact IDs and termination matched on 237 of 360 prompts for all five repeats.
- [Earlier 60-prompt evidence](../experiments/stage-b-distillation/b5-cache-behavior/results/progressive-20261216/notes.md) appears only in the discussion of fixed-prefix timings and disagreement replay. The [HTTP study](../experiments/stage-c-end-to-end/c1-correctness/results/dev-emc2-20261215T162239Z/notes.md) remains historical evidence.
- [Named entry](paper.tex) and [review entry](review.tex) share [body.tex](body.tex), [author-prose.tex](author-prose.tex), [tables.tex](tables.tex) and [references.bib](references.bib). The named byline remains provisional. The anonymous PDF is generated locally and excluded from Git.

## Verification

[V] Check the four tables against the [current evidence map](evidence-ledger.md#current-paper) and [workload CSV](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/workloads.csv). Per-request journals remain on the measurement host. The earlier `audit_sweep.py` command below checks only the 60-prompt comparison. From the repository root, build both PDFs with pdfLaTeX, BibTeX and Poppler.

```sh
python3 -I emc2-2027/audit_sweep.py
sh emc2-2027/build.sh
```

[V] The build writes `preview/paper.pdf` and `preview/review.pdf` under this directory. The build checks references, overflow, fonts and identifying strings in the anonymous proof. The optional `--final` mode also checks the four-page body limit and writes local files under `final/`. Neither mode submits anything.

The HTTP audit additionally needs the original research host's teacher files, raw responses and prompt records. These checks make no model calls.

```sh
python3 -I emc2-2027/audit.py --screen
python3 -I emc2-2027/audit.py
```

[V] Use `audit.py --write` only to regenerate the historical HTTP rows in `numbers.tex`. The current manuscript uses `tables.tex` directly. The optional `EMC2_PORTABLE_TEX=1 sh emc2-2027/build.sh` downloads a portable toolchain. The existing research host toolchain is at `/mnt/hdd1/cpu-draft-specdec/runs/emc2-20261215/.TinyTeX/bin/x86_64-linux/`.
