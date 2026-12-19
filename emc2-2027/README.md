# Does a CPU Draft Need Specialists? Sequential Speculative Decoding on a Desktop

[V] **Evidence update · December 18, 2026.** The [later specialist and block-length studies](../experiments/stage-b-distillation/b5-cache-behavior/results/followup-20261217/notes.md) use 360 prompts, a 256-token cap and a revised local timer. The PDFs report the earlier 60-prompt protocol. The larger study did not establish a latency advantage for six balanced specialists over shared Q8. The [ledger](evidence-ledger.md#later-development-evidence) separates the two new target baselines from the paper tables.

[V] **EMC² 2027 work in progress, December 17, 2026.** [Named preprint](preview/paper.pdf) · [Evidence ledger](evidence-ledger.md) · [Author checklist](easychair.md) · [AI assistance](ai-assistance.md)

[V] On a Ryzen 5 5500X3D and RTX 3070, mean local client time fell from 882.6 ms to 510.5 ms with a shared CPU draft and 515.1 ms with six specialists. Both matched the full target-only greedy sequence on 50 of 60 prompts. The paired comparison showed no clear speed advantage for specialization. [V] These are 64-token prefix timings. [Diagnostic replay](../experiments/stage-b-distillation/b5-cache-behavior/followup.md) found a batch effect on some first disagreements. [U] This is a development evaluation. Independent sealed verification and author review remain outstanding.

- [Tables 1–4 and workload breakdown](../experiments/stage-b-distillation/b5-cache-behavior/results/progressive-20261216/notes.md) use a local pipe, 12 constructed workloads, and a progressive screen.
- [Table 5 and the six-workload HTTP comparison](../experiments/stage-c-end-to-end/c1-correctness/results/dev-emc2-20261215T162239Z/notes.md) use different inputs, a different draft, and a separate target-only baseline. See the [split correction](../docs/proposal.md#design-change-2026-12-15-json-split-correction-and-expanded-development-probe).
- [Named entry](paper.tex) and [review entry](review.tex) share [body.tex](body.tex), [author-prose.tex](author-prose.tex), [tables.tex](tables.tex) and [references.bib](references.bib). The named byline remains provisional. The anonymous PDF is generated locally and excluded from Git.

## Verification

From the repository root, reproduce the final warm-request summaries and paired sensitivity analysis using only the published files and Python's standard library. Build both PDFs with pdfLaTeX, BibTeX and Poppler.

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

[V] Use `audit.py --write` only to regenerate the earlier HTTP rows in `numbers.tex`. The optional `EMC2_PORTABLE_TEX=1 sh emc2-2027/build.sh` downloads a portable toolchain. The existing research host toolchain is at `/mnt/hdd1/cpu-draft-specdec/runs/emc2-20261215/.TinyTeX/bin/x86_64-linux/`.
