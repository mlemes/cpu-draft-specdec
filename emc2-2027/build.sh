#!/bin/sh
# Run from any directory. All TeX auxiliaries live in a fresh temporary directory.
set -eu
package=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
case ${1:-} in
    '') mode=preview ;;
    --final) mode=final ;;
    *) echo "Usage: sh build.sh [--final]" >&2; exit 2 ;;
esac
work=$(mktemp -d "${TMPDIR:-/tmp}/emc2-build.XXXXXXXX")
complete=no
cleanup() {
    if [ "$complete" = yes ]; then rm -rf -- "$work"
    else echo "Diagnostic files: $work" >&2
    fi
}
trap cleanup EXIT
if [ "${EMC2_PORTABLE_TEX:-0}" = 1 ]; then
    # Optional non-root toolchain for this project's Linux/x86-64 machine.
    test "$(uname -s)-$(uname -m)" = Linux-x86_64
    cd "$work"
    curl -fsSL --retry 2 -o tex.tar.xz \
        https://github.com/rstudio/tinytex-releases/releases/download/v2026.12.04/TinyTeX-1-linux-x86_64-v2026.12.04.tar.xz
    echo '13d4d59352f1a16c93bc982ac5c6d23f4b6b8f3c9b3f6399d7a75f28c0ead03f  tex.tar.xz' | sha256sum -c -
    tar -xJf tex.tar.xz
    export PATH="$work/.TinyTeX/bin/x86_64-linux:$PATH"
    tlmgr --repository https://ctan.math.illinois.edu/systems/texlive/tlnet install \
        newtx caption placeins xpatch xstring carlisle mweights fontaxes tex-gyre >tex-install.log 2>&1
fi
for tool in pdflatex bibtex pdfinfo pdffonts pdftotext pdfdetach; do
    command -v "$tool" >/dev/null || { echo "Missing build tool: $tool. See README.md." >&2; exit 1; }
done
cp "$package"/*.tex "$package"/references.bib "$package"/aaai2027.sty "$package"/aaai2027.bst "$work/"
cd "$work"
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1797465600}" FORCE_SOURCE_DATE=1
for job in paper review; do
    pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error "$job.tex" >"$job.pass1"
    bibtex "$job" >"$job.bibtex"
    pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error "$job.tex" >"$job.pass2"
    pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error "$job.tex" >"$job.pass3"
    if grep -q 'Label(s) may have changed' "$job.log"; then
        pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error "$job.tex" >"$job.pass4"
    fi
    if grep -E 'undefined (references|citations)|LaTeX Warning: (Reference|Citation)|multiply defined|Overfull \\[hv]box|Rerun to get|Label\(s\) may have changed' "$job.log" ||
       grep -E 'Warning--|error message' "$job.blg"; then
        echo "Resolve the TeX/BibTeX diagnostics above." >&2; exit 1
    fi
    pdfinfo -custom "$job.pdf" >"$job.info"
    pdfinfo -meta "$job.pdf" >>"$job.info"
    pdftotext -layout "$job.pdf" "$job.txt"
    pdfdetach -list "$job.pdf" | grep -qx '0 embedded files'
    pdffonts "$job.pdf" | awk 'NR>2 {count++; if ($(NF-4)!="yes" || /Type 3 /) bad=1} END {exit (!count || bad)}'
    pages=$(pdfinfo "$job.pdf" | awk '/^Pages:/ {print $2}')
    # Include tables or figures floated beyond the final paragraph.
    body=$(sed -nE 's/^\\newlabel\{(body-end|(fig|tab):[^}]+)\}\{\{[^}]*\}\{([0-9]+)\}.*/\3/p' "$job.aux" | sort -n | tail -1)
    test -n "$body"
    echo "$job: body through page $body, $pages PDF pages including references"
    if [ "$mode" = final ]; then
        if [ "$body" -gt 4 ] || grep -Eiq 'author slot|working copy|working draft|pending author|author confirmation' "$job.txt"; then
            echo "Final check permits up to four body pages and resolved author text." >&2; exit 1
        fi
    fi
done
if grep -Eiq 'Marcus|Lemes|mlemes|/home/|/mnt/|cpu-draft-specdec|@' review.txt review.info; then
    echo "Inspect the anonymous PDF for identifying text or metadata." >&2; exit 1
fi
out="$package/preview"
if [ "$mode" = final ]; then out="$package/final"; fi
mkdir -p "$out"
cp paper.pdf review.pdf "$out/"
complete=yes
echo "PDFs: $out/paper.pdf and $out/review.pdf"
