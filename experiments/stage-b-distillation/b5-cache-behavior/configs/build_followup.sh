#!/usr/bin/env bash
# Run at repository root. Keep binaries and compiler scratch space off the system disk.
set -euo pipefail
C=$(dirname "$0")
L=third_party/llama.cpp
R=$(realpath "$1")
export TMPDIR="$R"
shift
if (( $# == 0 )); then set -- live_sweep draft_probe specialist_probe; fi
for dest in "$@"; do
    flags=()
    name=$dest
    if [[ "$dest" == specialist_probe ]]; then flags=(-DSPECIALISTS); name=draft_probe; fi
    g++ "${flags[@]}" -std=c++17 -Wall -Wextra -Werror -O2 -I"$L/src" -I"$L/include" -I"$L/ggml/include" -I"$L/vendor" "$C/$name.cpp" -L"$L/build/bin" -Wl,-rpath,"$PWD/$L/build/bin" -lllama -lggml -lggml-base -o "$R/$dest"
done
