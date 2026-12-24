#!/bin/bash
# Compile notes/*.tex to PDF. Needs only pdflatex (no CUDA or python).
# 'make tex' does the same on a machine that can build pirate.
#
# Usage: notes/build_tex.sh [file.tex ...]     (default: all of notes/*.tex)

set -e
cd "$(dirname "$0")"
[ $# -gt 0 ] || set -- *.tex

# Three passes settle cross-references and the table of contents.
for f in "$@"; do
    f=$(basename "$f")
    [ -f "$f" ] || { echo "no such file: notes/$f" >&2; exit 1; }
    echo "pdflatex $f"
    for pass in 1 2 3; do
        pdflatex -interaction=nonstopmode -halt-on-error "$f" >/dev/null ||
            { echo "pdflatex failed, see notes/${f%.tex}.log" >&2; tail -n 20 "${f%.tex}.log" >&2; exit 1; }
    done
done
