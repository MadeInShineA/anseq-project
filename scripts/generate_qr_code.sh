#!/usr/bin/env bash
# Generates the QR codes shown in the slide deck (run by Quarto as a pre-render step).
set -euo pipefail

out_dir="site/assets/presentation"
mkdir -p "$out_dir"

qrencode -t svg -m 1 -o "$out_dir/slide_qr_code.svg" \
    "https://olivier.amacker.dev/anseq-project/site/presentations/presentation.html"
qrencode -t svg -m 1 -o "$out_dir/notebook_qr_code.svg" \
    "https://olivier.amacker.dev/anseq-project/site/notebooks/notebook.html"
qrencode -t svg -m 1 -o "$out_dir/github_qr_code.svg" \
    "https://github.com/MadeInShineA/anseq-project"
