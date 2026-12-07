#!/usr/bin/env bash
# Generates the QR code linking to the slide deck (run by Quarto as a pre-render step).
set -euo pipefail

url="https://olivier.amacker.dev/anseq-project/site/presentations/presentation.html"
out="site/assets/presentation/slide_qr_code.svg"

mkdir -p "$(dirname "$out")"
qrencode -t svg -m 1 -o "$out" "$url"
