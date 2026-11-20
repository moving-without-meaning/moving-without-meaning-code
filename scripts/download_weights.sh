#!/usr/bin/env bash
# Download the five judge models from the GitHub release into weights/.
set -euo pipefail
URL=https://github.com/moving-without-meaning/moving-without-meaning-code/releases/download/v1.0
mkdir -p weights
for k in 1 2 3 4 5; do
  curl -L --fail -o weights/judge-s$k.pt "$URL/judge-s$k.pt"
done
(cd weights && sha256sum -c SHA256SUMS)
