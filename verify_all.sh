#!/usr/bin/env bash
# Check the Paper 4 data, the numbers quoted in the note, and the manifest.
# Run from anywhere:
#   bash verify_all.sh
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"

echo "=== 1. Quoted numbers, data files, and short exact checks ==="
python3 verify/check_results.py data

echo
echo "=== 2. SHA-256 manifest ==="
sha256sum -c MANIFEST.sha256

echo
echo "ALL CHECKS PASSED."
