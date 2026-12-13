#!/usr/bin/env bash
# Build the AgentCore Runtime direct-code package for the Adhocracy test workers.
#
# Output: strands-py/build/agentcore/adhocracy-worker.zip (arm64, Python 3.13).
# Run from anywhere. Needs uv.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
out="$root/build/agentcore"
pkg="$out/package"

rm -rf "$out"
mkdir -p "$pkg" "$out/wheel"

# Build the SDK from this checkout so the runtime runs the code under test.
(cd "$root" && uv build --wheel --out-dir "$out/wheel")
wheel="$(ls "$out"/wheel/strands_agents-*.whl)"

uv pip install \
  --python-platform aarch64-manylinux2014 \
  --python-version 3.13 \
  --target "$pkg" \
  --only-binary=:all: \
  "${wheel}[a2a]"

cp "$here/worker_app.py" "$here/../run_scenarios.py" "$pkg/"
find "$pkg" -name __pycache__ -type d -prune -exec rm -rf {} +
find "$pkg" -type d -exec chmod 755 {} +
find "$pkg" -type f -exec chmod 644 {} +

(cd "$pkg" && zip -qr "$out/adhocracy-worker.zip" .)
ls -lh "$out/adhocracy-worker.zip"
