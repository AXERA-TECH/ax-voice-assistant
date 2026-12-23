#!/usr/bin/env bash
# Build a clean release archive in dist/ax-voice-assistant-<VERSION>.tar.gz.
set -euo pipefail
cd "$(dirname "$0")/.."

VERSION="$(tr -d '[:space:]' < VERSION)"
if [ -z "$VERSION" ]; then
  echo "ERROR: VERSION file is empty" >&2
  exit 1
fi

PKG_NAME="ax-voice-assistant-${VERSION}"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

DEST="${STAGE}/${PKG_NAME}"
mkdir -p "$DEST"

for f in VERSION LICENSE THIRD_PARTY_NOTICES.md README.md CHANGELOG.md pyproject.toml requirements.txt; do
  cp "$f" "$DEST/$f"
done

mkdir -p "$DEST/app" "$DEST/web" "$DEST/voices" "$DEST/deploy" "$DEST/scripts"
cp app/*.py "$DEST/app/"
cp web/index.html web/app.js web/pcm-worklet.js web/style.css "$DEST/web/"
cp voices/voices.json voices/zh_female.wav voices/zh_male.wav "$DEST/voices/"
cp deploy/*.service deploy/install-board.sh "$DEST/deploy/"
chmod +x "$DEST/deploy/install-board.sh"
cp scripts/test_e2e_board.py scripts/stress_100turns_board.py "$DEST/scripts/"

mkdir -p dist
ARCHIVE="dist/${PKG_NAME}.tar.gz"
tar -czf "$ARCHIVE" -C "$STAGE" "$PKG_NAME"
echo "Built ${ARCHIVE} ($(du -h "$ARCHIVE" | awk '{print $1}'))"
