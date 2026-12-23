#!/bin/bash
# fetch-ipv4.sh KEY...: IPv4, resumable download of pinned entries. A file gets its final name only after its
# pinned sha256 matches; download-models.sh then checks everything again. Any failure exits non-zero.
set -euo pipefail
cd "$(dirname "$0")/../.."
for k in "$@"; do
  entry=$(grep -E "^  \"$k\|" scripts/download-models.sh | tr -d '"' | sed 's/^ *//') || { echo "ERROR: no entry '$k'" >&2; exit 1; }
  IFS='|' read -r _ repo rev dir files <<< "$entry"
  for s in $files; do
    f=${s%%:*}; sha=${s#*:}; d="models/$dir/$f"
    [[ $sha =~ ^[0-9a-f]{64}$ ]] || { echo "ERROR: no pinned sha256 for $f" >&2; exit 1; }
    [ -f "$d" ] && continue   # download-models.sh checks it below
    mkdir -p "$(dirname "$d")"
    ok=0
    for _ in 1 2 3 4 5 6 7 8; do
      if curl -4 -fsSL -C - --speed-limit 20000 --speed-time 60 -o "$d.part" "https://huggingface.co/$repo/resolve/$rev/$f"; then ok=1; break; fi
      sleep 10
    done
    [ "$ok" = 1 ] || { echo "ERROR: download failed: $f (rerun to resume)" >&2; exit 1; }
    echo "$sha  $d.part" | sha256sum -c --quiet - || { rm -f "$d.part"; echo "ERROR: sha256 mismatch, deleted: $f" >&2; exit 1; }
    mv "$d.part" "$d"
  done
  bash scripts/download-models.sh "$k" 2>&1 | tail -5
done
