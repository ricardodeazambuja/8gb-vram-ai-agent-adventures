#!/bin/bash
# fetch-ipv4.sh KEY...: IPv4, resumable download of pinned entries; download-models.sh then checks sha256
cd "$(dirname "$0")/../.." || exit 1
for k in "$@"; do
  IFS='|' read -r _ repo rev dir files < <(grep -E "^  \"$k\|" scripts/download-models.sh | tr -d '"' | sed 's/^ *//')
  mkdir -p "models/$dir"
  for s in $files; do f=${s%%:*}; d="models/$dir/$f"; [ -f "$d" ] && continue
    for _ in 1 2 3 4 5 6 7 8; do
      curl -4 -fsSL -C - --speed-limit 20000 --speed-time 60 -o "$d.part" "https://huggingface.co/$repo/resolve/$rev/$f" && { mv "$d.part" "$d"; break; }; sleep 10
    done
  done
  bash scripts/download-models.sh "$k" 2>&1 | tail -5
done
