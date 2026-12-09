#!/usr/bin/env bash
set -euo pipefail

destination="${1:-data}"
mkdir -p "$destination"
cd "$destination"

fetch() {
    local name="$1" checksum="$2" url="$3"
    if sha256sum --check --status <<< "$checksum  $name" 2>/dev/null; then
        return
    fi
    curl --fail --location --retry 3 "$url" -o "$name.part"
    sha256sum --check <<< "$checksum  $name.part"
    mv "$name.part" "$name"
}

fetch connectivity.parquet efeb23fb99098e9c390f6869969b2a121a2ee92c833cfc45ecb2c1d8e1af0347 \
    https://raw.githubusercontent.com/eonsystemspbc/fly-brain/72b04ce1436cd2a6d864bfac7d278e3a168a6d4a/data/2025_Connectivity_783.parquet
fetch column_assignment.csv.gz bdf4ce7f62cc63493d53eefad3816ff2dfd08b190e97b35a492e0e453df2f0f6 \
    https://storage.googleapis.com/flywire-data/codex/data/fafb/783/column_assignment.csv.gz
