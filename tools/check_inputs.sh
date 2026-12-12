#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    printf 'Usage: %s <annotations.json> <clip_features.pth>\n' "${0##*/}" >&2
    exit 2
fi

annotation_file=$1
feature_file=$2

for input_file in "$annotation_file" "$feature_file"; do
    if [[ ! -s "$input_file" ]]; then
        printf 'Missing or empty input file: %s\n' "$input_file" >&2
        exit 1
    fi
done

if command -v jq >/dev/null 2>&1 && ! jq -e 'type == "object"' "$annotation_file" >/dev/null; then
    printf 'Expected video-keyed JSON annotations: %s\n' "$annotation_file" >&2
    exit 1
fi

printf 'Annotations: %s\nCLIP features: %s\n' "$annotation_file" "$feature_file"
