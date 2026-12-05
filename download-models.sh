#!/usr/bin/env bash
set -euo pipefail

model_dir=${1:-${QWEN_MODEL_DIR:-./models}}
mkdir -p "$model_dir"
cd "$model_dir"

download() {
    local url=$1 sha=$2 bytes=$3
    local file=${url##*/}
    local partial="$file.part"

    if [[ -f "$file" ]]; then
        printf '%s  %s\n' "$sha" "$file" | sha256sum --check
        return
    fi
    if [[ ! -f "$partial" || "$(wc -c < "$partial")" -ne "$bytes" ]]; then
        curl --fail --location --retry 3 --retry-all-errors \
            --continue-at - --output "$partial" "$url"
    fi
    printf '%s  %s\n' "$sha" "$partial" | sha256sum --check
    mv -- "$partial" "$file"
}

target=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/Q8_0
draft=https://huggingface.co/dzannotti/Qwen4-35B-A3B-DFlash2-GGUF/resolve/cfeef2476d79442f79b58afd85beabdc940724e8
download "$target/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf" \
    f39d36937454185d1b29cd90efba3a00ab83ff99e21dccd63df153948a8909f8 38232743776
download "$target/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf" \
    537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e 21760487616
download "$draft/Qwen4-35B-A3B-DFlash2-Q8_0.gguf" \
    7a6e254e55add62e4b346d1ba40b6c87f0fdeafe2183fe22cfa4b929e36f81a9 431124128
