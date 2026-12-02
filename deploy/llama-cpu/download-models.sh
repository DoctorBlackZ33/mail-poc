#!/bin/sh
set -eu

cd "$(dirname "$0")"
models_dir=${LLAMA_MODELS_DIR:-./models}
mkdir -p -- "$models_dir"
cd -- "$models_dir"

download() {
    repo=$1 revision=$2 file=$3 sha=$4
    if [ -f "$file" ]; then
        printf 'Already present: %s\n' "$file"
        return
    fi
    printf 'Downloading %s\n' "$file"
    curl --fail --location --retry 2 --connect-timeout 15 \
        --output "$file.part" "https://huggingface.co/$repo/resolve/$revision/$file?download=true"
    printf '%s  %s\n' "$sha" "$file.part" | sha256sum --check
    mv -- "$file.part" "$file"
}

download Qwen/Qwen3-Embedding-0.6B-GGUF 370f27d7550e0def9b39c1f16d3fbaa13aa67728 \
    Qwen3-Embedding-0.6B-Q8_0.gguf 06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439
download ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF a02f48bb4f057028298c21fa033da2b30d7742d5 \
    qwen3-reranker-0.6b-q8_0.gguf 22c9979ce4fbcdc5acdc310c6641c32797eff1aa980b8f7a2db8a8ea23429a48
download unsloth/gemma-4-E4B-it-GGUF bfc15c382204943c3a8fff0c750b94ae2364d7a3 \
    gemma-4-E4B-it-UD-Q8_K_XL.gguf 21a5e0f214eb1055bc34602e62fe46254756ee3f3698abab6fe0607203359dff
