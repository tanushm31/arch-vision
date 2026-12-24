#!/bin/sh
# One-time setup on top of the existing Try 4 Python environment. No room data.
set -eu
cd "$(dirname "$0")/.."
python=.venv-try4/bin/python
cache=.try4-models
revision=00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a
encoder=7764ea0f912e53c92e82eb78a2a1631e92725fc8
model="$cache/$revision"
url="https://huggingface.co/facebook/map-anything-apache/resolve/$revision"
mkdir -p "$model"

fetch_verified() {
    if [ ! -f "$2" ]; then
        curl --fail --location --retry 2 --continue-at - "$1" -o "$2.part"
        printf '%s  %s\n' "$3" "$2.part" | shasum -a 256 -c -
        mv "$2.part" "$2"
    else
        printf '%s  %s\n' "$3" "$2" | shasum -a 256 -c -
    fi
}

fetch_verified https://codeload.github.com/facebookresearch/map-anything/zip/b9e220cd778b8559e8a868a553bc6890e684ae94 \
    "$cache/mapanything.zip" 036a493a86ebeeace92845344a1ff5cfae05e6cb0367f604abb98b1501b145fa
fetch_verified "https://codeload.github.com/facebookresearch/dinov2/zip/$encoder" \
    "$cache/dinov2.zip" 04276715cddb29d45d05bff3a6fc132224dc27749b279ac98ad2ce4620e20d48
unzip -qo "$cache/dinov2.zip" -d "$cache"
uv pip install --python "$python" --target "$cache/align-runtime" --no-deps \
    "./$cache/mapanything.zip" uniception==0.1.7 hydra-core==1.3.8 omegaconf==2.3.0 \
    antlr4-python3-runtime==4.9.3 einops==0.8.2 jaxtyping==0.3.11 wadler-lindig==0.1.8 \
    natsort==8.4.0 orjson==3.13.0 plyfile==1.1.5 trimesh==5.2.6 termcolor==3.4.0
fetch_verified "$url/config.json" "$model/config.json" 65701d09d99ed37a21d295f0d138978b3d584ab3bccdbcb4a2853da212b676c5
fetch_verified "$url/model.safetensors" "$model/model.safetensors" fa06c0fdccefc5048e072c85935d5789b1e36b307f3859033c17f9dcb9fd5201
