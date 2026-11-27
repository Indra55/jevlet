#!/usr/bin/env bash
# shellcheck shell=bash

bundle_model() {
    local checkpoint path name file model=$1
    checkpoint=$(realpath -e "${CHECKPOINT_DIR:-$repo/checkpoints/multilabel-banking}") ||
        fail 'Set CHECKPOINT_DIR to the directory containing your trained Jevlet checkpoint.'
    name=$(basename "$checkpoint")
    [[ $name =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || fail 'Invalid checkpoint directory name.'
    path=$model/checkpoints/$name
    install -d "$path" "$model/results"
    for file in model.safetensors jevlet.json data.json calibration.json encoder/config.json tokenizer/tokenizer_config.json; do
        [[ -s $checkpoint/$file ]] || fail "Incomplete checkpoint: missing $file in $checkpoint"
    done
    cp "$checkpoint/"{model.safetensors,jevlet.json,data.json,calibration.json} "$path/"
    # Copy encoder and tokenizer assets, resolving symlinks from artifact stores.
    cp -RL "$checkpoint/encoder" "$checkpoint/tokenizer" "$path/"
    (cd "$path" || exit; sha256sum model.safetensors > "$model/model.sha256")
    file=${JEVLET_RESULTS_FILE:-$repo/results/${name}_jevlet.json}
    if [[ -f $file ]]; then cp "$file" "$model/results/${name}_jevlet.json"; fi
}
