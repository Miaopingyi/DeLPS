#!/usr/bin/env bash
set -euo pipefail
for context in csc shared; do
    flags=()
    if [[ "$context" == shared ]]; then flags+=(--shared); fi
    for dataset in CHMNIST COVID_19 DermaMNIST KneeXray Kvasir LungColon OCTMNIST RETINA; do
        python -m delps.run --mode base --source "$dataset" "${flags[@]}" "$@"
    done
    for mode in modality site; do
        python -m delps.run --mode "$mode" "${flags[@]}" "$@"
    done
done
