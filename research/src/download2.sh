#!/bin/bash
set -u
cd "$(dirname "$0")/../../data/dl"
F=https://huggingface.co/datasets/google/fleurs/resolve/main/data
for L in en_us hi_in mr_in; do curl -sSL -C - -o fleurs/$L/train.tar.gz $F/$L/audio/train.tar.gz; done
echo FLEURS_TRAIN_DONE
curl -sSL -C - -o esc50.zip https://github.com/karoldvl/ESC-50/archive/master.zip && echo ESC_DONE
