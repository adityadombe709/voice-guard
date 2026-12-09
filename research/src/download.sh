#!/bin/bash
# Downloads all corpora used in the paper's experiments.
set -u
cd "$(dirname "$0")/../../data/dl"
F=https://huggingface.co/datasets/google/fleurs/resolve/main/data
for L in en_us hi_in mr_in; do
  mkdir -p fleurs/$L
  for S in train dev test; do
    curl -sSL -C - -o fleurs/$L/$S.tsv $F/$L/$S.tsv
  done
  for S in dev test; do
    curl -sSL -C - -o fleurs/$L/$S.tar.gz $F/$L/audio/$S.tar.gz
  done
done
echo FLEURS_DONE
curl -sSL -C - -o test-clean.tar.gz https://www.openslr.org/resources/12/test-clean.tar.gz && echo LIBRI_DONE
curl -sSL -C - -o LA.zip https://datashare.ed.ac.uk/bitstream/handle/10283/3336/LA.zip && echo LA_DONE
curl -sSL -C - -o itw.zip "https://owncloud.fraunhofer.de/index.php/s/JZgXh0JEAF0elxa/download" && echo ITW_DONE
