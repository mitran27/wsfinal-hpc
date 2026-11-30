#!/bin/bash
# Run ONCE on the login node (it has internet; compute nodes run offline): models that Phase 2 jobs need.
#   bash jobs/phase2_prep.sh
source "$(dirname "$0")/env.sh"
py -c "
from huggingface_hub import snapshot_download
p = snapshot_download('BAAI/bge-base-en-v1.5', allow_patterns=['*.json', '*.safetensors', '*.txt'])
print('bge-base-en-v1.5 ready:', p)
"
