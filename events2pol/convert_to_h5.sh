#!/usr/bin/env bash

# Puts metavision_file_to_hdf5 (and friends) on PATH -- same env setup required interactively
# before running record_sweep.py.
source "/Users/studio-05/Documents/Events to Polarization/openeb-5.3.0/build/utils/scripts/setup_env.sh"

input_dir="/Users/studio-05/Documents/Events to Polarization/evk_raw"

for file in "$input_dir"/*.raw; do
    if [ -f "$file" ]; then
        metavision_file_to_hdf5 -i "$file"
    fi
done