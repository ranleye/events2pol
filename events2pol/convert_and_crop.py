import argparse
import glob
import os
import sys
import os
from pathlib import Path
from tqdm import tqdm
from metavision_core.event_io import EventsIterator

import h5py
import numpy as np
import matplotlib.pyplot as plt

def convert_raw_to_h5():
    raise NotImplementedError

def main(args):
    # Check that input dir exists and contains at least one file
    input_dir = Path(args.input_dir)
    if not(input_dir.is_dir() and any(input_dir.iterdir())):
        raise TypeError(f'Input directory {args.input_dir} is either empty or does not exist.')
    
    # Iterate over files in input dir
    for file_path in input_dir.iterdir():
        file_name = file_path.stem
        out_path = Path(args.output_dir) / Path(file_name + '_converted.csv')

        # May want to specify delta_t if we feel it's necessary
        events_it = EventsIterator(input_path=file_path)


    raise NotImplementedError

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Converts event .raw file to .h5 and crops to desired resolution.")
    parser.add_argument('-i', '--input-dir', default=None)
    parser.add_argument('-o', '--output_dir', default='')
    args = parser.parse_args()
    main(args)