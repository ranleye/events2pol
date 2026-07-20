import argparse
import glob
import os
import sys

import h5py
import numpy as np
import matplotlib.pyplot as plt

def convert_raw_to_h5():
    raise NotImplementedError

def main(args):
    raise NotImplementedError

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Converts event .raw file to .h5 and crops to desired resolution.")
    parser.add_argument('--output_dir', default='')
    args = parser.parse_args()
    main(args)