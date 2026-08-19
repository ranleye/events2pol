from metavision_core.event_io.raw_reader import initiate_device
from metavision_core.event_io import EventsIterator
from metavision_sdk_core import PeriodicFrameGenerationAlgorithm, ColorPalette
from metavision_sdk_ui import EventLoop, BaseWindow, MTWindow, UIAction, UIKeyEvent
from bsl_universal import instruments
from metavision_sdk_stream import RAWEvt2EventFileWriter


import time
import threading
import logging
import argparse
import os
import statistics
import numpy as np
import matplotlib.pyplot as plt

def main(args):
    
    raise NotImplementedError

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Reports bias config metrics given an event file.',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        '-i', '--input', required=True,
                        help="Event file (.raw) to inspect. File should be generated from bias sweep.")
    parser.add_argument(
        '-o', '--output_dir', required=True,
                        help="Output directory for results.")
    parser.add_argument(
        '--delta_t', type=int, default=1_000_000,
                        help='EventsIterator slice size in microseconds (default: 1s).')

    args = parser.parse_args()
    main(args)