from bsl_universal import instruments

import time
import numpy as np
import logging
# print(list_devices())
# logging.basicConfig(level=logging.DEBUG)

instruments.init_logger("INFO")
stage = instruments.BSC203_HDR50()

# # 7/13: Stage angle = 0 corresponds to AoP = 128.34 deg
#          Stage angle = 51.66 --> 179.95 deg
# # 7/17: Zero angle: 51.33 deg

stage.set_angle(51.33)
time.sleep(50)
stage.set_angle(231.33)

time.sleep(5)


# Get AoP


# angles = np.arange(0,20,4.5)

# for deg in angles:
#     stage.set_angle(int(deg))
#     time.sleep(1)

# import serial
# for p in serial.tools.list_ports.comports():
#     print(f"{p.device}, {p.manufacturer}, {p.product}, {p.vid}, {p.pid}, {p.serial_number}, {p.location}")

