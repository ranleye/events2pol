from bsl_universal import instruments

import time
import numpy as np
import logging

MOTOR_STAGE_RATIO=66
MOTOR_FREV_STEP=409600
# print(list_devices())
# logging.basicConfig(level=logging.DEBUG)

instruments.init_logger("INFO")
stage = instruments.BSC203_HDR50()

# # 7/13: Stage angle = 0 corresponds to AoP = 128.34 deg
#          Stage angle = 51.66 --> 179.95 deg
# # 7/17: Zero angle: 51.33 deg

# 8/18: 51.3 deg --> AOP = 0.17 deg
# 8/18: 50.85 deg --> AOP = 179.68 deg
# True zero angle ~ 51.15 deg

# 10/08: 126.9 --> AOP = 0.49 deg
# 10/08: 126.45 --> AOP = 0.06 deg
# True zero --> 126.40 deg


stage.set_angle(126.8)
position = stage.status['position']
converted_position = (position * 360) / (MOTOR_STAGE_RATIO * MOTOR_FREV_STEP)
print(f"True position (deg): {converted_position}")
time.sleep(50)




