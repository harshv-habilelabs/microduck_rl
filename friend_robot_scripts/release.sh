#!/bin/sh
# Turn torque off on all 10 leg servos (the robot goes limp). HOLD THE ROBOT first.
cd "$(dirname "$0")"
printf "Hold the robot, then press Enter to release torque... "
read _
exec python3 -c "from st3215 import ST3215; b=ST3215('/dev/ttyS3'); [b.torque(i, False) for i in range(1, 11)]; print('Torque released on servos 1-10.')"
