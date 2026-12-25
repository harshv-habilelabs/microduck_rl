#!/usr/bin/env python3
"""Live MPU-6050 readout on Radxa Zero 3W (header pin 3 = SDA, pin 5 = SCL).

  sudo apt install python3-smbus2
  sudo python3 imu_live.py            # default bus 3, address 0x68
Keep the IMU still for the first 2 seconds (gyro calibration). Ctrl+C quits.
"""
import argparse
import math
import time

PWR_MGMT_1, CONFIG, GYRO_CONFIG, ACCEL_CONFIG = 0x6B, 0x1A, 0x1B, 0x1C
ACCEL_XOUT_H, WHO_AM_I = 0x3B, 0x75


def s16(hi, lo):
    v = (hi << 8) | lo
    return v - 65536 if v & 0x8000 else v


def read_imu(bus, addr):
    """Return accel (g) and gyro (deg/s)."""
    d = bus.read_i2c_block_data(addr, ACCEL_XOUT_H, 14)
    acc = [s16(d[i], d[i + 1]) / 16384.0 for i in (0, 2, 4)]
    gyr = [s16(d[i], d[i + 1]) / 131.0 for i in (8, 10, 12)]
    return acc, gyr


def accel_angles(acc):
    ax, ay, az = acc
    roll = math.degrees(math.atan2(ay, az))
    pitch = math.degrees(math.atan2(-ax, math.hypot(ay, az)))
    return roll, pitch


def main():
    from smbus2 import SMBus

    ap = argparse.ArgumentParser()
    ap.add_argument("--bus", type=int, default=3)
    ap.add_argument("--addr", type=lambda x: int(x, 0), default=0x68)
    args = ap.parse_args()

    with SMBus(args.bus) as bus:
        print(f"WHO_AM_I = 0x{bus.read_byte_data(args.addr, WHO_AM_I):02x}")
        bus.write_byte_data(args.addr, PWR_MGMT_1, 0x01)    # wake, gyro clock
        time.sleep(0.1)
        bus.write_byte_data(args.addr, CONFIG, 0x03)        # ~44 Hz low-pass
        bus.write_byte_data(args.addr, GYRO_CONFIG, 0x00)   # +/-250 deg/s
        bus.write_byte_data(args.addr, ACCEL_CONFIG, 0x00)  # +/-2 g
        time.sleep(0.1)

        print("Calibrating gyro, keep still...")
        bias = [0.0, 0.0, 0.0]
        for _ in range(400):
            _, g = read_imu(bus, args.addr)
            bias = [b + v / 400 for b, v in zip(bias, g)]
            time.sleep(0.005)

        roll, pitch = accel_angles(read_imu(bus, args.addr)[0])
        yaw = 0.0
        last = shown = time.monotonic()
        print("Move the IMU. Ctrl+C to quit.")
        try:
            while True:
                acc, g = read_imu(bus, args.addr)
                gx, gy, gz = (v - b for v, b in zip(g, bias))
                now = time.monotonic()
                dt, last = now - last, now
                ar, ap_ = accel_angles(acc)
                k = 0.5 / (0.5 + dt)   # complementary filter, 0.5 s time constant
                # wrap the error so roll does not jump at +/-180
                pred = roll + gx * dt
                roll = (pred + (1 - k) * ((ar - pred + 180) % 360 - 180) + 180) % 360 - 180
                pitch = k * (pitch + gy * dt) + (1 - k) * ap_
                yaw += gz * dt
                if now - shown >= 0.05:
                    shown = now
                    print(f"\rroll {roll:+7.1f}  pitch {pitch:+7.1f}  yaw {yaw:+8.1f} | "
                          f"acc {acc[0]:+.2f} {acc[1]:+.2f} {acc[2]:+.2f} g | "
                          f"gyro {gx:+6.1f} {gy:+6.1f} {gz:+6.1f}   ", end="", flush=True)
                time.sleep(0.005)
        except KeyboardInterrupt:
            print()


if __name__ == "__main__":
    main()
