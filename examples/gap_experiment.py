from measure_line_spacing import MeasurementSession
import threading
import serial
import csv
import time
import numpy as np
import datetime

SWEEP_LIMITS = [0,400]
SWEEP_STEP = 1


# Setup
ser = serial.Serial('COM6',115200,timeout=200)
ser.write(b"0\n")
session = MeasurementSession(magnification=220,exposure=400,threshold=128)
threading.Thread(target=session._run, daemon=True).start()
time.sleep(10)  # wait for camera
readings = session.measure()  # list[MeasurementReading]
print(readings)
trial = 0
targets = np.arange(SWEEP_LIMITS[0], SWEEP_LIMITS[1] + SWEEP_STEP, SWEEP_STEP)
targets = np.concatenate([targets, targets[::-1]])
print(targets)
with open(f'gap_experiment_{datetime.datetime.now().strftime("%m_%d_%Y_%H_%M")}.csv', 'w', newline='\n') as csvfile:
    writer = csv.writer(csvfile,
                        delimiter=',',
                        quotechar='|',
                        quoting=csv.QUOTE_MINIMAL)
    writer.writerow(['Trial', 'Target (um)', 'Measured (um)', 'Raw (px)'])
    for target in targets:
        command = f"{target}\n"
        ser.write(command.encode())
        time.sleep(2)
        readings = session.measure()  # list[MeasurementReading]
        time.sleep(1)
        print(readings)
        writer.writerow([trial, target, readings[0].width_um, readings[0].width_px])
        trial = trial + 1


session.stop()
ser.close()
exit()
