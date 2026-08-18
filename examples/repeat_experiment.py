from measure_line_spacing import MeasurementSession
from dino_helpers import wait_for_move_complete, wait_for_frames, get_unique_filename
import serial
import csv
import time
import numpy as np
from rich.progress import Progress

SWEEP_LIMITS = [0,400]
FILE_NAME = 'repeat_waves'  # Without Extension
OUTPUT_DIR = 'raw_data/repeat'
INTERVAL_SIZE = 10  # 10μm intervals
REPEAT_NO = 20 # 20 Sweeps

name = get_unique_filename(FILE_NAME, subdir='repeat')

# Setup
ser = serial.Serial('COM4',115200,timeout=10)
ser.write(b"0\n")
wait_for_move_complete(ser)  # consume the ack for the homing move
session = MeasurementSession(magnification=220,exposure=400,threshold=128,record_path=f"{OUTPUT_DIR}/{name}.mp4")
session.start()
time.sleep(10)  # wait for camera
readings = session.measure()  # list[MeasurementReading]
print(readings)

# Generate targets
targets = []
temp = np.arange(SWEEP_LIMITS[0], SWEEP_LIMITS[1] + INTERVAL_SIZE, INTERVAL_SIZE)
sweep = np.append(temp,temp[::-1])
targets = np.append(targets,sweep)

print(targets)

task1 = None
trial = 0
repeat = 0
progress = Progress()
progress.start()
task1 = progress.add_task("[cyan]Experiment Progress", total=len(targets)*REPEAT_NO)
with open(f'{OUTPUT_DIR}/{name}.csv', 'w', newline='\n') as csvfile:
    writer = csv.writer(csvfile,
                        delimiter=',',
                        quotechar='|',
                        quoting=csv.QUOTE_MINIMAL)
    writer.writerow(['Trial', 'Target (um)', 'Measured (um)', 'Raw (px)', 'Device (um)', 'Repeat No.'])
    for repeat in range(REPEAT_NO):
        for target in targets:
            progress.update(task1, advance=1)
            ser.write(f"{target}\n".encode())
            device_um = wait_for_move_complete(ser)
            if device_um is None:
                print(f"WARNING: no move-complete ack for target={target} (trial {trial})")
            session.reset()
            readings = wait_for_frames(session, trial=trial)  # list[MeasurementReading]
            print(device_um, readings)
            if readings:
                writer.writerow([trial, target, readings[0].width_um, readings[0].width_px, device_um, repeat])
            else:
                print(f"WARNING: no camera reading for target={target} (trial {trial})")
                writer.writerow([trial, target, '', '', device_um, repeat])
            trial = trial + 1
progress.stop()


session.stop()
ser.close()
exit()
