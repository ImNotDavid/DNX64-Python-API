from measure_line_spacing import MeasurementSession
from dino_helpers import wait_for_settled
import serial
import csv
import time
import numpy as np
import os
from rich.progress import Progress

SWEEP_LIMITS = [0,400]
FILE_NAME = 'interval_waves'  # Without Extension
INTERVAL_LIST = [1,5,10,20,40,50]



def get_unique_filename(filename):
    index = 0
    while os.path.exists(f'raw_data/{filename}.csv'):
        filename=f'{filename}_{index}'
        index = index+1
    return filename

name = get_unique_filename(FILE_NAME)

# Setup
ser = serial.Serial('COM6',115200,timeout=200)
ser.write(b"0\n")
session = MeasurementSession(magnification=220,exposure=400,threshold=128,record_path=f"raw_data/{name}.mp4")
session.start()
time.sleep(10)  # wait for camera
readings = session.measure()  # list[MeasurementReading]
print(readings)

# Generate targets
targets = []
intervals = []
for interval in INTERVAL_LIST:
    temp = np.arange(SWEEP_LIMITS[0], SWEEP_LIMITS[1] + interval, interval)
    sweep = np.append(temp,temp[::-1])
    targets = np.append(targets,sweep)
    intervals = np.append(intervals,[interval]*len(sweep))

print(targets)

task1 = None
trial = 0
progress = Progress()
progress.start()
task1 = progress.add_task("[cyan]Experiment Progress", total=len(targets))
with open(f'raw_data/{name}.csv', 'w', newline='\n') as csvfile:
    writer = csv.writer(csvfile,
                        delimiter=',',
                        quotechar='|',
                        quoting=csv.QUOTE_MINIMAL)
    writer.writerow(['Trial', 'Target (um)', 'Measured (um)', 'Raw (px)','Movement Increment'])
    for target in targets:
        interval = intervals[trial]
        command = f"{target}\n"
        ser.write(command.encode())
        readings = wait_for_settled(session)  # list[MeasurementReading]
        print(readings)
        if readings:
            writer.writerow([trial, target, readings[0].width_um, readings[0].width_px, interval])
        else:
            print(f"WARNING: no stable reading for target={target} (trial {trial})")
            writer.writerow([trial, target, '', '',interval])
        trial = trial + 1
        progress.update(task1, advance=1)
progress.stop()


session.stop()
ser.close()
exit()
