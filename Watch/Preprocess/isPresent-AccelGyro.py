import os
import Watch.Config as cfg

for participants in cfg.Participants:
    path = cfg.BASE + participants.replace('P','') + os.path.sep + 'Normal Eating' + os.path.sep + 'watch' + os.path.sep + 'accel-gyro3.csv'
    if os.path.isfile(path):
        print(participants,'Normal file exists -- size is', os.path.getsize(path))
    else:
        print(participants, 'Normal file DOES NOT EXIST')

    path = cfg.BASE + participants.replace('P','') + os.path.sep + 'Fast Eating' + os.path.sep + 'watch' + os.path.sep + 'accel-gyro3.csv'
    if os.path.isfile(path):
        print(participants,'Fast file exists', os.path.getsize(path) )
    else:
        print(participants, 'Fast file DOES NOT EXIST')
