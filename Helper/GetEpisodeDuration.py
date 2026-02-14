import os
import SETTINGS
import csv
import Watch.Config as cfg



def time2sec(timeStr):
    timeStr = timeStr.replace('[', '')
    timeStr = timeStr.replace(']', '')
    splitted = timeStr.split(':')
    return (int(splitted[0]) * 3600 + int(splitted[1]) * 60 + int(splitted[2]))


if __name__ == '__main__':
    # if len(sys.argv) < 2:
    #     print('Usage: ./test.py filename1.csv')
    #     exit(1)
    #
    # # storage the labels and chewtimes from rawlabels
    #
    for participant in cfg.Participants:
        for type in ['Fast','Normal']:
            print(participant,type,)
            with open(SETTINGS.BASE_FOLDER+'/'+participant.replace('P','Participant')+'/'+type+' Eating/'+participant+'-'+type+'.csv', 'r') as f:
                #print('reading the file')
                csvfile = list(csv.reader(f))
                start = ''
                end = ''
                for index, row in enumerate(csvfile):
                    if row[4] == '8' or row[4] =='80':
                        start=row[0]
                    if row[4] == '9' or row[4] == '90':
                        end = row[0]
                        break
                try:
                    print('start:',time2sec(start),'\tend:',time2sec(end),'\tDuration:',time2sec(end)-time2sec(start))
                except:
                    print('BAD')
                #print(csvfile,time2sec(start),time2sec(end))
                # process(csvfile[index + 1:], '_snack')


