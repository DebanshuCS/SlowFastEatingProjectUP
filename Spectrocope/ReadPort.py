import serial
import time
from time import gmtime, strftime
import _thread as thread


fileToWrite = '../Test/spectro_'+strftime("%Y_%m_%d %H_%M_%S", gmtime())+'.csv'
ser=None
text1=None
text2=None

gotFromSniffer= False
gotFromThing = False

def writeToFile(filename,data,append):
    file = open(filename,append)
    file.write(data)
    print('opened/written')
    file.close()

def process(line,delim=',',numberOfCols=1):
    lsp = line.split(delim)
    if len(lsp)!=numberOfCols:
        print('not the right number of columns read')
    else:
        try:
            thread.start_new_thread(writeToFile, (fileToWrite,line+'\n', "a"))
        except:
            print( "could not write")


def openSniffer(port,baudrate=115200):
    global startTime,lastSniffTime, lastSniffX, lastSniffY, lastSniffZ
    bf = []
    ser = serial.Serial(port)
    ser.baudrate = baudrate
    print(ser)
    #with serial.Serial(port, baudrate, timeout=10) as ser:
    while True:
        line = ser.readline()
        print(line)
        process(str(line),numberOfCols=19)

def main():
    thread.start_new_thread(openSniffer, ('COM4',9600))

if __name__ == "__main__":
    main()
    while 1:
        try:
            time.sleep(5)
            pass
        except:
            print("couldnt delay")


