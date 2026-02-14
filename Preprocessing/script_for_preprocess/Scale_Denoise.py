import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.isotonic import IsotonicRegression
'''
Usage : 
Write("/Users/auracle/Desktop/YiyangLu/script/cook_rawScaleData/clipped_src","/Users/auracle/Desktop/YiyangLu/script/cook_rawScaleData/denoised_data")
test("/Users/auracle/Desktop/YiyangLu/script/cook_rawScaleData/clipped_src/3_snack_output.csv",2)
'''
error = 4

def getFiles(path):
    '''
    Used to open all files from the specified path
    @Input:String
        path
    @Output: {filename,file} list
        csvFiles
    '''
    csvFiles = []
    for f in os.listdir(path):
        if(os.path.isfile(path+'/'+f) and f.endswith('.csv')):
            file =path+'/'+f
            csvFiles.append((f,file))
    # for csvFile in CsvFiles:
    #     print(csvFile)
    return csvFiles


def plot(Times,A,Anew,csvfilename,subject):
    '''
    Used to plot the image of [Times,A] and [Times,Anew]
    @Input:
        Time:
            time coordinates
        A:
            data coordinatas
        Anew:
            data coordinates
        csvfile,subject: used to name the plot
    @Output:
    '''
    fig = plt.figure(dpi=128,figsize=(10,6))
    #plot the data of raw and modified version
    plt.plot(Times, A, c='red', alpha=0.5)
    plt.plot(Times, Anew, c='blue', alpha=0.5)

    plt.title('Experiment about eating of Subject '+subject+'('+csvfilename+')', fontsize=24)
    plt.xlabel('Time(second)', fontsize=16)
    plt.ylabel('Mass(kg)', fontsize=16)
    plt.tick_params(axis='both', which='major', labelsize=16)
    plt.show()


def getCsv(csvfile,start=1,end=-1):
    Times, A, B, C = [], [], [], []
    with open(csvfile[1],'r') as f:
        if(start!=1):
            for i in range(start-1):
                next(csv.reader(f))
        if(end==-1):
            for row in csv.reader(f):
                Times.append(float(row[0]))
                A.append(float(row[1]))
                B.append(float(row[2]))
                C.append(float(row[3]))
        else:
            for row in csv.reader(f):
                end-=1
                Times.append(float(row[0]))
                A.append(float(row[1]))
                B.append(float(row[2]))
                C.append(float(row[3]))
                if(end==start-1): break
    return Times,A,B,C


def getCsvDenoiser(csvfile, start=1, end=-1):
    '''
    @Input:
        csvfile : Csvreader
        start : int, default = -1(means the start of Csvfile)
        end : int, default = -1(means the end of Csvfile)
    @Output:
        (Times,Around,Bround,Cround): list[int,int,int,int]
            means the time , the scale data of food A, the scale data of food B, the scale data of food C
    '''
    Times, A, B, C = [], [], [], []
    n = 0
    Astart,Bstart,Cstart,Ares,Bres,Cres=0,0,0,0,0,0
    with open(csvfile[1], 'r') as f:
        if(start!=1):
            for i in range(start-1):
                next(csv.reader(f))
        if(end==-1):
            for row in csv.reader(f):
                Times.append(float(row[0]))
                if(n==0):
                    Astart= float(row[1])
                    Bstart= float(row[2])
                    Cstart= float(row[3])
                    A.append(float(row[1]))
                    B.append(float(row[2]))
                    C.append(float(row[3]))
                else:
                    if (0<= float(row[1]) <=Astart):
                        Ares = float(row[1])
                    if (0<= float(row[2]) <=Bstart):
                        Bres = float(row[2])
                    if (0<= float(row[3]) <=Cstart):
                        Cres = float(row[3])
                    A.append(Ares)
                    B.append(Bres)
                    C.append(Cres)
                n+=1
        else:
            for row in csv.reader(f):
                end-=1
                Times.append(float(row[0]))
                if(n==0):
                    Astart= float(row[1])
                    Bstart= float(row[2])
                    Cstart= float(row[3])
                    A.append(float(row[1]))
                    B.append(float(row[2]))
                    C.append(float(row[3]))
                else:
                    if (0<= float(row[1]) <=Astart):
                        Ares = float(row[1])
                    if (0<= float(row[2]) <=Bstart):
                        Bres = float(row[2])
                    if (0<= float(row[3]) <=Cstart):
                        Cres = float(row[3])
                    A.append(Ares)
                    B.append(Bres)
                    C.append(Cres)
                n+=1
                if(end==start-1): break
    A= removeBigchanges(A)
    B= removeBigchanges(B)
    C= removeBigchanges(C)
    A =IsotonicRegression(increasing=False).fit_transform(Times,A)
    B =IsotonicRegression(increasing=False).fit_transform(Times,B)
    C =IsotonicRegression(increasing=False).fit_transform(Times,C)

    Around = [round(e,1) for e in A]
    Bround = [round(e,1) for e in B]
    Cround = [round(e,1) for e in C]
    # return (Times,A,B,C)
    return(Times,Around,Bround,Cround)

'''
@Input:list
@Output:list
'''
def removeBigchanges(B):
    n = 0
    Barray = np.array(B)
    windows = np.array(B[0:100])
    for i in range(len(Barray)):
        if (i >= 100 and (B[i] - windows.mean()) > Barray.std()):
            # print(B[i] , windows.mean(), Barray.std())
            B[i] = B[i - 1]
            # print('Array[', i, ']=', B[i])
        n += 1
        windows = np.array(B[0 + n:100 + n])
    return B


def test(url,i=-1,start=1,end=-1):
    '''
    Used to plot the image of comparison between the raw data and the denoised data
    @Input:
        url :Str
            The path of the raw Scale Data
        i :Int
            0 means the first type of food
            1 means the second type of food
            2 means the third type of food
        start:Int, default = -1(means the start of Csvfile)
        end:Int, default = -1(means the end of Csvfile)
    '''
    csvFile, csvFileCopy = [], []
    csvFile.append(os.path.basename(url))
    csvFile.append(url)
    Times, A, B, C = getCsv(csvFile, start,end)
    Times, Anew, Bnew, Cnew = getCsvDenoiser(csvFile, start,end)
    if(i==0):plot(Times, A, Anew, csvFile[0], "A")
    if(i==1):plot(Times, B, Bnew, csvFile[0], "B")
    if(i==2):plot(Times, C, Cnew, csvFile[0], "C")
    if(i==-1):
        ax1 = plt.subplot(311)
        plt.plot(Times, A, c='red', alpha=0.5)
        plt.plot(Times, Anew, c='blue', alpha=0.5)
        plt.title('Experiment about eating of A' + '(' + csvFile[0] + ')')
        plt.xlabel('Time(second)')
        plt.ylabel('Mass(kg)')
        plt.tick_params(axis='both', which='major', labelsize=16)

        ax2 = plt.subplot(312)
        plt.plot(Times, B, c='red', alpha=0.5)
        plt.plot(Times, Bnew, c='blue', alpha=0.5)
        plt.title('Experiment about eating of B' + '(' + csvFile[0] + ')')
        plt.xlabel('Time(second)')
        plt.ylabel('Mass(kg)')
        plt.tick_params(axis='both', which='major', labelsize=16)

        ax3 = plt.subplot(313)
        plt.plot(Times, C, c='red', alpha=0.5)
        plt.plot(Times, Cnew, c='blue', alpha=0.5)
        plt.title('Experiment about eating of C' + '(' + csvFile[0] + ')')
        plt.xlabel('Time(second)')
        plt.ylabel('Mass(kg)')
        plt.tick_params(axis='both', which='major', labelsize=16)

        plt.show()




def Write(Rurl,Wurl=''):
    '''
    @Input:
        Rurl : Str
            The path of the Directory including all the raw Scale Data
        Wurl : Str
            The path of the Directory where you want to save the Denoised Scale Data
    @Output:
    {cvs file:to disk}
    '''
    if Wurl == '':
        Wurl = Rurl+'/Denoised'
        makeDir(Wurl)
    files=getFiles(Rurl)
    for file in files:
        with open(Wurl+'/Denoised_' + file[0], 'w', newline="") as f:
            writer = csv.writer(f)
            Times, Anew, Bnew, Cnew = getCsvDenoiser(file)
            for time,itemA,itemB,itemC in zip(Times,Anew, Bnew,Cnew):
                row = [time,round(itemA,1), round(itemB,1), round(itemC,1)]
                writer.writerow(row)
    return 0

# Create the Directory
def makeDir(Path):
    # curPath=os.getcwd()
    # targetPath=curPath+os.path.sep+relativePath
    if not os.path.exists(Path):
        os.makedirs(Path)
    else:
        print('The Directory already exists！')

def calibrate(path,numberlist):
    files = getFiles(path+'/Denoised')
    makeDir((path + '/Calibrated'))
    index = 0
    for file in files:
        if file[0] == 'Denoised_meal_output.csv':
            index = 0
        else:
            index = 1
        with open(path+'/Calibrated/'+file[0], 'w') as f:
            writer = csv.writer(f)
            for row in csv.reader(open(file[1],'r')):
                row[0] = float(row[0])-numberlist[index]
                if row[0] > 0:
                    # as the column is in inverted order, we need to inverse it or say swap
                    tmp = row[1]
                    row[1] = row[3]
                    row[3] = tmp
                    writer.writerow(row)




def purify(path, numberlist):
    numberlist = list(map(lambda x: x+4,numberlist))
    Write(path)
    calibrate(path, numberlist)


def testCalibrate(path1,path2,start=-1,end=-1):
    # ax4 = plt.subplot(414)
    y = np.loadtxt(path2, dtype=float, delimiter=',')
    # plt.plot(range(len(y)),y)

    csvFile, csvFileCopy = [], []
    csvFile.append(os.path.basename(path1))
    csvFile.append(path1)
    Times, A, B, C = getCsv(csvFile, start, end)

    ax1 = plt.subplot(311)
    plt.plot(Times, A, c='red', alpha=0.5)
    x = [x for x,y in enumerate(y) if y == 1 or y == 4]
    for item in x:
        plt.plot(item, -1, 'ks')
    plt.title('Experiment about eating of A' + '(' + csvFile[0] + ')')
    plt.xlabel('Time(second)')
    plt.ylabel('Mass(kg)')
    plt.tick_params(axis='both', which='major', labelsize=16)

    ax2 = plt.subplot(312)
    plt.plot(Times, B, c='red', alpha=0.5)
    x = [x for x, y in enumerate(y) if y == 2 or y == 5]
    for item in x:
        plt.plot(item, -1, 'ks')
    plt.title('Experiment about eating of B' + '(' + csvFile[0] + ')')
    plt.xlabel('Time(second)')
    plt.ylabel('Mass(kg)')
    plt.tick_params(axis='both', which='major', labelsize=16)

    ax3 = plt.subplot(313)
    plt.plot(Times, C, c='red', alpha=0.5)
    x = [x for x, y in enumerate(y) if y == 3 or y == 6]
    for item in x:
        plt.plot(item, -1, 'ks')
    plt.title('Experiment about eating of C' + '(' + csvFile[0] + ')')
    plt.xlabel('Time(second)')
    plt.ylabel('Mass(kg)')
    plt.tick_params(axis='both', which='major', labelsize=16)



    plt.show()

if __name__ == '__main__':

    # test('./00/scaledatawithout3tap/1_snack_output.csv')
    # purify("./00/scaledatawithout3tap", [60.3345129489898, 60.0138239860534 - 2163])
    # testCalibrate("./00/scaledatawithout3tap/Calibrated/Denoised_1_meal_output.csv",
    #               "./00/01_AdjustedResultFileSample1.csv_Dir/labels_food_1s.csv")

    # test('./01_AUR0076/scaledatawithout3tap/meal_output.csv')
    # purify('./01_AUR0076/scaledatawithout3tap', [43.3447539806366, 56.4238579273223])
    # testCalibrate('./01_AUR0076/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
    #               './01_AUR0076/02_04262019_F.mp4.csv_meal/labels_1s.csv')
    # testCalibrate('./01_AUR0076/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './01_AUR0076/02_04262019_F.mp4.csv_snack/labels_1s.csv')

    # test('./02_AUR0037_visit1/scaledatawithout3tap/snack_output.csv')
    # purify('./02_AUR0037_visit1/scaledatawithout3tap', [184.321683883667, 17.9664669036865])
    # testCalibrate('./02_AUR0037_visit1/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
    #               './02_AUR0037_visit1/03_04262019_M.mp4.csv_meal/labels_1s.csv')
    # testCalibrate('./02_AUR0037_visit1/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './02_AUR0037_visit1/03_04262019_M.mp4.csv_snack/labels_1s.csv')

    # test('./03_AUR0197_visit1/scaledatawithout3tap/meal_output.csv')
    # purify('./03_AUR0197_visit1/scaledatawithout3tap', [156.842675924301, 38.3727378845214])
    # testCalibrate('./03_AUR0197_visit1/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
    #               './03_AUR0197_visit1/05_05132019_F.mp4.csv_meal/labels_1s.csv')
    # testCalibrate('./03_AUR0197_visit1/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './03_AUR0197_visit1/05_05132019_F.mp4.csv_snack/labels_1s.csv')

    # test('./04_AUR0066_visit1/scaledatawithout3tap/snack_output.csv')
    # purify('./04_AUR0066_visit1/scaledatawithout3tap', [272.247900962829, 61.33860206604])
    # testCalibrate('./04_AUR0066_visit1/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
    #               './04_AUR0066_visit1/07_06032019_F.csv_meal/labels_1s.csv')
    # testCalibrate('./04_AUR0066_visit1/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './04_AUR0066_visit1/07_06032019_F.csv_snack/labels_1s.csv')

    # test('./06_AUR0037_visit2/scaledatawithout3tap/meal_output.csv')
    # purify('./06_AUR0037_visit2/scaledatawithout3tap', [120.649401903152, 92.9807970523834])
    # testCalibrate('./06_AUR0037_visit2/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
    #               './06_AUR0037_visit2/09_06192019_M_modified.csv_meal/labels_1s.csv')
    # testCalibrate('./06_AUR0037_visit2/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './06_AUR0037_visit2/09_06192019_M_modified.csv_snack/labels_1s.csv')

    # test('./07_AUR0153_visit1/scaledatawithout3tap/snack_output.csv')
    # purify('./07_AUR0153_visit1/scaledatawithout3tap', [73.5560059547424, 73.0280368328094])
#    testCalibrate('./07_AUR0153_visit1/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
#                  './07_AUR0153_visit1/10_06192019_M.csv_meal/labels_1s.csv')
    # testCalibrate('./07_AUR0153_visit1/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './07_AUR0153_visit1/10_06192019_M.csv_snack/labels_1s.csv')

    # test('./08_AUR0057_visit1/scaledatawithout3tap/meal_output.csv')
    # purify('./08_AUR0057_visit1/scaledatawithout3tap', [210.504195928573, 59.4848661422729])
    # testCalibrate('./08_AUR0057_visit1/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
    #               './08_AUR0057_visit1/11_07042019_F.csv_meal/labels_1s.csv')
    # testCalibrate('./08_AUR0057_visit1/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './08_AUR0057_visit1/11_07042019_F.csv_snack/labels_1s.csv')

    # test('./09_AUR0038_visit1/scaledatawithout3tap/meal_output.csv')
    # purify('./09_AUR0038_visit1/scaledatawithout3tap', [83.7344679832458, 84.3504378795623])
    # testCalibrate('./09_AUR0038_visit1/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
    #               './09_AUR0038_visit1/12_07062019_F.csv_meal/labels_1s.csv')
    # testCalibrate('./09_AUR0038_visit1/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './09_AUR0038_visit1/12_07062019_F.csv_snack/labels_1s.csv')

    # test('./10_AUR0038_visit2/scaledatawithout3tap/snack_output.csv')
    # purify('./10_AUR0038_visit2/scaledatawithout3tap', [70.5752387046814, 36.9723608493804])
    # testCalibrate('./10_AUR0038_visit2/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
    #               './10_AUR0038_visit2/13_07062019_F.csv_meal/labels_1s.csv')
    # testCalibrate('./10_AUR0038_visit2/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './10_AUR0038_visit2/13_07062019_F.csv_snack/labels_1s.csv')

    # test('./11_AUR0057_visit2/scaledatawithout3tap/snack_output.csv')
    # purify('./11_AUR0057_visit2/scaledatawithout3tap', [735.6798873, 82.4867620468139])
    # testCalibrate('./11_AUR0057_visit2/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
    #               './11_AUR0057_visit2/15_07102019_F.csv_meal/labels_1s.csv')
    # testCalibrate('./11_AUR0057_visit2/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './11_AUR0057_visit2/15_07102019_F.csv_snack/labels_1s.csv')

    # test('./12_AUR0029_visit1/scaledatawithout3tap/snack_output.csv')
    # purify('./12_AUR0029_visit1/scaledatawithout3tap', [322.394893169403, 61.4204921722412])
    # testCalibrate('./12_AUR0029_visit1/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
    #               './12_AUR0029_visit1/16_AUR0029_visit1.csv_meal/labels_1s.csv')
    # testCalibrate('./12_AUR0029_visit1/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './12_AUR0029_visit1/16_AUR0029_visit1.csv_snack/labels_1s.csv')

    # test('./13_AUR0029_visit2/scaledatawithout3tap/snack_output.csv')
    # purify('./13_AUR0029_visit2/scaledatawithout3tap', [129.684230327606, 44.888727903366])
    # testCalibrate('./13_AUR0029_visit2/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
    #               './13_AUR0029_visit2/17_AUR0029_visit2.csv_meal/labels_1s.csv')
    # testCalibrate('./13_AUR0029_visit2/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './13_AUR0029_visit2/17_AUR0029_visit2.csv_snack/labels_1s.csv')

    # test('./13_AUR0029_visit2/scaledatawithout3tap/snack_output.csv')
    # purify('./13_AUR0029_visit2/scaledatawithout3tap', [129.684230327606, 44.888727903366])
    # testCalibrate('./13_AUR0029_visit2/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
    #               './13_AUR0029_visit2/17_AUR0029_visit2.csv_meal/labels_1s.csv')
    # testCalibrate('./13_AUR0029_visit2/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './13_AUR0029_visit2/17_AUR0029_visit2.csv_snack/labels_1s.csv')

    # test('./14_AUR0029_visit3/scaledatawithout3tap/snack_output.csv')
    # purify('./14_AUR0029_visit3/scaledatawithout3tap', [68.2110269069671, 87.0220732688903])
    # testCalibrate('./14_AUR0029_visit3/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
    #               './14_AUR0029_visit3/18_AUR0029_visit3.csv_meal/labels_1s.csv')
    # testCalibrate('./14_AUR0029_visit3/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './14_AUR0029_visit3/18_AUR0029_visit3.csv_snack/labels_1s.csv')

    # test('./15_AUR0043_visit1/scaledatawithout3tap/snack_output.csv')
    # purify('./15_AUR0043_visit1/scaledatawithout3tap', [111.078460931777, 99.5949339866638])
    # testCalibrate('./15_AUR0043_visit1/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
    #               './15_AUR0043_visit1/19_AUR0043_visit1.csv_meal/labels_1s.csv')
    # testCalibrate('./15_AUR0043_visit1/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './15_AUR0043_visit1/19_AUR0043_visit1.csv_snack/labels_1s.csv')

    # test('./16_AUR0057_visit3/scaledatawithout3tap/snack_output.csv')
    # purify('./16_AUR0057_visit3/scaledatawithout3tap', [76.0308818817138, 87.0732667446136])
    # testCalibrate('./16_AUR0057_visit3/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
    #               './16_AUR0057_visit3/21_AUR0057_visit3.csv_meal/labels_1s.csv')
    # testCalibrate('./16_AUR0057_visit3/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './16_AUR0057_visit3/21_AUR0057_visit3.csv_snack/labels_1s.csv')
    #

    # test('./17_AUR0117_visit1/scaledatawithout3tap/snack_output.csv')
    # purify('./17_AUR0117_visit1/scaledatawithout3tap', [59.4800808429718, 54.4402701854705])
    # testCalibrate('./17_AUR0117_visit1/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
    #               './17_AUR0117_visit1/22_AUR0117_visit1.csv_meal/labels_1s.csv')
    # testCalibrate('./17_AUR0117_visit1/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './17_AUR0117_visit1/22_AUR0117_visit1.csv_snack/labels_1s.csv')

    # test('./18_AUR0117_visit2/scaledatawithout3tap/snack_output.csv')
    # purify('./18_AUR0117_visit2/scaledatawithout3tap', [75.1660900115966, 115.644910812377])
    # testCalibrate('./18_AUR0117_visit2/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
    #               './18_AUR0117_visit2/23_AUR0117_visit2.csv_meal/labels_1s.csv')
    # testCalibrate('./18_AUR0117_visit2/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './18_AUR0117_visit2/23_AUR0117_visit2.csv_snack/labels_1s.csv')

    # test('./19_AUR0037_visit3/scaledatawithout3tap/snack_output.csv')
    # purify('./19_AUR0037_visit3/scaledatawithout3tap', [89.3023688793182, 36.45685673])
    # testCalibrate('./19_AUR0037_visit3/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
    #               './19_AUR0037_visit3/24_AUR0037_visit3.csv_meal/labels_1s.csv')
    # testCalibrate('./19_AUR0037_visit3/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './19_AUR0037_visit3/24_AUR0037_visit3.csv_snack/labels_1s.csv')


    # test('./20_AUR0043_visit3/scaledatawithout3tap/snack_output.csv')
    # purify('./20_AUR0043_visit3/scaledatawithout3tap', [171.362419843673, 122.070867061614])
    # testCalibrate('./20_AUR0043_visit3/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
    #               './20_AUR0043_visit3/25_AUR0043_visit3.csv_meal/labels_1s.csv')
    # testCalibrate('./20_AUR0043_visit3/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './20_AUR0043_visit3/25_AUR0043_visit3.csv_snack/labels_1s.csv')

    # test('./21_AUR0049_visit1/scaledatawithout3tap/snack_output.csv')
    # purify('./21_AUR0049_visit1/scaledatawithout3tap', [148.6671529, 115.470896959304])
    # testCalibrate('./21_AUR0049_visit1/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
    #               './21_AUR0049_visit1/26_AUR0049_visit1.csv_meal/labels_1s.csv')
    # testCalibrate('./21_AUR0049_visit1/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './21_AUR0049_visit1/26_AUR0049_visit1.csv_snack/labels_1s.csv')

    # test('./22_AUR0049_visit2/scaledatawithout3tap/snack_output.csv')
    # purify('./22_AUR0049_visit2/scaledatawithout3tap', [37.1379420757293, 13.3623061180114])
    # testCalibrate('./22_AUR0049_visit2/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
    #               './22_AUR0049_visit2/27_AUR0049_visit2.csv_meal/labels_1s.csv')
    # testCalibrate('./22_AUR0049_visit2/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './22_AUR0049_visit2/27_AUR0049_visit2.csv_snack/labels_1s.csv')

    # test('./23_AUR0153_visit2/scaledatawithout3tap/snack_output.csv')
    # purify('./23_AUR0153_visit2/scaledatawithout3tap', [74.3030331134796, 30.3291437625885])
    # testCalibrate('./23_AUR0153_visit2/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
    #               './23_AUR0153_visit2/28_AUR0153_visit2.csv_meal/labels_1s.csv')
    # testCalibrate('./23_AUR0153_visit2/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './23_AUR0153_visit2/28_AUR0153_visit2.csv_snack/labels_1s.csv')

    # test('./24_AUR0153_visit3/scaledatawithout3tap/snack_output.csv')
    # purify('./24_AUR0153_visit3/scaledatawithout3tap', [26.447396993637,14.3300201892852])
    # testCalibrate('./24_AUR0153_visit3/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
    #               './24_AUR0153_visit3/29_AUR0153_visit3.csv_meal/labels_1s.csv')
    # testCalibrate('./24_AUR0153_visit3/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
    #               './24_AUR0153_visit3/29_AUR0153_visit3.csv_snack/labels_1s.csv')

    test('./25_AUR0038_visit3/scaledatawithout3tap/snack_output.csv')
    purify('./25_AUR0038_visit3/scaledatawithout3tap', [45.099604845047,58.6558570861816])
    testCalibrate('./25_AUR0038_visit3/scaledatawithout3tap/Calibrated/Denoised_meal_output.csv',
                  './25_AUR0038_visit3/14_07102019_F.csv_meal/labels_1s.csv')
    testCalibrate('./25_AUR0038_visit3/scaledatawithout3tap/Calibrated/Denoised_snack_output.csv',
                  './25_AUR0038_visit3/14_07102019_F.csv_snack/labels_1s.csv')