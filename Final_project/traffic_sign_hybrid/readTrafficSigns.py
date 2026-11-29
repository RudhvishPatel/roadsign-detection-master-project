# readTrafficSigns.py

import matplotlib.pyplot as plt
import csv

def readTrafficSigns(rootpath):
    '''Reads traffic sign data for German Traffic Sign Recognition Benchmark.

    Arguments: path to the traffic sign data, for example './GTSRB/Training'
    Returns:   list of images, list of corresponding labels'''
    images = []  # list to hold image arrays
    labels = []  # list to hold integer labels

    # Loop over all 43 classes (folders named 00000..00042)
    for c in range(0, 43):
        prefix = rootpath + '/' + format(c, '05d') + '/'  # e.g. './GTSRB/Training/00000/'

        # Open the annotation CSV for this class
        gtFile = open(prefix + 'GT-' + format(c, '05d') + '.csv')
        gtReader = csv.reader(gtFile, delimiter=';')
        next(gtReader)  # Skip header line

        # Read each row: [Filename, Width, Height, roi.x1, roi.y1, roi.x2, roi.y2, ClassId]
        for row in gtReader:
            # row[0] = “00000_00001.ppm”, etc.  Use plt.imread() to load into a NumPy array
            images.append(plt.imread(prefix + row[0]))
            # row[7] = ClassId as string, convert later
            labels.append(int(row[7]))
        gtFile.close()

    return images, labels