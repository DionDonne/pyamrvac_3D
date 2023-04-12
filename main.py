import prompting as pt
import datprocessing as dp
import filehandling as fh
import visualisation as vz
import errorhandling as eh
import jsonprocessing as jp
import os
import json
import subprocess
import multiprocessing, functools
import numpy as np
import time

order = pt.Order()

default_settings_path   = "defaultSettings.json"
default_settings        = jp.JSON(default_settings_path).json_dict

arguments_dictionary    = order.getUserArguments()
plot_volume             = arguments_dictionary["plot_volume"]
plot_streamlines        = arguments_dictionary["plot_streamlines"]
plot_slice              = arguments_dictionary["slice"]

user_index              = arguments_dictionary["index"]
path                    = arguments_dictionary["path"]
index1, index2          = order.index
pathObject              = fh.Path(path)

fileList                = pathObject.findFiles()
datList                 = pathObject.getDatFiles()
datFile                 = None

image_path              = os.path.join(path, "png")
animation_path          = os.path.join(image_path, "animation.mp4")
images_path_format      = os.path.join(image_path, "data%04d.png")
framerate               = int(default_settings["framerate"])

def main():
    t1 = time.time()
    t2 = 0
    if all(user_index == -1) or (index1 < index2):
        index_min = 0
        index_max = 0

        if all(user_index == -1): 
            index_min = 0
            index_max = 0
            if plot_volume: index_max = int(len(datList)  - 1)
            else:
                txtFiles  = pathObject.getTxtFiles()
                index_max = int(len(txtFiles)/2  - 1)

        else:
            index_min = index1
            index_max = index2

        index_list = np.arange(index_min, index_max + 1, dtype=int)

        # For parallel processing, we need to use the map-expression. It only allows one argument
        # so we dump everything in a list 
        number_processes    = len(index_list)
        user_number_cores   = arguments_dictionary["np"]
        number_cores        = min(user_number_cores, number_processes)
        with multiprocessing.Pool(number_cores) as p:
            processes = p.imap(functools.partial(processData, index_min=index_min, index_max=index_max),
                               index_list)
            p.close()
            p.join()

        t2 = time.time()
        if default_settings["animate"]:
            print("-"*100)  
            print("Merging images to produce an animation.")
            animate()

    else:
        processData(index1)
        t2 = time.time()

    print("All files are processed.")
    
    elapsed_time          = t2 - t1
    days,    remainder1   = divmod(elapsed_time, 3600*24)
    hours,   remainder2   = divmod(remainder1, 3600)
    minutes,    seconds   = divmod(remainder2, 60)

    print("\n--------------------------------------")
    print("Time to process all files:  {0:02d}d{1:02d}h{2:02d}m{3:02d}s".format(int(days), int(hours), int(minutes), int(seconds)))
    print("--------------------------------------")

def processData(index, index_min=-1, index_max=-1):
    if (index_min != -1) and (index_max != -1):
        print()
        print("-"*100)
        print("Processing indices between {0:04d} and {1:04d}: Currently visualising index {2:04d}".format(index_min, index_max, index))

    if plot_streamlines and not pathObject.indexTxtExists(index):
                    eh.Error().noTxtFiles(index)

    if (plot_volume or plot_slice) and index != 0:
        datFilePath = pathObject.getFileFromIndex(index)[0]
        datFile     = dp.Dat(datFilePath, arguments_dictionary, default_settings)
            
    else:
        # Load the zero index for boundary assignments of the visualisation
        datFilePath = pathObject.getFileFromIndex(0)[0]
        datFile     = dp.Dat(datFilePath, arguments_dictionary, default_settings)

    visualiseDat = vz.ThreeD(pathObject, datFile, arguments_dictionary, default_settings, index=index)
    visualiseDat.createVisualisation(path) 

def animate():
    if os.path.isfile(animation_path): os.remove(animation_path)
    cmd_ffmpeg = subprocess.Popen(["ffmpeg", "-framerate", "{0:d}".format(framerate), "-i", "{0:s}".format(images_path_format), 
                    "-filter_complex", "scale=2560:1600", "-c:v",  "libx265",  "-b:v", "16000k", 
                    "-tag:v", "hvc1", "-pix_fmt", "p010le", "{0:s}".format(animation_path)])
    cmd_ffmpeg.wait()

if __name__=="__main__":
    print()
    print("Images will be saved in {0:s}".format(image_path))
    main()