import prompting as pt
import datprocessing as dp
import filehandling as fh
import visualisation_2D as vz2
import visualisation_3D as vz3
import errorhandling as eh
import jsonprocessing as jp
import quantitativestudy as qs
import visualisation_1D as vs1
import os
import json
import subprocess
import multiprocessing, functools
import numpy as np
import time
import matplotlib as mpl

default_settings_path   = "defaultSettings.json"
default_settings        = jp.JSON(default_settings_path).json_dict

order                   = pt.Order(default_settings)
arguments_dictionary    = order.getUserArguments()

# Visualisation
plot_volume             = arguments_dictionary["plot_volume"]
plot_streamlines        = arguments_dictionary["plot_streamlines"]
plot_slice              = arguments_dictionary["plot_slice"]
screenshots             = arguments_dictionary["screenshot"]
dat_loaded              = arguments_dictionary["dat_loaded"]

# Quantisation
quantitative_scalars    = arguments_dictionary["quantitative_scalar"]
data_types              = arguments_dictionary["data_type"]
rays                    = arguments_dictionary["ray"]
rays_start              = arguments_dictionary["ray_start"]
rays_end                = arguments_dictionary["ray_end"]

user_index              = arguments_dictionary["index"]
path_data               = arguments_dictionary["path"]
index1, index2          = order.index
pathObject              = fh.Path(path_data)

fileList                = pathObject.findFiles()
datList                 = pathObject.getDatFiles()
N_datfiles              = len(datList)
datFile                 = None

image_path              = ""
animation_path          = ""
images_path_format      = ""
framerate               = int(default_settings["framerate"])

time_array_1D           = np.zeros(len(datList))
variable_array_1D       = np.zeros(len(datList))

dimension               = arguments_dictionary["dimension"]
image_dir               = os.path.join(path_data, "png/{0:d}D".format(dimension))


# Delete existing data files that will be processed
if arguments_dictionary["quantify"]: 
    quant_none              = qs.Quant(None, pathObject, None, None, None, None)
    if quantitative_scalars is not None and arguments_dictionary["write_mode"] is None:
        for i in range(len(quantitative_scalars)):
            dimension                           = 1
            qsc                                 = quantitative_scalars[i]
            data_type                           = data_types[0]
            if len(data_types) > 1: data_type   = data_types[i]
            

            file_name, folder_name, header      = quant_none.fileDetails(scalar=qsc, data_type=data_type)
            data_path                           = os.path.join(path_data, "txt/{0:d}D/{1:s}/{2:s}".format(dimension, folder_name, file_name))

            if os.path.isfile(data_path): os.remove(data_path)

def main():
    if "dion" in path_data: loadTimesNewRoman()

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
                index_max = int(N_datfiles  - 1)

        else:
            index_min = index1
            index_max = index2

        index_list = np.arange(index_min, index_max + 1, dtype=int)
            
        # For parallel processing, we need to use the map-expression. It only allows one argument
        # so we dump everything in a list 
        number_processes    = len(index_list)
        user_number_cores   = arguments_dictionary["np"]
        number_cores        = min(user_number_cores, number_processes)
        print(number_cores)
        with multiprocessing.Pool(number_cores) as p:
            processes = p.imap(functools.partial(processData, index_min=index_min, index_max=index_max),
                               index_list)
            p.close()
            p.join()

        
        t2 = time.time()
        if arguments_dictionary['visualise'] and default_settings["animate"]:
            print("-"*100)  
            print("Merging images to produce an animation.")
            animate(start_number=index_min)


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

    datFile     = None
    quant_object = None
    if dat_loaded:
        datFilePath     = pathObject.getFileFromIndex(index)[0]
        datFile         = dp.Dat(datFilePath, arguments_dictionary, default_settings) 
        quant_object    = qs.Quant(datFile, pathObject, arguments_dictionary, default_settings, path_data, index)

    if arguments_dictionary["visualise"]:
        if arguments_dictionary["dimension"] == 2:
            visualiseDat = vz2.TwoD(pathObject, datFile, arguments_dictionary, default_settings, index=index, quant=quant_object)
            visualiseDat.makePlot(image_dir)


        elif arguments_dictionary["dimension"] == 3:
            visualiseDat = vz3.ThreeD(pathObject, datFile, arguments_dictionary, default_settings, index=index, quant=quant_object)
            
            # Pyvista does not allow a screenshot to be taken after the interactive window has been
            # shown. So first camera settings should be saved (with off_screen = False) and 
            # afterwards a screenshot will be taken when off_screen = True
            if (screenshots is not None):
                for screenshot in screenshots:
                    print("Creating the visualisation {0:s}.".format(screenshot))
                    if (not pathObject.JSONFileExists(screenshot)):
                        visualiseDat.createVisualisation(path_data, screenshot) 

                    visualiseDat.createVisualisation(path_data, screenshot) 

            else:
                print("Creating the interactive window.")
                visualiseDat.createVisualisation(path_data)   

    if arguments_dictionary["quantify"]:        
        if quantitative_scalars is not None:
            for i in range(len(quantitative_scalars)):
                qsc                                 = quantitative_scalars[i]
                data_type                           = data_types[0]
                if len(data_types) > 1: data_type   = data_types[i]

                print("Quantifying the {0:s}".format(qsc))
                quant_object.calculate(scalar=qsc, data_type=data_type)

        if rays is not None:
            j           = 0
            ray_start   = None
            ray_end     = None
            for i in range(len(rays)):
                ray = rays[i]
                
                if not pathObject.JSONFileExists(ray, name_format=qs.json_name_format_ray): 
                    ray_start   = rays_start[j]
                    ray_end     = rays_end[j]
                    j          += 1

                print("Quantifying ray {0:s}".format(ray))
                quant_object.calculate(ray_name=ray, ray_start=ray_start, ray_end=ray_end)

        #if index == index_max: vs1.Plot1D(path_data, pathObject, time_array_1D, variable_array_1D, "prominence", default_settings)

    print("Processed index {0:04d}".format (index))
    

def animate(start_number=0):
    if screenshots is not None:
        for screenshot in screenshots:
            image_path              = os.path.join(image_dir, screenshot)
            animation_path          = os.path.join(image_path, "animation.mp4")
            images_path_format      = os.path.join(image_path, "data%04d.png")

            if os.path.isfile(animation_path): os.remove(animation_path)
            cmd_ffmpeg = subprocess.Popen(["ffmpeg", 
                                            "-start_number", str(start_number),
                                            "-framerate", "{0:d}".format(framerate), 
                                            "-i", "{0:s}".format(images_path_format), 
                                            "-filter_complex", "scale=2560:1600", 
                                            "-c:v",  "libx265",  
                                            "-b:v", "16000k", 
                                            "-tag:v", "hvc1", 
                                            "-pix_fmt", "p010le", 
                                            "{0:s}".format(animation_path), 
                                            ])
            cmd_ffmpeg.wait()
    
def loadTimesNewRoman():
    # Locations of system fonts to find Times New Roman again
    fontpath = "/volume1/scratch/diond/onedrive/Jupyter Notebooks/Matplotlib Settings"
    font_files = mpl.font_manager.findSystemFonts(fontpaths=fontpath)
    for font_file in font_files:
        mpl.font_manager.fontManager.addfont(font_file)

if __name__=="__main__":
    if screenshots is not None:
        print()
        print("Images will be saved in {0:s}".format(image_dir))
        print()
    main()
