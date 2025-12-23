import prompting            as pt
import datprocessing        as dp
import filehandling         as fh
import errorhandling        as eh
import jsonprocessing       as jp
import quantitativestudy    as qs
import visualisation_1D     as vs1
import visualisation_2D     as vz2
import visualisation_3D     as vz3
import streamlines          as sl
import synthesise           as syn
import os
import json
import subprocess
import numpy as np
import time, sys
import matplotlib as mpl
from mpi4py import MPI

# Initialise MPI 
comm = MPI.COMM_WORLD
size = comm.Get_size()
rank = comm.Get_rank() 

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

# Making paths of standard data
dimension               = arguments_dictionary["dimension"]
image_dir_vis_fmt       = os.path.join(path_data, "png/{0:.1f}D/{1:s}")
if arguments_dictionary["visualise"] and rank == 0:
    if dimension < 3:
        for variable in arguments_dictionary["slice_scalar"]:
            variable_output_path = image_dir_vis_fmt.format(dimension, variable)
            if not os.path.isdir(variable_output_path): os.makedirs(variable_output_path)

# Making paths of synthetic data
image_dir_syn_fmt       = os.path.join(path_data, "png/homemade_EUV/{0:s}/{1:d}")
resolutions_syn         = None
if arguments_dictionary["synthesise"] and rank == 0:
    resolutions_syn = ["highres"]
    if arguments_dictionary["ires"]: resolutions_syn.append("ires")
    for resolution in resolutions_syn:
            for wavelength in arguments_dictionary["wavelengths"]:
                if not os.path.isdir(image_dir_syn_fmt.format(resolution, wavelength)): 
                    os.makedirs(image_dir_syn_fmt.format(resolution, wavelength))

# Delete existing data files that will be processed
quant_none = qs.Quant(None, pathObject, None, None, path_data, None)
if arguments_dictionary["quantify"]: 
    if quantitative_scalars is not None and arguments_dictionary["write_mode"] is None:
        for i in range(len(quantitative_scalars)):
            dimension_quant                     = 1
            qsc                                 = quantitative_scalars[i]
            data_type                           = data_types[0]
            if len(data_types) > 1: data_type   = data_types[i]
            

            file_name, folder_name, header      = quant_none.fileDetails(scalar=qsc, data_type=data_type)
            data_path                           = os.path.join(path_data, "txt/{0:d}D/{1:s}/{2:s}".format(dimension_quant, folder_name, file_name))

            if rank == 0 and arguments_dictionary["write_mode"] != "a":
                if os.path.isfile(data_path): os.remove(data_path)

def main():
    # Not beautiful coding I know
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
            else:           index_max = int(N_datfiles  - 1)

        else:
            index_min = index1
            index_max = index2


        numProcessesPerRank      = 0
        numProcessesPerRank_rmdr = 0
        scattered_timestamps     = None
        N_full                   = index_max - index_min + 1

        datfiles_modulo = None
        datfiles_rmdr   = None
        if rank == 0:
            datfiles                 = np.arange(index_min, index_max + 1, 1)

            numProcessesPerRank      = N_full // size 
            numProcessesPerRank_rmdr = N_full % size

            # Treating MPI depending on whether we have non-zero remainder
            if numProcessesPerRank > 0:
                 # Later files are heavier, so spread equally distant timestamps rather than first N-files to process 1, second-N files to process 2, etc.
                indexing        = np.arange(0, N_full - numProcessesPerRank_rmdr, 1,dtype=int)
                indexing        = indexing % size
                reindexing      = np.argsort(indexing)

                datfiles_modulo = datfiles[0 :  N_full - numProcessesPerRank_rmdr][reindexing]

            if numProcessesPerRank_rmdr > 0:
                datfiles_rmdr   = datfiles[N_full - numProcessesPerRank_rmdr : N_full]

        # Broadcast number of processes
        numProcessesPerRank         = comm.bcast(numProcessesPerRank, root=0)
        numProcessesPerRank_rmdr    = comm.bcast(numProcessesPerRank_rmdr, root=0)

        # Additional process is kept for any remainder, which is located at the last index 
        numProcessesPerRank += 1

        # Define buffer array
        scattered_timestamps = np.zeros(numProcessesPerRank, dtype=int) - 1

        # Scatter the timestamps across ranks
        if numProcessesPerRank > 1:
            comm.Scatter(datfiles_modulo, scattered_timestamps[ :-1], root=0)
            scattered_timestamps[ :-1] = np.sort(scattered_timestamps[ :-1])

        if numProcessesPerRank_rmdr > 0:
            
            if rank == 0:
                for index_rmdr in range(numProcessesPerRank_rmdr): 
                    send_rank = index_rmdr + 1
                    index_dat_rmrdr = datfiles_rmdr[index_rmdr]
                    comm.Send(index_dat_rmrdr, dest=send_rank)
                    

            else:
                if rank < numProcessesPerRank_rmdr + 1: 
                    received_val = np.array([-1])
                    comm.Recv(received_val, source=0)
                    scattered_timestamps[-1] = received_val[0]

        # Processing the data
        comm.Barrier()
        for index in scattered_timestamps:
            if index == -1: continue      
            processData(index, index_min=index_min, index_max=index_max)

    
        comm.Barrier()
        t2 = time.time()
        if (arguments_dictionary['visualise'] or arguments_dictionary["synthesise"]) and default_settings["animate"]:
            comm.Barrier()
            if rank == 0:
                print("-"*100)  
                print("Merging images to produce an animation.")

                animate_start_number = 0
                if arguments_dictionary["animate_start_number"]: animate_start_number = index_min
                
                if arguments_dictionary['visualise']:
                    variable_list = arguments_dictionary["slice_scalar"]
                    if dimension == 3: variable_list = screenshots

                    for variable in variable_list:
                        image_dir_vis = image_dir_vis_fmt.format(dimension, variable)
                        animate(image_dir_vis, start_number=animate_start_number)

                if arguments_dictionary['synthesise']:
                    for wavelength in arguments_dictionary["wavelengths"]:
                        for resolution in resolutions_syn:
                            image_dir_syn = image_dir_syn_fmt.format(resolution, wavelength)
                            animate(image_dir_syn, start_number=animate_start_number) 

        # Sort scalar files if MPI was used
        if (arguments_dictionary['quantify'] and size > 1 and rank == 0):
            if quantitative_scalars is not None:
                for i in range(len(quantitative_scalars)):
                    dimension_quant                     = 1
                    qsc                                 = quantitative_scalars[i]
                    data_type                           = data_types[0]
                    if len(data_types) > 1: data_type   = data_types[i]
                    
                    file_name, folder_name, header      = quant_none.fileDetails(scalar=qsc, data_type=data_type)
                    data_path                           = os.path.join(path_data, "txt/{0:d}D/{1:s}/{2:s}".format(dimension_quant, folder_name, file_name))
                    print("Going to sort")
                    quant_none.sortFile(file_name, folder_name, data_path, header)

    else:
        if rank == 0:
            processData(index1)
            t2 = time.time()

    if rank == 0:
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
        if rank == 0:
            print()
            print("-"*100)
            print("Processing indices between {0:04d} and {1:04d}: Currently visualising index {2:04d}".format(index_min, index_max, index))

    if plot_streamlines and not pathObject.indexTxtExists(index):
                    eh.Error().noTxtFiles(index)

    datFile      = None
    quant_object = None
    enable_units = False
    quant_object    = qs.Quant(datFile, pathObject, arguments_dictionary, default_settings, path_data, index) 
    if dat_loaded:
        datFilePath     = pathObject.getFileFromIndex(index)[0]
        datFile         = dp.Dat(datFilePath, arguments_dictionary, default_settings, enable_units=enable_units) 
        quant_object    = qs.Quant(datFile, pathObject, arguments_dictionary, default_settings, path_data, index)

    if arguments_dictionary["visualise"]:
        if arguments_dictionary["dimension"] in (2, 2.5):
            visualiseDat = vz2.TwoD(pathObject, datFile, arguments_dictionary, default_settings, index=index, quant=quant_object)

            for variable_index in range(len(arguments_dictionary["slice_scalar"])):
                image_dir_vis_variable = image_dir_vis_fmt.format(dimension, arguments_dictionary["slice_scalar"][variable_index])
                visualiseDat.makePlot(variable_index, image_dir_vis_variable)

        elif dimension == 3:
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

        if arguments_dictionary["calcsl"]:
            sl.calculateStreamlines(datFile, dimension, index)

        #if index == index_max: vs1.Plot1D(path_data, pathObject, time_array_1D, variable_array_1D, "prominence", default_settings)

    if arguments_dictionary["synthesise"]:
        synObj = syn.Synthetic(pathObject, datFile, arguments_dictionary, default_settings, index)
        synObj.create(image_dir_syn_fmt)
    print("Processed index {0:04d}".format (index))
    

def animate(path_images_dir, start_number=0):
    animation_name          = "animation.mp4"
    animation_path          = os.path.join(path_images_dir, animation_name)
    images_path_format      = os.path.join(path_images_dir, "data%04d.png")

    if arguments_dictionary["frc_origin"]:
        animation_name          = "animation_frc.mp4"
        animation_path          = os.path.join(path_images_dir, animation_name)
        images_path_format      = os.path.join(path_images_dir, "frc_data%04d.png")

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
    if screenshots is not None and rank == 0:
        print()
        print("Images will be saved in {0:s}".format(os.path.join(path_data, "png")))
        print()
    main()
