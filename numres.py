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
import matplotlib.pyplot    as plt
import os
import json
import subprocess
import numpy as np
import time, sys
import matplotlib as mpl
from mpi4py import MPI

# Locations of system fonts to find Times New Roman again
fontpath = "/volume1/scratch/diond/onedrive/Jupyter Notebooks/Matplotlib Settings"
font_files = mpl.font_manager.findSystemFonts(fontpaths=fontpath)
for font_file in font_files:
    mpl.font_manager.fontManager.addfont(font_file)

default_settings_path   = "defaultSettings.json"
default_settings        = jp.JSON(default_settings_path).json_dict

order                   = pt.Order(default_settings)
arguments_dictionary    = order.getUserArguments()

user_index              = int(arguments_dictionary["index"][0])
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
screenshots             = arguments_dictionary["screenshot"]

# Making paths of standard data
dimension               = arguments_dictionary["dimension"]
image_dir_vis_fmt       = os.path.join(path_data, "png/{0:.1f}D/{1:s}")
if arguments_dictionary["visualise"]:
    if dimension < 3:
        for variable in arguments_dictionary["slice_scalar"]:
            variable_output_path = image_dir_vis_fmt.format(dimension, variable)
            if not os.path.isdir(variable_output_path): os.makedirs(variable_output_path)

datFilePath_main     = pathObject.getFileFromIndex(user_index)[0]
datFilePath_prev     = pathObject.getFileFromIndex(user_index - 1)[0]
datFilePath_next     = pathObject.getFileFromIndex(user_index + 1)[0]

datFile_main         = dp.Dat(datFilePath_main, arguments_dictionary, default_settings, enable_units=False) 
datFile_prev         = dp.Dat(datFilePath_prev, arguments_dictionary, default_settings, enable_units=False) 
datFile_next         = dp.Dat(datFilePath_next, arguments_dictionary, default_settings, enable_units=False) 

def calcRes(tol):
    indflux1 = np.array(datFile_main.full_ad["amrvac", "indflux1"])
    indflux2 = np.array(datFile_main.full_ad["amrvac", "indflux2"])
    indflux3 = np.array(datFile_main.full_ad["amrvac", "indflux3"])

    curlj1   = np.array(datFile_main.full_ad["amrvac", "curlj1"])
    curlj2   = np.array(datFile_main.full_ad["amrvac", "curlj2"])
    curlj3   = np.array(datFile_main.full_ad["amrvac", "curlj3"])

    b1_main  = np.array(datFile_main.full_ad["amrvac", "b1"])
    b2_main  = np.array(datFile_main.full_ad["amrvac", "b2"])
    b3_main  = np.array(datFile_main.full_ad["amrvac", "b3"])

    b1_prev  = np.array(datFile_prev.full_ad["b1"])    
    b2_prev  = np.array(datFile_prev.full_ad["b2"])
    b3_prev  = np.array(datFile_prev.full_ad["b3"])    

    b1_next  = np.array(datFile_next.full_ad["b1"])
    b2_next  = np.array(datFile_next.full_ad["b2"])
    b3_next  = np.array(datFile_next.full_ad["b3"])

    dt1      = float(datFile_main.ds.parameters["time"] - datFile_prev.ds.parameters["time"])
    dt2      = float(datFile_next.ds.parameters["time"] - datFile_main.ds.parameters["time"])

    db1dt    = ( dt2**2 * b1_next - dt1**2 * b1_prev - b1_main * (dt2**2 - dt1**2) ) / (dt1 * dt2**2 + dt1**2 * dt2)     
    db2dt    = ( dt2**2 * b2_next - dt1**2 * b2_prev - b2_main * (dt2**2 - dt1**2) ) / (dt1 * dt2**2 + dt1**2 * dt2) 
    db3dt    = ( dt2**2 * b3_next - dt1**2 * b3_prev - b3_main * (dt2**2 - dt1**2) ) / (dt1 * dt2**2 + dt1**2 * dt2)     
    
    epsilon1 = db1dt - indflux1    
    epsilon2 = db2dt - indflux2
    epsilon3 = db3dt - indflux3

    numres1  = -epsilon1 / curlj1
    numres2  = -epsilon2 / curlj2
    numres3  = -epsilon3 / curlj3

    smalldx                  = datFile_main.calcSmallestDifferential()
    mask1                    = (np.abs(curlj1) > tol) & (np.abs(curlj2) > tol) & (np.abs(curlj3) > tol)
    mask2                    = (datFile_main.full_ad["y"] <= 25.0) & (np.abs(datFile_main.full_ad["x"]) <= 7.5) & (np.abs(datFile_main.full_ad["z"]) <= 40.0) 
    mask3                    = np.array(datFile_main.full_ad["dx"]) < 1.1 * smalldx[0]
    masked                   = mask1 & mask2 & mask3

    numres                   = (np.abs(numres1) + np.abs(numres2) + np.abs(numres3)) / 3.
    average_numres           = numres[masked].sum() / numres[masked].size
    median_numres            = np.median(numres[masked])
    percentage_filtered_data = (1 - (numres.size - numres[masked].size) / numres.size ) * 100
    number_filtered_data     = numres[masked].size
 
    #print("Number total data   : ", numres.size)
    #print("Number filtered data: ", numres.size - numres[masked].size)
    #print("Percentage kept data: ", 1 - (numres.size - numres[masked].size) / numres.size)
    #print("Average numres: ", average_numres)

    return (average_numres, median_numres, number_filtered_data, percentage_filtered_data)


different_tol = np.ones(shape=(5,9))
for i in range(len(different_tol)):
    for j in range(1, len(different_tol[0]) + 1):
        different_tol[i,j - 1] = j * 10**i * 1.e-6

different_tol      = different_tol.flatten()
average_numres_tol = np.zeros_like(different_tol)
median_numres_tol  = np.zeros_like(different_tol)
size_sample        = np.zeros_like(different_tol)
percentage_sample  = np.zeros_like(different_tol)

for i, tol in enumerate(different_tol):
    average_numres_tol[i],median_numres_tol[i],size_sample[i],percentage_sample[i] = calcRes(tol)
    print("\r{0:3.1f}%".format((i + 1) / different_tol.size * 100), end="")
    
fig = plt.figure(figsize=(18,12))
ax1  = fig.add_subplot(1, 3, 1)
ax2  = fig.add_subplot(1, 3, 2)
ax3  = fig.add_subplot(1, 3, 3)

ax1.plot(different_tol, average_numres_tol, marker="o",color="C0", label="Average")
ax1.plot(different_tol, median_numres_tol, marker="o",color="C1", label="Median")
ax2.plot(different_tol, size_sample, marker="o")
ax3.plot(different_tol, percentage_sample, marker="o")
ax1.legend()


ax1.set_ylabel(r"$ \eta_\mathrm{num, 0} $")
ax2.set_ylabel(r"Sample Size")
ax3.set_ylabel(r"Percentage Filtered vs Unfiltered Data")
ax1.set_xscale("log")
ax1.set_ylim(1.e-2,1.e1)
ax1.set_yscale("log")
ax2.set_xscale("log")
ax3.set_xscale("log")
ax3.set_ylim(0, 100)

for ax in [ax1, ax2, ax3]:
    ax.set_xlim(min(different_tol), max(different_tol))
    ax.set_xlabel(r"$\delta$")

output_pdf_folder = os.path.join(path_data, "pdf")
output_txt_folder = os.path.join(path_data, "txt")

if not os.path.isdir(output_pdf_folder): os.makedirs(output_pdf_folder)
if not os.path.isdir(output_txt_folder): os.makedirs(output_txt_folder)

np.savetxt(os.path.join(output_txt_folder, "tolerance.txt")        , different_tol            )
np.savetxt(os.path.join(output_txt_folder, "average_numres_it{0:04d}.txt".format(int(user_index)))   , average_numres_tol       )
np.savetxt(os.path.join(output_txt_folder, "median_numres_it{0:04d}.txt".format(int(user_index)))    , median_numres_tol        )
np.savetxt(os.path.join(output_txt_folder, "size_sample_it{0:04d}.txt".format(int(user_index)))      , size_sample              )
np.savetxt(os.path.join(output_txt_folder, "percentage_sample_it{0:04d}.txt".format(int(user_index))), percentage_sample        )

fig.subplots_adjust(wspace=0.2)
fig.savefig(os.path.join(path_data, "pdf/statistics_it{0:04d}.pdf".format(int(user_index))))
plt.show()
