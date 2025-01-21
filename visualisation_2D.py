import os
import json
import numpy             as np
import pyvista           as pv
import datprocessing     as dp
import filehandling      as fh
import texthandling      as th
import streamlines       as sl
import errorhandling     as eh
import matplotlib.pyplot as plt
import matplotlib as mpl
from mpl_toolkits.axes_grid1 import make_axes_locatable
import yt
#%matplotlib widget

class TwoD:
    # Arguments are:
    # -- dat (object): Dat object
    # -- pathObject (object): path object of the directory 
    # -- dict_arg (object): dictionary with user commands
    # -- dict_dft (object): dictionary with default settings 
    # -- index (int): index to specify whether multiple files need to be processed
    def __init__(self, pathObject, dat, dict_arguments, default_settings, index=-1, quant=None):
        self.mesh_vector    = None
        self.dat            = dat
        self.pathObject     = pathObject
        self.dict_arg       = dict_arguments
        self.dict_dft       = default_settings
        self.data_dict_sl   = None
        self.index          = -1
        self.quant          = quant

        # If multiple files are processed, index is provided as a class variable
        if all(dict_arguments["index"] == -1) or (dict_arguments["index"][0] < dict_arguments["index"][1]):
            self.index = index
        
        # If only one file has to be processed, it is in the dictionary
        else: self.index = dict_arguments["index"][0]

    def makeVectors(self, x1_range, x2_range):
        Nx1 = self.dict_dft["Nx1vec"]
        Nx2 = self.dict_dft["Nx2vec"]

        x1_array = np.linspace(x1_range[0], x1_range[1], Nx1)
        x2_array = np.linspace(x2_range[0], x2_range[1], Nx2)

        X1, X2 = np.meshgrid(x1_array, x2_array)

        vector_scalar_format = self.dict_arg["vector_scalar"] + "{0:d}"
        v1_string = vector_scalar_format.format(1)
        v2_string = vector_scalar_format.format(2)

        V1        = np.zeros_like(X1)
        V2        = np.zeros_like(X2)
        for j in range(Nx2):
            for i in range(Nx1):
                coordinate = np.array([x1_array[i], x2_array[j], 0.5], dtype=float) # In 2.5D, the last coordinate goes from 0 to 1
                ds_point   = self.dat.ds.point(coordinate)
                V1[j, i]   = float(ds_point[v1_string][0])
                V2[j, i]   = float(ds_point[v2_string][0])
        
        norm     = np.sqrt(V1**2 + V2**2) 
        if not self.dict_dft["uniform_length_vectors"]: norm = np.max(norm)

        V1   = V1 / norm
        V2   = V2 / norm
        return np.array([X1, X2, V1, V2])

    def makePlot(self, image_dir):
        # Loading the data        
        variable        = self.dict_arg["slice_scalar"]
        unit_length     = float(self.dat.ds.length_unit)
        x1_dat           = self.dat.full_ad["x"] / unit_length
        x2_dat           = self.dat.full_ad["y"] / unit_length

        x1_range         = np.array([np.min(x1_dat)*0.999, np.max(x1_dat)*1.001], dtype=float)
        x2_range         = np.array([np.min(x2_dat)*0.999, np.max(x2_dat)*1.001], dtype=float)

        data            = self.dat.full_ad[variable]
        label           = variable
        if self.dict_arg["log"]: 
            data  = np.log10(data)
            label = r"$\log \,$ {0:s}".format(variable)

        # Figure Settings
        fig = plt.figure(figsize=(4,12))
        ax  = fig.add_subplot()


        vmin = float(np.min(data))
        vmax = float(np.max(data))
        if (self.dict_arg["slclim"] is not None): 
            vmin = self.dict_arg["slclim"][0]
            vmax = self.dict_arg["slclim"][1]

        if (vmin == vmax): 
            vmin = -1.0
            vmax =  1.0

        levels = np.linspace(vmin, vmax, 1024)
        c = ax.tricontourf(x1_dat, x2_dat, data, levels=levels, cmap="Spectral", vmin=vmin, vmax=vmax, extend="both")
        
        # colorbar 
        # create an axes on the right side of ax. The width of cax will be 5%
        # of ax and the padding between cax and ax will be fixed at 0.05 inch.
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        fig.colorbar(c, ax=ax, cax=cax, label=label, ticks=np.linspace(vmin,vmax, 6))

        # Streamlines
        if self.dict_arg["plot_streamlines"]:
            slData         = sl.Streamlines(self.pathObject, self.index, self.dict_dft)
            data_dict_sl   = slData.retrieveStreamLines()
            for j in range(len(data_dict_sl)):
                x1_sl = data_dict_sl[j]["x"]
                x2_sl = data_dict_sl[j]["y"]
                ax.plot(x1_sl, x2_sl, linewidth=0.3, color="black")

          
        if self.dict_arg["plot_vector"]: 
            X1, X2, V1, V2 = self.makeVectors(x1_range, x2_range)
            ax.quiver(X1, X2, V1, V2)

        # Save
        ax.set_title("t = {0:0.1f} min".format(self.dat.getTime() / 60.0))
        ax.set_xlabel("$x$ [Mm]")
        ax.set_ylabel("$y$ [Mm]")
        ax.set_aspect("equal")
        ax.set_xlim(*x1_range)
        ax.set_ylim(*x2_range)

        variable_output_path = os.path.join(image_dir, variable)
        if not os.path.isdir(variable_output_path): os.makedirs(variable_output_path)
        fig.savefig(os.path.join(variable_output_path, "data{0:04d}".format(self.index)), bbox_inches="tight")
        
        if self.dict_arg["screenshot"] is None: plt.show()
        plt.close()

