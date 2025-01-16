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
    
    def makePlot(self, image_dir):
        # Loading the data        
        variable    = self.dict_arg["slice_scalar"]
        unit_length = float(self.dat.ds.length_unit)
        x_dat        = self.dat.full_ad["x"] / unit_length
        y_dat        = self.dat.full_ad["y"] / unit_length
        data        = self.dat.full_ad[variable]
        label       = variable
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
        c = ax.tricontourf(x_dat, y_dat, data, levels=levels, cmap="Spectral", vmin=vmin, vmax=vmax, extend="both")
        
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
                x_sl = data_dict_sl[j]["x"]
                y_sl = data_dict_sl[j]["y"]
                ax.plot(x_sl, y_sl, linewidth=0.3, color="black")

            
        # Save
        ax.set_xlabel("$x$ [Mm]")
        ax.set_ylabel("$y$ [Mm]")
        ax.set_aspect("equal")
        ax.set_xlim(np.min(x_dat), np.max(x_dat))
        ax.set_ylim(0,np.max(y_dat))

        variable_output_path = os.path.join(image_dir, variable)
        if not os.path.isdir(variable_output_path): os.makedirs(variable_output_path)
        fig.savefig(os.path.join(variable_output_path, "data{0:04d}".format(self.index)), bbox_inches="tight")
        
        if self.dict_arg["screenshot"] is None: plt.show()
        plt.close()

