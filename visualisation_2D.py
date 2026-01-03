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
from scipy.interpolate import griddata
import copy
import matplotlib as mpl
from matplotlib.ticker import MultipleLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable, AxesGrid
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

    def makeVectors(self, boundaries):
        Nx1 = self.dict_dft["Nx1vec"]
        Nx2 = self.dict_dft["Nx2vec"]
        
        x1_array = np.linspace(boundaries[0, 0], boundaries[0, 1], Nx1)
        x2_array = np.linspace(boundaries[1, 0], boundaries[1, 1], Nx2)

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

    def makePlot(self, variable_index, image_dir):
        # Loading the data        
        variable        = self.dict_arg["slice_scalar"][variable_index]
        variable_slclim = None
        user_settings   = self.dict_dft

        if self.dict_arg["slclim"] is not None: variable_slclim = self.dict_arg["slclim"][variable_index]
        if self.dict_arg["alter_def_stgs"]: user_settings = self.alter_default_settings(variable)

        unit_length     = float(self.dat.ds.length_unit)
        x1_dat           = np.array(self.dat.full_ad["x"] / unit_length)
        x2_dat           = np.array(self.dat.full_ad["y"] / unit_length)

        boundaries     = self.dat.getBoundariesCuttedGrid()
        boundaries_vec = self.dat.getBoundariesCuttedGrid()
        boundaries_vec[:, 0] += self.dat.calcSmallestDifferential() / 2. 
        boundaries_vec[:, 1] -= self.dat.calcSmallestDifferential() / 2.

        data            = np.array(self.dat.full_ad[variable])
        label           = r"{0:s} [{1:s}]".format(variable, self.dat.getUnit(variable))
        if variable == "ce":        label = r"Compressional Energy Rate [code]"
        elif variable == "divS":    label = r"Poynting Energy Rate [code]"
        elif variable == "oh":      label = r"Ohmic Heating Rate [code]"
        elif variable == "gw":      label = r"Gravity Energy Rate [code]"
        elif variable == "tc":      label = r"Thermal Conduction [code]"
        elif variable == "pmag2min":label = r"$-\partial_y (B^2/ 2)$ [code]"
        elif variable == "Lambda":  label = r"Radiative Cooling Rate [code]"
        elif variable == "H":       label = r"Background Heating Rate [code]"
        if self.dict_arg["log"]: 
            data  = np.log10(data)
            label           = r"$\log \,$ {0:s} [{1:s}]".format(variable, self.dat.getUnit(variable))

        # Figure Settings
        fig = plt.figure(figsize=(8, 24))
        ax  = fig.add_subplot()


        vmin = np.round(float(np.min(data)), 5)
        vmax = np.round(float(np.max(data)), 5)
        if (variable_slclim is not None): 
            vmin = variable_slclim[0]
            vmax = variable_slclim[1]

        if vmin == vmax: 
            vmin = vmin - 1.e-5
            vmax = vmin + 1.e-5

        levels = np.linspace(vmin, vmax, 1024)
        c = ax.tripcolor(x1_dat, x2_dat, data, vmin=vmin, vmax=vmax, cmap=user_settings["cmap_slice"])#, levels=levels, cmap=user_settings["cmap_slice"], vmin=vmin, vmax=vmax, extend="both")

        if user_settings["wireframe_slice"]: ax.triplot(x1_dat, x2_dat, color=user_settings["wireframe_color"], linewidth=0.1)
       
        # colorbar 
        # create an axes on the right side of ax. The width of cax will be 5%
        # of ax and the padding between cax and ax will be fixed at 0.05 inch.
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        test = fig.colorbar(c, ax=ax, cax=cax, label=label, ticks=np.linspace(vmin,vmax, 6), format=user_settings["colorbar_slice_label_format"])
       
        # Streamlines
        if self.dict_arg["plot_streamlines"]:
            slData         = sl.Streamlines(self.pathObject, self.index, user_settings)
            data_dict_sl   = slData.retrieveStreamLines()
            for j in range(len(data_dict_sl)):
                x1_sl = data_dict_sl[j]["x"]
                x2_sl = data_dict_sl[j]["y"]

                linewidth = user_settings["streamlines_linewidth"]
                if j >= 2*88-1: 
                    linewidth = 6 * linewidth
                    ax.scatter(x1_sl[0], x2_sl[0], marker="x", s=100, color="white", zorder=10)
                    ax.plot(x1_sl, x2_sl, linewidth=linewidth, color="black")

                ax.plot(x1_sl, x2_sl, linewidth=user_settings["streamlines_linewidth"], color=user_settings["color_streamlines"])
    
        if self.dict_arg["plot_vector"]: 
            X1, X2, V1, V2 = self.makeVectors(boundaries_vec)
            ax.quiver(X1, X2, V1, V2, units="xy")

        # Save
        #ax.set_title("t = {0:6.0f} {1:s}".format(self.dat.getTime(), self.dat.getUnit("time")), fontsize=user_settings["fontsize_title"])
        ax.set_title("t = {0:6.1f} {1:s}".format(self.dat.getTime() * 8.5873143947605932 / 60.0, "min"), fontsize=user_settings["fontsize_title"]) #DION
        ax.set_xlabel("$x$ [Mm]")
        ax.set_ylabel("$y$ [Mm]")
        ax.set_aspect("equal")
        ax.set_xlim(*boundaries[0,:])
        ax.set_ylim(*boundaries[1,:])

        file_name = "data{0:04d}.png".format(self.index)
        if self.dict_arg["frc_origin"]:
            file_name = "frc_data{0:04d}.png".format(self.index)
            radius_window   = 50.0
            coordinates_frc = self.getFRC()

            ymin_frc = coordinates_frc[1] - radius_window
            ymax_frc = coordinates_frc[1] + radius_window

            if coordinates_frc[1] < radius_window:
                ymin_frc = 0
                ymax_frc = 2. * radius_window

            elif coordinates_frc[1] + radius_window >= boundaries[1,1]:
                ymin_frc = boundaries[1,1] - 2. * radius_window
                ymax_frc = boundaries[1,1]
        
            ax.set_ylim(ymin_frc, ymax_frc)
            ax.set_yticks(np.arange(25 * np.ceil(ymin_frc / 25), ymax_frc + 1, 25, dtype=int), minor=False)

        fig.savefig(os.path.join(image_dir, file_name), bbox_inches="tight")
        
        if self.dict_arg["screenshot"] is None: plt.show()
        plt.close()

    def getFRC(self):
        parent_path = os.path.dirname(self.pathObject.path)
        seedPoints_folder = os.path.join(parent_path, "seedPoints")
        seedPoints_index  = os.path.join(seedPoints_folder, "seedPoints{0:04d}.txt".format(self.index))

        data_seedPoints   = np.loadtxt(seedPoints_index, skiprows=1)

        coordinates_frc   = data_seedPoints[-1]

        return coordinates_frc
    
    def alter_default_settings(self, variable):
        new_settings = copy.deepcopy(self.dict_dft)
        if variable == "Te":
            new_settings["cmap_slice"] = "Spectral_r"

        elif variable == "rho":
            new_settings["cmap_slice"] = "magma"
            #new_settings["color_streamlines"] = "#38B400"

        elif variable == "p":
            new_settings["cmap_slice"] = "viridis"

        elif variable == "btot":
            new_settings["cmap_slice"] = "RdYlGn"

        elif variable == "netheat":
            new_settings["colorbar_slice_label_format"] = "%.0e"
            new_settings["cmap_slice"] = "seismic"

        elif variable == "schlieren":
            new_settings["cmap_slice"] = "binary"

        elif variable == "j":
            new_settings["cmap_slice"] = "afmhot"

        return new_settings
