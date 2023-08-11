import numpy as np
import os
import matplotlib
import matplotlib.pyplot as plt

class Plot1D:
    def __init__(self, path_data, path_object, x, y, variable, default_settings):
        self.path_data      = path_data
        self.x              = x
        self.y              = y
        self.dict_dft       = default_settings
        self.variable       = variable
        self.path_object    = path_object

        self.plot()

    def plot(self):
        png_path            = self.path_object.createDir(self.path_data, "png", self.variable, 1)
        pdf_path            = self.path_object.createDir(self.path_data, "pdf", self.variable, 1)

        fig = plt.figure(figsize=self.dict_dft["figsize"])
        ax  = fig.add_subplot()

        # --- Create a colour gradient along the line 
        xy = np.column_stack([self.x / 3600.0, self.y])
        zipped_xy = zip(xy[:-1], xy[1:])
        z = np.linspace(0, 1, len(self.x))

        colour1 = "black"
        colour2 = "black"
        cmap = customCMAP(colour1, colour2)

        lc = matplotlib.collections.LineCollection(zipped_xy, array=z, cmap=cmap)
        ax.add_collection(lc)
        # ---

        ax.set_xlim(0.0001, np.max(self.x)/3600.0)
        ax.set_ylim(0.0, 1e14)
        
        ax.set_xlabel(r"$t$ [h]")
        ax.set_ylabel(r"$M$ [g]")
        changeColourAxes(ax, "black")

    
        output_file_png = os.path.join(png_path, "prominence.png")
        output_file_pdf = os.path.join(pdf_path, "prominence.pdf")

        fig.savefig(output_file_png, transparent=True, bbox_inches="tight")
        fig.savefig(output_file_pdf, transparent=True, bbox_inches="tight")

        plt.close()

def changeColourAxes(ax, colour):
    # Axes spines
    ax.spines['bottom'].set_color(colour)
    ax.spines['top'].set_color(colour) 
    ax.spines['right'].set_color(colour)
    ax.spines['left'].set_color(colour)
    
    # Ticks
    ax.tick_params(axis='both', colors=colour)
    ax.tick_params(axis='both', colors=colour)

    # Labels
    ax.yaxis.label.set_color(colour)
    ax.xaxis.label.set_color(colour)

def customCMAP(colour1, colour2):
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("", ["#F2AF0E", "#F10E0C"])
    return cmap
