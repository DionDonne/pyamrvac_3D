import numpy as np
import matplotlib.pyplot as plt
import filehandling as fh
import datprocessing as dp
import jsonprocessing as jp
import matplotlib.animation as animation
import streamlines as sl
import os
import matplotlib

default_settings_path   = "defaultSettings.json"
default_settings        = jp.JSON(default_settings_path).json_dict

def main():
    path        = "/volume2/scratch/diond/amrvac/tests/levitation_condensation_3D/model_candidate/data"
    #path        = "~/numerical/amrvac/tests/levitation_condensation_3D/data/default_lowres"
    anim_path   = os.path.join(path, "png/1D/anim")
    variable    = "net_heat"

    if not os.path.isdir(anim_path): os.mkdir(anim_path)
    index           = 0
    pathObject      = fh.Path(path)


    txtFileList     = pathObject.getTxtFiles()
    txtFileList     = [file for file in txtFileList if "data_Blines_0" in file]
    datFiles        =  pathObject.getDatFiles()
    N_lines         = 90
    t_array         = np.arange(0., len(txtFileList)) * 8.5 * 20
    net_loss_array  = np.ones(shape=(len(t_array), N_lines), dtype=float) * np.nan

    for index in range(len(txtFileList)):
        print("Processing index ", index)
        slData                          = sl.Streamlines(pathObject, index)
        vertices, lines, data_dict      = slData.retrieveStreamLines()
        slData.addCustomVariables(data_dict)

        datFilePath                     = pathObject.getFileFromIndex(index)[0]
        datFile                         = dp.Dat(datFilePath, None, default_settings)
        t_array[index]                  = datFile.ds.current_time * 8.5 / 3600

        lines_npoints_indices           = slData.dissectLinesArray()
        data_seeds_indices              = slData.dissectDataDict()
        N_lines_nonzero                 = int(len(data_seeds_indices) / 2)
        for index_sl in range(N_lines_nonzero - 1):
            index_sl_line1              = 2 * index_sl
            index_sl_line2              = 2 * index_sl + 1
            index_lines_npoints_line1   = lines_npoints_indices[index_sl_line1]
            index_lines_npoints_line2   = lines_npoints_indices[index_sl_line2]
            
            npoints_line1               = lines[index_lines_npoints_line1]
            npoints_line2               = lines[index_lines_npoints_line2]

            if (npoints_line1 != 0) and (npoints_line2 != 0):
                index_data_line1_start  = data_seeds_indices[index_sl_line1]            
                index_data_line2_start  = data_seeds_indices[index_sl_line2]
                index_data_line1_end    = data_seeds_indices[index_sl_line2]
                index_data_line2_end    = data_seeds_indices[index_sl_line2 + 1]

                min_sl1     = np.min(data_dict[variable][index_data_line1_start:index_data_line1_end])
                min_sl2     = np.min(data_dict[variable][index_data_line2_start:index_data_line2_end])

                net_loss_array[index][index_sl] = np.min([min_sl1, min_sl2]) * float(datFile.ad.ds.pressure_unit)

    print('Plotting the figure')
    plotFigure(t_array, net_loss_array, anim_path, N_lines)
    print('Done')
    
def plotFigure(t_array, net_loss_array, anim_path, N_lines):
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot()

    ax.set_xlabel(r"$t$ [h]")
    ax.set_ylabel(r"$\min(H - n^2 \Lambda)$ [erg cm$^{-3}$]")
    ax.set_xlim(0.0001, t_array[-1])
    ax.set_ylim(-4.e-3,4.e-3)
    ax.ticklabel_format(axis='y', style='sci', scilimits=(-3,-3))

    colour1 = "#F2AF0E"
    colour2 = "#F10E0C"
    cmap = customCMAP(colour1, colour2)
    changeColourAxes(ax, "black")

    N_points = len(t_array)
    T = 2.
    A = N_points / T
    t_array_norm    = t_array / t_array[-1] * T
    
    # x_array_smooth gives the indices of the t_array at time t
    x_array_smooth  = animationRate(t_array_norm, T, A)
    for i in range(0, N_points):
        index   = x_array_smooth[i]

        if index == 0: index = 1

        t_temp  = t_array[:index]
        net_loss_temp = net_loss_array[:index, :]

        # --- Create a colour gradient along all lines
        for index_line in range(N_lines):
            xy = np.column_stack([t_temp, net_loss_temp[:,index_line]])
            zipped_xy = zip(xy[:-1], xy[1:])
            z = np.linspace(0, 1, index + 1)

            lc = matplotlib.collections.LineCollection(zipped_xy, array=z, cmap=cmap)
            ax.add_collection(lc)
        # ---

        file_output = os.path.join(anim_path, "data{0:04d}.png".format(i))
        fig.savefig(file_output, dpi=400, transparent=True, bbox_inches="tight")

        for artist in plt.gca().lines + plt.gca().collections:
            artist.remove()
    plt.close()
    #plt.show()

# Smooth in- and out
def animationRate(t, T, A):
    omega = 2. * np.pi / T
    x     = -A / omega * np.cos(omega * t - np.pi/2.) + A * t
    return np.rint(x).astype(int)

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

main()
print('Done')