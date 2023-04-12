import numpy as np
import matplotlib.pyplot as plt
import filehandling as fh
import matplotlib.animation as animation
import streamlines as sl

def main():
    #path        = "/volume2/scratch/diond/amrvac/tests/levitation_condensation_3D/data/default_hll_weno5"
    path        = "~/numerical/amrvac/tests/levitation_condensation_3D/data/default_lowres"
    index       = 0
    pathObject  = fh.Path(path)

    fileList = pathObject.getTxtFiles()
    fileList = [file for file in fileList if "data_Blines_0" in file]
    N_lines        = 160
    t_array        = np.arange(0., len(fileList)) * 8.5
    net_loss_array = np.zeros(shape=(len(t_array), N_lines), dtype=float)

    for index in range(len(fileList)):
        print("Processing index ", index)
        slData                     = sl.Streamlines(pathObject, index)
        vertices, lines, data_dict = slData.retrieveStreamLines()
        slData.addCustomVariables(data_dict)

        for index_sl in range(N_lines):
            min_sl1 = np.min(data_dict["net_heat"][2*index_sl])
            min_sl2 = np.min(data_dict["net_heat"][2*index_sl + 1])
            net_loss_array[index][index_sl] = min(min_sl1, min_sl2)

    print('Plotting the figure')
    plotFigure(t_array, net_loss_array, N_lines)
    print('Done')
    
def plotFigure(t_array, net_loss_array, N_lines):
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot()

    #ax.plot(t_array, net_loss_array, color="C0", alpha=0.1)
    ax.set_xlabel(r"$t$ [s]")
    ax.set_ylabel(r"min($H - \Lambda$) [code units]")
    ax.set_xlim(0., t_array[-1])
    ax.set_ylim(-.8e-2, .8e-2)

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
        curves = ax.plot(t_temp, net_loss_temp, color="C0", alpha=0.1)
        fig.savefig("anim/data{0:04d}.png".format(i), dpi=400, transparent=False, bbox_inches="tight")

        for artist in plt.gca().lines + plt.gca().collections:
            artist.remove()
    plt.close()
    #plt.show()

# Smooth in- and out
def animationRate(t, T, A):
    omega = 2. * np.pi / T
    x     = -A / omega * np.cos(omega * t - np.pi/2.) + A * t
    return np.rint(x).astype(int)
main()
print('Done')