import os
import numpy             as np
import datprocessing     as dp
import filehandling      as fh
import texthandling      as th
import streamlines       as sl
import errorhandling     as eh
import matplotlib.pyplot as plt
import matplotlib        as mpl
import visualisation_2D  as vis2D
import sunpy
import copy
import sunpy.visualization.colormaps as cm
from matplotlib.ticker import MultipleLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable, AxesGrid
import yt
import sys


class Synthetic:
    def __init__(self, pathObject, dat, dict_arguments, default_settings, index):
        self.pathObject     = pathObject
        self.dat            = dat
        self.dict_arg       = dict_arguments
        self.dict_dft       = default_settings
        self.index          = index

        self.image_highres  = {}
        self.image_ires     = {}

        self.make_TRF()

    def create(self, image_dir_syn_fmt):
        # image is stored in the root rank, others are None
        for wavelength in self.dict_arg["wavelengths"]:
            self.process_highres_image(wavelength)
            if self.dict_arg["synthesise"]: self.visualiseSynthetic(wavelength, image_dir_syn_fmt, "highres")


            if self.dict_arg["ires"]: 
                self.process_lowres_image(wavelength)
                if self.dict_arg["synthesise"]: self.visualiseSynthetic(wavelength, image_dir_syn_fmt, "ires")


    def process_lowres_image(self, wavelength):
        highres_pixelsize   = np.array(self.dat.full_ad["dx"], dtype="d")
        highres_x           = np.array(self.dat.full_ad["x"],  dtype="d")
        highres_y           = np.array(self.dat.full_ad["y"],  dtype="d")

        resolution_ires     = np.flip(self.dat.ds.domain_dimensions[0:2])
        image_ires          = np.zeros(shape=resolution_ires, dtype="d")
        N_full              = len(self.image_highres[wavelength])  
        dx_ires             = float((self.dat.ds.domain_right_edge[0] - self.dat.ds.domain_left_edge[0]) / resolution_ires[1])
        boundaries          = self.dat.getBoundariesGrid()
        xmin                = boundaries[0, 0]
        ymax                = boundaries[1, 1]


        # Compute the weighted average of each pixel
        for index_highres in range(N_full):
            index_iresx = int( (highres_x[index_highres] - xmin) // dx_ires )
            index_iresy = int( (ymax - highres_y[index_highres]) // dx_ires )

            image_ires[index_iresy, index_iresx] += self.image_highres[wavelength][index_highres] * highres_pixelsize[index_highres]**2


        self.image_ires[wavelength] = image_ires / dx_ires**2


    def process_highres_image(self, wavelength):
        Tarray              = np.array(self.dat.full_ad["Te"], dtype=float)
        rhoarray            = np.array(self.dat.full_ad["rho"], dtype=float)

        self.image_highres[wavelength] = self.createSynthetic(Tarray, rhoarray, wavelength)

    def visualiseSynthetic(self, wavelength, image_dir_syn_fmt, resolution):
        boundaries_full         = self.dat.getBoundariesGrid()
        xmin_full, xmax_full    = boundaries_full[0, :]
        ymin_full, ymax_full    = boundaries_full[1, :]

        boundaries_user         = self.dat.getBoundariesCuttedGrid()
        xmin_cut, xmax_cut     = boundaries_user[0, :]
        ymin_cut, ymax_cut     = boundaries_user[1, :]
    

        sdoaiacmap  = mpl.colormaps['sdoaia{0:d}'.format(wavelength)]

        user_settings = self.dict_dft
        if self.dict_arg["alter_def_stgs"]: user_settings = self.alter_default_settings(wavelength)
        
        # Settings depending on LOS
        fig         = plt.figure(figsize=(8, 24))
        ax          = fig.add_subplot()

        X, Y        = None, None
        Z           = self.image_highres[wavelength]
        if resolution == "ires": Z = self.image_ires[wavelength]

        c           = None
        colorlabel  =  r"DN s$^{-1}$"

        # Color bar
        vmin        = np.min(Z)
        vmax        = np.max(Z)

        if wavelength == 131:
            vmin  = 5.0e-11
            vmax  = 2.0e-8

        elif wavelength == 171:
            vmin = 8.e-10
            vmax = 7.e-7

        elif wavelength == 193:
            vmin = 0.05e-7
            vmax = 1.3e-7

        elif wavelength == 304:
            vmin = 0.0e-10
            vmax = 2.0e-9


        if self.dict_arg["log"] or self.dict_arg["alter_def_stgs"]: 
            if self.dict_arg["log"] or user_settings["log"]:
                Z[Z < 1.e-99]   = 1.e-99
                Z               = np.log10(Z)
                vmin            = np.log10(vmin)
                vmax            = np.log10(vmax)
                colorlabel      = r"$\log \,$ DN s$^{-1}$"

        # Data
        if resolution == "highres":
            X       = self.dat.full_ad["x"]
            Y       = self.dat.full_ad["y"]

            c = ax.tripcolor(X, Y, Z, cmap=sdoaiacmap, vmin=vmin, vmax=vmax)

        else:    
            c = ax.imshow(Z, cmap=sdoaiacmap, vmin=vmin, vmax=vmax, extent=(xmin_full, xmax_full, ymin_full, ymax_full))


        x_label            = r"$x \ [\mathrm{Mm}]$"
        y_label            = r"$y \ [\mathrm{Mm}]$"
        ax.xaxis.set_minor_locator(MultipleLocator(5))
        ax.xaxis.set_major_locator(MultipleLocator(10))
        ax.yaxis.set_minor_locator(MultipleLocator(5))
        ax.yaxis.set_major_locator(MultipleLocator(25))

        #ax.set_title("t = {0:6.0f} {1:s}".format(self.dat.getTime(), self.dat.getUnit("time")), fontsize=user_settings["fontsize_title"])+
        ax.set_title("t = {0:6.1f} {1:s}".format(self.dat.getTime() * 8.58 / 60., "min"), fontsize=user_settings["fontsize_title"])

        ax.tick_params(axis="both")
        ax.set_aspect('equal')
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)

        ax.set_xlim(xmin_cut, xmax_cut)
        ax.set_ylim(ymin_cut, ymax_cut)

        # colorbar 
        # create an axes on the right side of ax. The width of cax will be 5%
        # of ax and the padding between cax and ax will be fixed at 0.05 inch.
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.1)
        cbar = fig.colorbar(c, ax=ax, cax=cax, label=colorlabel, ticks=np.linspace(vmin, vmax, 6)) 

        file_name = "data{0:04d}.png".format(self.index)
        if self.dict_arg["frc_origin"]:
            vis2DObject     = vis2D.TwoD(self.pathObject, self.dat, self.dict_arg, user_settings, index=self.index, quant=None)
            file_name       = "frc_data{0:04d}.png".format(self.index)
            radius_window   = 50.0
            coordinates_frc = vis2DObject.getFRC()

            ymin_frc = coordinates_frc[1] - radius_window
            ymax_frc = coordinates_frc[1] + radius_window

            if ymax_cut < 2 * radius_window:
                ymin_frc = 0
                ymax_frc = ymax_cut

            elif coordinates_frc[1] < radius_window:
                ymin_frc = 0
                ymax_frc = 2. * radius_window

            elif coordinates_frc[1] + radius_window >= ymax_cut:
                ymin_frc = ymax_cut - 2. * radius_window
                ymax_frc = ymax_cut

            ax.set_ylim(ymin_frc, ymax_frc)
            ax.set_yticks(np.arange(25 * np.ceil(ymin_frc / 25), ymax_frc + 1, 25, dtype=int), minor=False)


        """
         # Streamlines
        if self.dict_arg["plot_streamlines"]:
            slData         = sl.Streamlines(self.pathObject, self.index, user_settings)
            data_dict_sl   = slData.retrieveStreamLines()
            for j in range(len(data_dict_sl)):
                x1_sl = data_dict_sl[j]["x"]
                x2_sl = data_dict_sl[j]["y"]

                linewidth = user_settings["streamlines_linewidth"]
                if j >= 2*88-1: 
                    linewidth = 4 * linewidth
                    ax.scatter(x1_sl[0], x2_sl[0], s=10, color="C1")

                ax.plot(x1_sl, x2_sl, linewidth=linewidth, color=user_settings["color_streamlines"])
        """
            
        output_path = image_dir_syn_fmt.format(resolution, wavelength)
        fig.savefig(os.path.join(output_path, file_name), bbox_inches="tight")
        plt.close()

    def interpolate(self, x_val, x_vec, y_vec):
        x0, x1  = x_vec
        y0, y1  = y_vec

        delta_x = x1 - x0
        delta_y = y1 - y0

        if delta_x == 0: return y1
            
        y_val   = delta_y / delta_x * (x_val - x0) + y0
        return y_val

    # Input is log10 temperature
    def TRF_along_ray(self,T_ray, wavelength):
        N_points       = len(T_ray)
        result         = np.zeros(N_points)
        
        for i in range(N_points):
            T_element  = T_ray[i]
            if T_element < self.TRF["T"][0] or T_element > self.TRF["T"][-1]: continue
                
            index_low  = max(0, np.argmax(self.TRF["T"] > T_element) - 1)
            index_high = min(index_low + 1, len(self.TRF["T"]))

            T_vec   = np.array([self.TRF["T"][index_low], self.TRF["T"][index_high]])
            TRF_vec = np.log10([self.TRF[wavelength][index_low], self.TRF[wavelength][index_high]])

            result[i] = 10**self.interpolate(T_element, T_vec, TRF_vec)

        return result

    def make_TRF(self):
        TRF = {}
        TRF["T"] = np.array([  4. ,  4.05, 4.1,  4.15, 4.2,  4.25, 4.3,  4.35, 
                            4.4,  4.45, 4.5,  4.55, 4.6,  4.65, 4.7,  4.75, 
                            4.8,  4.85, 4.9,  4.95, 5. ,  5.05, 5.1,  5.15, 
                            5.2,  5.25, 5.3,  5.35, 5.4,  5.45, 5.5,  5.55, 
                            5.6,  5.65, 5.7,  5.75, 5.8,  5.85, 5.9,  5.95, 
                            6. ,  6.05, 6.1,  6.15, 6.2,  6.25, 6.3,  6.35, 
                            6.4,  6.45, 6.5,  6.55, 6.6,  6.65, 6.7,  6.75, 
                            6.8,  6.85, 6.9,  6.95, 7. ,  7.05, 7.1,  7.15, 
                            7.2,  7.25, 7.3,  7.35, 7.4,  7.45, 7.5,  7.55, 
                            7.6,  7.65, 7.7,  7.75, 7.8,  7.85, 7.9,  7.95, 
                            8. ,  8.05, 8.1,  8.15, 8.2,  8.25, 8.3,  8.35, 
                            8.4,  8.45, 8.5,  8.55, 8.6,  8.65, 8.7,  8.75, 
                            8.8,  8.85, 8.9,  8.95, 9.])

        TRF[94]   = np.array([ 4.25022959e-37, 4.35880298e-36, 3.57054296e-35, 2.18175426e-34,  
                            8.97592571e-34, 2.68512961e-33, 7.49559346e-33, 2.11603751e-32, 
                            5.39752853e-32, 1.02935904e-31, 1.33822307e-31, 1.40884290e-31, 
                            1.54933156e-31, 2.07543102e-31, 3.42026227e-31, 6.31171444e-31, 
                            1.16559416e-30, 1.95360497e-30, 2.77818735e-30, 3.43552578e-30, 
                            4.04061803e-30, 4.75470982e-30, 5.65553769e-30, 6.70595782e-30, 
                            7.80680354e-30, 8.93247715e-30, 1.02618156e-29, 1.25979030e-29, 
                            1.88526483e-29, 3.62448572e-29, 7.50553279e-29, 1.42337571e-28, 
                            2.37912813e-28, 3.55232305e-28, 4.84985757e-28, 6.20662827e-28, 
                            7.66193687e-28, 9.30403645e-28, 1.10519802e-27, 1.25786927e-27, 
                            1.34362634e-27, 1.33185242e-27, 1.22302081e-27, 1.05677973e-27, 
                            9.23064720e-28, 8.78570994e-28, 8.02397416e-28, 5.87681142e-28, 
                            3.82272695e-28, 3.11492649e-28, 3.85736090e-28, 5.98893519e-28, 
                            9.57553548e-28, 1.46650267e-27, 2.10365847e-27, 2.79406671e-27, 
                            3.39420087e-27, 3.71077520e-27, 3.57296767e-27, 2.95114380e-27, 
                            2.02913103e-27, 1.13361825e-27, 5.13405629e-28, 2.01305089e-28, 
                            8.15781482e-29, 4.28366817e-29, 3.08701543e-29, 2.68693906e-29, 
                            2.51764203e-29, 2.41773103e-29, 2.33996083e-29, 2.26997246e-29, 
                            2.20316143e-29, 2.13810001e-29, 2.07424438e-29, 2.01149189e-29, 
                            1.94980213e-29, 1.88917920e-29, 1.82963583e-29, 1.77116920e-29, 
                            1.71374392e-29, 1.65740593e-29, 1.60214447e-29, 1.54803205e-29, 
                            1.49510777e-29, 1.44346818e-29, 1.39322305e-29, 1.34441897e-29, 
                            1.29713709e-29, 1.25132618e-29, 1.20686068e-29, 1.14226584e-29, 
                            1.09866413e-29, 1.05635524e-29, 1.01532444e-29, 9.75577134e-30, 
                            9.37102736e-30, 8.99873335e-30, 8.63860172e-30, 8.29051944e-30, 
                            7.95414793e-30])

        TRF[131]   = np.array([3.18403601e-37,   3.22254703e-36,   2.61657920e-35, 
                            1.59575286e-34,   6.65779556e-34,   2.07015132e-33, 
                            6.05768615e-33,   1.76074833e-32,   4.52633001e-32, 
                            8.57121883e-32,   1.09184271e-31,   1.10207963e-31, 
                            1.11371658e-31,   1.29105226e-31,   1.80385897e-31, 
                            3.27295431e-31,   8.92002136e-31,   3.15214579e-30, 
                            9.73440787e-30,   2.22709702e-29,   4.01788984e-29, 
                            6.27471832e-29,   8.91764995e-29,   1.18725647e-28, 
                            1.52888040e-28,   2.05082946e-28,   3.47651873e-28, 
                            8.80482184e-28,   2.66533063e-27,   7.05805149e-27, 
                            1.46072515e-26,   2.45282476e-26,   3.55303726e-26, 
                            4.59075911e-26,   5.36503515e-26,   5.68444094e-26, 
                            5.47222296e-26,   4.81119761e-26,   3.85959059e-26, 
                            2.80383406e-26,   1.83977650e-26,   1.11182849e-26, 
                            6.50748885e-27,   3.96843481e-27,   2.61876319e-27, 
                            1.85525324e-27,   1.39717024e-27,   1.11504283e-27, 
                            9.38169611e-28,   8.24801234e-28,   7.43331919e-28, 
                            6.74537063e-28,   6.14495760e-28,   5.70805277e-28, 
                            5.61219786e-28,   6.31981777e-28,   9.19747307e-28, 
                            1.76795732e-27,   3.77985446e-27,   7.43166191e-27, 
                            1.19785603e-26,   1.48234676e-26,   1.36673114e-26, 
                            9.61047146e-27,   5.61209353e-27,   3.04779780e-27, 
                            1.69378976e-27,   1.02113491e-27,   6.82223774e-28, 
                            5.02099099e-28,   3.99377760e-28,   3.36279037e-28, 
                            2.94767378e-28,   2.65740865e-28,   2.44396277e-28, 
                            2.28003967e-28,   2.14941419e-28,   2.04178995e-28, 
                            1.95031045e-28,   1.87011994e-28,   1.79777869e-28, 
                            1.73093957e-28,   1.66795789e-28,   1.60785455e-28, 
                            1.55002399e-28,   1.49418229e-28,   1.44022426e-28, 
                            1.38807103e-28,   1.33772767e-28,   1.28908404e-28, 
                            1.24196208e-28,   1.17437501e-28,   1.12854330e-28, 
                            1.08410498e-28,   1.04112003e-28,   9.99529904e-29, 
                            9.59358806e-29,   9.20512291e-29,   8.83009123e-29, 
                            8.46817043e-29,   8.11921928e-29])

        TRF[171]   = np.array([2.98015581e-42, 1.24696230e-40, 3.37614652e-39, 5.64103034e-38, 
                            5.20550266e-37, 2.77785939e-36, 1.16283616e-35, 6.50007689e-35, 
                            9.96177399e-34, 1.89586076e-32, 2.10982799e-31, 1.36946479e-30, 
                            6.27396553e-30, 2.29955134e-29, 7.13430211e-29, 1.91024282e-28, 
                            4.35358848e-28, 7.94807808e-28, 1.07431875e-27, 1.08399488e-27, 
                            9.16212938e-28, 7.34715770e-28, 6.59246382e-28, 9.13541375e-28, 
                            2.05939035e-27, 5.08206555e-27, 1.10148083e-26, 2.01884662e-26, 
                            3.13578384e-26, 4.14367719e-26, 5.36067711e-26, 8.74170213e-26, 
                            1.64161233e-25, 2.94587860e-25, 4.76298332e-25, 6.91765639e-25, 
                            9.08825111e-25, 1.08496183e-24, 1.17440114e-24, 1.13943939e-24, 
                            9.71696981e-25, 7.09593688e-25, 4.31376399e-25, 2.12708486e-25, 
                            8.47429567e-26, 3.17608104e-26, 1.95898842e-26, 1.98064242e-26, 
                            1.67706555e-26, 8.99126003e-27, 3.29773878e-27, 1.28896127e-27, 
                            8.51169698e-28, 7.53520167e-28, 6.18268143e-28, 4.30034650e-28, 
                            2.78152409e-28, 1.95437088e-28, 1.65896278e-28, 1.68740181e-28, 
                            1.76054383e-28, 1.63978419e-28, 1.32880591e-28, 1.00833205e-28, 
                            7.82252806e-29, 6.36181741e-29, 5.34633869e-29, 4.58013864e-29, 
                            3.97833422e-29, 3.49414760e-29, 3.09790940e-29, 2.76786227e-29, 
                            2.48806269e-29, 2.24823367e-29, 2.04016653e-29, 1.85977413e-29, 
                            1.70367499e-29, 1.56966125e-29, 1.45570643e-29, 1.35964565e-29, 
                            1.27879263e-29, 1.21016980e-29, 1.15132499e-29, 1.09959628e-29, 
                            1.05307482e-29, 1.01040261e-29, 9.70657096e-30, 9.33214234e-30, 
                            8.97689427e-30, 8.63761192e-30, 8.31149879e-30, 7.85162401e-30, 
                            7.53828281e-30, 7.23559452e-30, 6.94341530e-30, 6.66137038e-30, 
                            6.38929156e-30, 6.12669083e-30, 5.87346434e-30, 5.62943622e-30,  
                            5.39435202e-30])

        TRF[193]   = np.array([6.40066486e-32, 4.92737300e-31, 2.95342934e-30, 1.28061594e-29,  
                            3.47747667e-29, 5.88554792e-29, 7.72171179e-29, 9.75609282e-29, 
                            1.34318963e-28, 1.96252638e-28, 2.70163878e-28, 3.63192965e-28, 
                            5.28087341e-28, 8.37821446e-28, 1.39089159e-27, 2.31749718e-27, 
                            3.77510689e-27, 5.85198594e-27, 8.26021568e-27, 1.04870405e-26, 
                            1.25209374e-26, 1.47406787e-26, 1.77174067e-26, 2.24098537e-26, 
                            3.05926105e-26, 4.50018853e-26, 6.84720216e-26, 1.00595861e-25, 
                            1.30759222e-25, 1.36481773e-25, 1.15943558e-25, 1.01467304e-25, 
                            1.04092532e-25, 1.15071251e-25, 1.27416033e-25, 1.38463476e-25, 
                            1.47882726e-25, 1.57041238e-25, 1.69786224e-25, 1.94970397e-25, 
                            2.50332918e-25, 3.58321431e-25, 5.18061550e-25, 6.60405549e-25, 
                            6.64085365e-25, 4.83825816e-25, 2.40545020e-25, 8.59534098e-26, 
                            2.90920638e-26, 1.33204845e-26, 9.03933926e-27, 7.78910836e-27, 
                            7.29342321e-27, 7.40267022e-27, 8.05279981e-27, 8.13829291e-27, 
                            6.92634262e-27, 5.12521880e-27, 3.59527615e-27, 2.69617560e-27, 
                            2.84432713e-27, 5.06697306e-27, 1.01281903e-26, 1.63526978e-26, 
                            2.06759342e-26, 2.19482312e-26, 2.10050611e-26, 1.89837248e-26, 
                            1.66347131e-26, 1.43071097e-26, 1.21518419e-26, 1.02078343e-26, 
                            8.46936184e-27, 6.93015742e-27, 5.56973237e-27, 4.38951754e-27, 
                            3.38456457e-27, 2.55309556e-27, 1.88904224e-27, 1.38057546e-27, 
                            1.00718330e-27, 7.43581116e-28, 5.63562931e-28, 4.43359435e-28, 
                            3.63923535e-28, 3.11248143e-28, 2.75586846e-28, 2.50672237e-28, 
                            2.32419348e-28, 2.18325682e-28, 2.06834486e-28, 1.93497044e-28, 
                            1.84540751e-28, 1.76356504e-28, 1.68741425e-28, 1.61566157e-28, 
                            1.54754523e-28, 1.48249410e-28, 1.42020176e-28, 1.36045230e-28, 
                            1.30307965e-28])

        TRF[211]   = np.array([4.74439912e-42, 1.95251522e-40, 5.19700194e-39, 8.53120166e-38, 
                            7.72745727e-37, 4.04158559e-36, 1.64853511e-35, 8.56295439e-35, 
                            1.17529722e-33, 2.16867729e-32, 2.40472264e-31, 1.56418133e-30, 
                            7.20032889e-30, 2.65838271e-29, 8.33196904e-29, 2.26128236e-28, 
                            5.24295811e-28, 9.77791121e-28, 1.35913489e-27, 1.43957785e-27, 
                            1.37591544e-27, 1.49029886e-27, 2.06183401e-27, 3.31440622e-27, 
                            5.42497318e-27, 8.41100374e-27, 1.17941366e-26, 1.49269794e-26, 
                            1.71506074e-26, 1.71266353e-26, 1.51434781e-26, 1.36766622e-26, 
                            1.33483562e-26, 1.36834518e-26, 1.45829002e-26, 1.62575306e-26, 
                            1.88773347e-26, 2.22026986e-26, 2.54930499e-26, 2.80758138e-26, 
                            3.06176409e-26, 3.62799792e-26, 5.13226109e-26, 8.46260744e-26, 
                            1.38486586e-25, 1.86192535e-25, 1.78007934e-25, 1.16548409e-25, 
                            5.89293257e-26, 2.69952884e-26, 1.24891081e-26, 6.41273176e-27, 
                            4.08282914e-27, 3.26463328e-27, 2.76230280e-27, 2.08986882e-27, 
                            1.37658470e-27, 8.48489381e-28, 5.19304217e-28, 3.19312514e-28, 
                            2.02968197e-28, 1.50171666e-28, 1.39164218e-28, 1.42448821e-28, 
                            1.41714519e-28, 1.33341059e-28, 1.20759270e-28, 1.07259692e-28, 
                            9.44895400e-29, 8.29030041e-29, 7.25440631e-29, 6.33479483e-29, 
                            5.51563757e-29, 4.79002469e-29, 4.14990482e-29, 3.59384972e-29, 
                            3.12010860e-29, 2.72624742e-29, 2.40734791e-29, 2.15543565e-29, 
                            1.95921688e-29, 1.80682882e-29, 1.68695662e-29, 1.59020936e-29, 
                            1.50940886e-29, 1.43956179e-29, 1.37731622e-29, 1.32049043e-29, 
                            1.26771875e-29, 1.21803879e-29, 1.17074716e-29, 1.10507836e-29, 
                            1.06022834e-29, 1.01703080e-29, 9.75436986e-30, 9.35349257e-30, 
                            8.96744546e-30, 8.59527489e-30, 8.23678940e-30, 7.89144480e-30,  
                            7.55891138e-30])

        TRF[304]   = np.array([3.62695850e-32, 2.79969087e-31, 1.68340584e-30, 7.32681440e-30, 
                            1.99967770e-29, 3.41296785e-29, 4.55409104e-29, 5.94994635e-29, 
                            8.59864963e-29, 1.39787633e-28, 3.17701965e-28, 1.14474920e-27, 
                            4.44845958e-27, 1.54785841e-26, 4.70265345e-26, 1.24524365e-25, 
                            2.81535352e-25, 5.10093666e-25, 6.83545307e-25, 6.82110329e-25, 
                            5.66886188e-25, 4.36205513e-25, 3.29265688e-25, 2.49802368e-25, 
                            1.92527113e-25, 1.51058572e-25, 1.20596047e-25, 9.76884267e-26, 
                            7.89979266e-26, 6.18224289e-26, 4.67298332e-26, 3.57934505e-26, 
                            2.84535785e-26, 2.32853022e-26, 1.95228514e-26, 1.67880071e-26, 
                            1.47608785e-26, 1.32199691e-26, 1.20070960e-26, 1.09378177e-26, 
                            1.00031730e-26, 9.62434001e-27, 1.05063954e-26, 1.27267143e-26, 
                            1.45923057e-26, 1.36746707e-26, 1.03466970e-26, 6.97647829e-27, 
                            4.63141039e-27, 3.19031994e-27, 2.33373613e-27, 1.81589079e-27, 
                            1.48446917e-27, 1.26611478e-27, 1.12617468e-27, 1.03625148e-27, 
                            9.61400595e-28, 8.79016231e-28, 7.82612130e-28, 6.73762960e-28, 
                                5.59717956e-28, 4.53010243e-28, 3.65712196e-28, 3.00958686e-28, 
                            2.54011502e-28, 2.18102277e-28, 1.88736437e-28, 1.63817539e-28, 
                            1.42283147e-28, 1.23631916e-28, 1.07526003e-28, 9.36797928e-29, 
                            8.18565660e-29, 7.18152734e-29, 6.32523238e-29, 5.59513985e-29, 
                            4.96614048e-29, 4.42518826e-29, 3.95487628e-29, 3.54690294e-29, 
                            3.18953930e-29, 2.87720933e-29, 2.60186750e-29, 2.36011522e-29, 
                            2.14717806e-29, 1.95905217e-29, 1.79287981e-29, 1.64562262e-29, 
                            1.51489425e-29, 1.39876064e-29, 1.29496850e-29, 1.18665438e-29, 
                            1.10240474e-29, 1.02643099e-29, 9.57780996e-30, 8.95465151e-30, 
                            8.38950190e-30, 7.87283711e-30, 7.40136507e-30, 6.96804279e-30,  
                            6.56945323e-30])

        TRF[335] =   np.array([2.46882661e-32, 1.89476632e-31, 1.13216502e-30, 4.89532008e-30,  
                            1.32745970e-29, 2.25390335e-29, 3.00511672e-29, 3.96035934e-29, 
                            5.77977656e-29, 8.58600736e-29, 1.14083000e-28, 1.48644411e-28, 
                            2.15788823e-28, 3.51628877e-28, 6.12200698e-28, 1.08184987e-27, 
                            1.85590697e-27, 2.91679107e-27, 3.94405396e-27, 4.63610680e-27, 
                            5.13824456e-27, 5.66602209e-27, 6.30009232e-27, 7.03422868e-27, 
                            7.77973918e-27, 8.32371831e-27, 8.56724316e-27, 8.62601374e-27, 
                            8.13308844e-27, 6.53188216e-27, 4.55197029e-27, 3.57590087e-27, 
                            3.59571707e-27, 4.03502770e-27, 4.54366411e-27, 4.96914990e-27, 
                            5.24601170e-27, 5.39979250e-27, 5.43023669e-27, 5.26235042e-27, 
                            4.91585495e-27, 4.52628362e-27, 4.13385020e-27, 3.67538967e-27, 
                            3.39939742e-27, 3.81284533e-27, 5.02332701e-27, 6.19438602e-27, 
                            6.49613071e-27, 6.04010475e-27, 5.24664275e-27, 4.37225997e-27, 
                            3.52957182e-27, 2.76212276e-27, 2.08473158e-27, 1.50850518e-27, 
                            1.04602472e-27, 7.13091243e-28, 5.34289645e-28, 5.21079581e-28, 
                            6.22246365e-28, 6.99555864e-28, 6.29665489e-28, 4.45077026e-28, 
                            2.67046793e-28, 1.52774686e-28, 9.18061770e-29, 6.09116074e-29, 
                            4.48562572e-29, 3.59463696e-29, 3.05820218e-29, 2.70766652e-29, 
                            2.46144034e-29, 2.27758450e-29, 2.13331183e-29, 2.01537836e-29, 
                            1.91566180e-29, 1.82893912e-29, 1.75167748e-29, 1.68136168e-29, 
                            1.61615595e-29, 1.55481846e-29, 1.49643236e-29, 1.44046656e-29, 
                            1.38657085e-29, 1.33459068e-29, 1.28447380e-29, 1.23615682e-29, 
                            1.18963296e-29, 1.14478976e-29, 1.10146637e-29, 1.04039479e-29, 
                            9.98611410e-30, 9.58205147e-30, 9.19202009e-30, 8.81551313e-30, 
                            8.45252127e-30, 8.10224764e-30, 7.76469090e-30, 7.43954323e-30, 
                            7.12653873e-30])

        self.TRF = TRF

    def createSynthetic(self, T_array, rho_array, wavelength):
        dl          = 1.0
        n           = rho_array * self.dat.unit_list[2]
        logT        = np.log10(T_array * self.dat.unit_list[1])
        TRF_ray     = self.TRF_along_ray(logT, wavelength)

        image       = n**2 * TRF_ray * dl
        return image

    def filterRay(self,ray_object, r0, r1):
        T           = ray_object[:,2] 
        n           = ray_object[:,1]    

        n_lim       = 25.0
        T_lim       = 0.015 

        if (np.min(T) > T_lim): return ray_object

        T_mask      = T < T_lim
        if (np.max(n[T_mask]) < n_lim): return ray_object
        
        try:
            # LOS is in the negative direction from x1max. Search from prom closest to the image plane
            index_prom =  np.argwhere((n >= n_lim) & (T <= T_lim))[-1][0]
            data       = ray_object[index_prom :]

            return data

        except: 
            print("Error with following ray object:")
            print("r0: ", r0)
            print("r1: ", r1)
            sys.exit()

    def alter_default_settings(self, wavelength):
        new_settings = copy.deepcopy(self.dict_dft)
        if wavelength == 193:
            new_settings["color_streamlines"] ="#1447EB"
            new_settings["log"] = False
        
        else:
            new_settings["log"] = True
        return new_settings