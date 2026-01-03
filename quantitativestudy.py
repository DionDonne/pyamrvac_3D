import datprocessing as dp
import jsonprocessing as jp
import filehandling as hp
import numpy as np
import matplotlib.pyplot as plt
import streamlines as sl
import errorhandling as eh
import synthesise as syn
import json
import yt
import os
import matplotlib as mpl
from mpl_toolkits.axes_grid1 import make_axes_locatable, AxesGrid
import sunpy

data_folder_scalar      = "scalar"
data_folder_ray         = "ray"
json_name_format_ray    = "ray_{0:s}"
file_name_format_ray    = "ray_{0:04d}.txt"
file_name_format_scalar = "{0:s}_{1:s}.txt" 

class Quant:
    def __init__(self, dat, path_object, user_arguments, default_settings, output_dir, index):
        self.dat            = dat
        self.path_object    = path_object
        self.dict_dft       = default_settings
        self.output_dir     = output_dir
        self.dict_arg       = user_arguments
        self.index          = index


    # Calculate the asked ray or scalar
    def calculate(self, ray_name=None, ray_start=None, ray_end=None, scalar=None, data_type=None):
        data            = None
        file_name       = None
        folder_name     = None
        header          = None
        write_mode      = None
        dimension       = 1
    
        if ray_name is not None:
            if not self.path_object.JSONFileExists(ray_name, name_format=json_name_format_ray): self.writeRayJSON(ray_name, ray_start, ray_end)
            r0, r1      = self.retrieveRayEndPoints(ray_name)
            data        = self.calcRay(r0, r1)
            
            write_mode  = "w"
            file_name, folder_name, header  = self.fileDetails(ray_name)
            self.writeData(file_name, folder_name, data, dimension, header, write_mode)

        # Additional scalars
        if scalar is not None:
            if data_type == 'dt':
                if scalar == 'mass':            data = self.calcMass()
                elif scalar == 'mass_rate':     data = self.calcMassRates()
                elif scalar == 'energy':        data = self.calcEnergies()
                elif scalar == "evaporation":   data = self.calcEvaporation()
                elif scalar == "frinterior":    data = self.calcAverageFluxRopeInterior()
                elif scalar == "average_prom":  data = self.calcAverageProm()
                elif scalar == "xpoint":        data = self.calcAroundXPoint()
                elif scalar == "sizefr":        data = self.calcSizeFluxRope()
                elif scalar == "mfe":           data = self.calcMagneticFreeEnergy()

                file_name, folder_name, header = self.fileDetails(scalar=scalar, data_type=data_type)
                write_mode = 'a'

                if self.dict_arg["write_mode"] is not None: write_mode = self.dict_arg["write_mode"]
                self.writeData(file_name, folder_name, data, dimension, header, write_mode)

            elif data_type == 'sl':
                eh.Error().notImplemented()

            else:
                eh.Error().notImplemented()

    # Function to store and retrieve file specifics of the data.
    # Arguments are 
    # -- scalar (str): the variable of interest to quantify
    # -- data_type: "sl" (streamline) or "dt" (dat file)
    # Returns
    # -- [file_name, folder_name, header] (1x4 array)
    def fileDetails(self, ray_name=None, scalar=None,  data_type=None):
        time_type_full          = ""
        folder_name             = ""
        header                  = None
        file_name               = ""
    
        if ray_name is not None:
            file_name           = file_name_format_ray.format(self.index)
            folder_name         = "{0:s}/{1:s}".format(data_folder_ray, ray_name)

            variables           = self.dat.getAllFields()
            units               = self.dat.getAllUnits()
            n_variables         = len(variables)
            header              = []
            for i in range(n_variables):
                variable        = variables[i]
                unit            = units[i]
                header.append("{0:s} [{1:s}]".format(variable, unit))

        if scalar is not None:
            folder_name         = data_folder_scalar
            file_name           = file_name_format_scalar.format(data_type, scalar)
            if scalar == "mass":
                header              = np.array(["time [code]", "prominence (0.1) [g]", "prominence (0.05) [g]", "prominence (0.025) [g]","simulation [g]", "flux rope (-3.3) [g]", "flux rope (-3.2) [g]"], dtype=str)

            elif scalar == 'mass_rate':
                header              = np.array(["time [code]", "xmin_inflow [g/s]", "xmin_outflow [g/s]",
                                                            "xmax_inflow [g/s]", "xmax_outflow [g/s]",
                                                            "ymin_inflow [g/s]", "ymin_outflow [g/s]",
                                                            "ymax_inflow [g/s]", "ymax_outflow [g/s]",
                                                            "zmin_inflow [g/s]", "zmin_outflow [g/s]",
                                                            "zmax_inflow [g/s]", "zmax_outflow [g/s]"])
                
            elif scalar == 'energy':
                header              = np.array(["time [code]", "kinetic [code]", "potential [code]", "magnetic [code]", "div S [code]", "ohm [code]", "tc [code]", "ce [code]", "gw [code]"])

            elif scalar == "evaporation":
                header              = np.array(["time [code]", "averaged_171 [DN/S]", "averaged_304 [DN/S]", "average_density [code]", "average_temperature [code]", "average_H0 [code]", "average_Lambda [code]", "average_j [code]", "average_tc [code]", "average_ce [code]", "average_divS [code]", "average_gw [code]"])

            elif scalar == "frinterior":
                header              = np.array(["time [code]", "masked_area [code]", "averaged_rho [code]", "averaged_p [code]", "averaged_Te [code]", "averaged_btot [code]", "averaged_v2 [code]", "averaged_netheat [code]", "averaged_FLor [code]", "averaged_j [code]"])
                
            elif scalar == "average_prom":
                header              = np.array(["time [code]", "masked_area [code]", "averaged_rho [code]", "averaged_Te [code]", "prom_mass [code]"])

            elif scalar == "sizefr":
                header              = np.array(["time [code]", "valid_result", "y_min [code]", "y_max [code]", "delta_y [code]"])

            elif scalar == "mfe":
                header              = np.array(["time [code]", "potential [code]", "mfe [code]", "total energy [code]"])

        return [file_name, folder_name, header]

    def calcMass(self):
        data        = np.zeros(shape=(1, 7))
        time    = self.dat.getTime()

        unit_volume             = float(self.dat.ds.length_unit)**3

        # Prominence mass
        mass_prom               = np.zeros(3)
        for x, Tmax in enumerate([0.1, 0.05, 0.025]):
            cut_ad_prom             = self.dat.clipScalar(self.dat.full_ad, self.dict_dft["pm_variable"], 
                                            0, Tmax, self.dict_arg["amr_level"])
            
            if len(cut_ad_prom["x"]) != 0:
                volume_prom         = cut_ad_prom["cell_volume"]
                rho_prom            = cut_ad_prom["rho"] 
                mass_prom[x]        = self.trapezoidal(volume_prom, rho_prom) * self.dat.getUnitFactor("rho") * unit_volume

        # Entire simulation
        cut_ad_sim          = self.dat.full_ad
        rho_sim             = cut_ad_sim["rho"] 
        volume_sim          = cut_ad_sim["cell_volume"]
        mass_sim            = self.trapezoidal(volume_sim, rho_sim) * self.dat.getUnitFactor("rho") * unit_volume

        # Flux rope mass 
        mass_fr = np.zeros(2)
        if self.index == 219 or self.index == 263:
            for y, b3_max in enumerate([-3.3, -3.2]):
                cut_ad_fr           = self.dat.clipScalar(self.dat.full_ad, "b3", -100., b3_max, self.dict_arg["amr_level"])
                rho_fr              = cut_ad_fr["rho"]
                volume_fr           = cut_ad_fr["cell_volume"]
                mass_fr[y]         = self.trapezoidal(volume_fr, rho_fr) * self.dat.getUnitFactor("rho") * unit_volume
                
        data[0, :]  = np.array([time, *mass_prom, mass_sim, *mass_fr])
        
        return data

    def calcMassRates(self):
        data        = np.zeros(shape=(1,13))
        coordinates = ["x", "y", "z"]
        unit_length = float(self.dat.ds.length_unit)
        bounds      = np.array([[-15.0,  15.0],
                                [  5.0, 155.0],
                                [-95.0,  95.0]])
        unit_area   = unit_length**2

        data[0, 0]     = self.dat.getTime()

        for i, coordinate in enumerate(coordinates):

            # We are only interested in the xz-planes 
            if coordinate != "y": continue

            # Use correct coordinates to calculate surface element of each plane
            area_elements   = ["dx", "dy", "dz"]
            axis_dx         = 'd{0:s}'.format(coordinate)
            area_elements.remove(axis_dx)
            dx1, dx2        = area_elements
            uniform         = False
            variable_m_perp = "m{0:d}".format(i + 1)
            for j, bound in enumerate(bounds[i]):
                slice_data  = self.dat.getSliceArray(coordinate, bound, uniform, tolerance=0.01)
                
                # We only want rates related to condensations, not the entire plasma
                mask_condensations = slice_data["Te"] <= 0.1
                mask_condensations = mask_condensations
                
                if any(mask_condensations):
                    # slice_data is not perfectly at the y=c0 plane so we interpolate
                    axis            = i
                    m_perp          = self.interpolate_slice(variable_m_perp, coordinate, axis, axis_dx, bound, slice_data, mask=mask_condensations)

                    area            = np.array(slice_data[dx1][mask_condensations] * slice_data[dx2][mask_condensations])

                    # Trapezoidal
                    integrand       = np.array(m_perp)
                    mass_rate_code  = self.trapezoidal(area, integrand, return_array = True)
                    mass_rate       = mass_rate_code * self.dat.getUnitFactor("m2") 

                    mask_v2_inflow  = None
                    mask_v2_outflow = None

                    # Min boundary
                    if j == 0: 
                        mask_v2_inflow  = m_perp > 0.0e0
                        mask_v2_outflow = m_perp < 0.0e0
                    
                    # Max boundary
                    else: 
                        mask_v2_inflow  = m_perp < 0.0e0
                        mask_v2_outflow = m_perp > 0.0e0

                    mass_rate_replenish = +np.abs(np.sum(mass_rate[mask_v2_inflow]))

                    mass_rate_drained   = -np.abs(np.sum(mass_rate[mask_v2_outflow]))


                    data[0, (4*i) + 2*j + 1:(4*i) + 2*j + 3]  = np.array([mass_rate_replenish, mass_rate_drained])
            
        return data

    def calcEnergies(self):
        (["time [code]", "kinetic [code]", "potential [code]", "magnetic [code]", "div S [code]", "ohm [code]", "tc [code]", "ce [code]"])

        data        = np.zeros(shape=(1, 9))
        data[0, 0]  = self.dat.getTime() 

        surface     = self.dat.full_ad["dx"]**2
        delta_l     = 1.0
        vol         = surface * delta_l  # 2.5D
        #unit_energy = self.dat.full_ad.ds.pressure_unit * self.dat.full_ad.ds.length_unit**3

        mag_energy = np.sum(vol * self.dat.full_ad["btot"]**2 / 2.)
        kin_energy = np.sum(vol * self.dat.full_ad["rho"] * self.dat.full_ad["v"]**2 / 2.)
        pot_energy = np.sum(vol * self.dat.full_ad["e"])
        divS_tot   = np.sum(vol * self.dat.full_ad["divS"])
        tc_tot     = np.sum(vol * self.dat.full_ad["tc"])
        ce_tot     = np.sum(vol * self.dat.full_ad["ce"])
        ohm_tot    = 0.001 * np.sum(vol * self.dat.full_ad["j"]**2)

        data[0, 1:9] = np.array([kin_energy, pot_energy, mag_energy, divS_tot, ohm_tot, tc_tot, ce_tot]) #* unit_energy

        return data

    def calcAverageFluxRopeInterior(self):
        data              = np.zeros(shape=(1, 10))
        time              = self.dat.getTime()

        ad                = self.dat.full_ad
        data_x            = np.array(ad["x"], dtype=float)
        data_y            = np.array(ad["y"], dtype=float)
        data_rho          = np.array(ad["rho"], dtype=float)
        slData            = sl.Streamlines(self.path_object, self.index, self.dict_dft)
        data_dict_sl      = slData.retrieveStreamLines()
        index_separatrix  = 2*88 
        if (len(data_dict_sl[index_separatrix + 1]["x"]) > len(data_dict_sl[index_separatrix]["x"])): index_separatrix += 1
        x1_sep            = data_dict_sl[index_separatrix]["x"]
        x2_sep            = data_dict_sl[index_separatrix]["y"]
        index_frc         = 2*89
        x1_frc            = float(data_dict_sl[index_frc]["x"][0])
        x2_frc            = float(data_dict_sl[index_frc]["y"][0])

        ellipse_a         = float( np.max(x1_sep) ) - x1_frc
        ellipse_b         = float( np.max(x2_sep) ) - x2_frc


        # Fine tuning
        if "shear1" in self.path_object.path and self.index >= int(1570 / 2):
            ellipse_a         = 8.771953533000001
            ellipse_b         = 15.641599999999997

        elif "shear1.25" in self.path_object.path and self.index >= int(1528 / 2):
            ellipse_a         = 8.488673567
            ellipse_b         = 15.268955999999996

        elif "shear1.5" in self.path_object.path and self.index >= int(1372 / 2):
            ellipse_a         = 10.436896333
            ellipse_b         = 19.498762

        elif "shear2" in self.path_object.path and self.index >= int(1364 / 2):
            ellipse_a         = 10.958848667
            ellipse_b         = 21.659618999999992
        

        mask_ellipse    = ( (data_x - x1_frc) / ellipse_a)**2 + ((data_y - x2_frc) / ellipse_b)**2 < 1
        data_x_masked   = np.array(data_x[mask_ellipse])
        data_y_masked   = np.array(data_y[mask_ellipse])
        data_rho_masked = np.array(data_rho[mask_ellipse])

        def draw():
            fig = plt.figure(figsize = (8, 24))
            ax  = fig.add_subplot()

            vmin = 0
            vmax = 2
            colorlabel      = r"$n \ [10^9 \, \mathrm{cm}^{-3}]$" 
            c = ax.tripcolor(data_x, data_y, data_rho, cmap="magma", vmin=vmin, vmax=vmax)
            #c = ax.tripcolor(data_x_masked, data_y_masked, data_rho_masked, cmap="magma", vmin=vmin, vmax=vmax)

            ellipse = mpl.patches.Ellipse( (x1_frc, x2_frc), 2*ellipse_a, 2*ellipse_b, edgecolor="white", linestyle="--", facecolor="none") 
            ax.scatter(x1_frc, x2_frc, marker="x", color="white")
            ax.add_patch(ellipse)

            ax.set_xlim(-30, 30)
            ax.set_ylim(0, 200)
            #ax.set_ylim( x2_frc - 50, x2_frc + 50)
            x_label            = r"$x \ [\mathrm{Mm}]$"
            y_label            = r"$y \ [\mathrm{Mm}]$"
            
            ax.set_title("t = {0:6.0f} {1:s}".format(time, self.dat.getUnit("time")), fontsize=self.dict_dft["fontsize_title"])
            ax.tick_params(axis="both")
            ax.set_aspect('equal')
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)

            # colorbar 
            # create an axes on the right side of ax. The width of cax will be 5%
            # of ax and the padding between cax and ax will be fixed at 0.05 inch.
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.1)
            cbar = fig.colorbar(c, ax=ax, cax=cax, label=colorlabel, ticks=np.linspace(vmin, vmax, 6)) 

            linewidth = 4. * self.dict_dft["streamlines_linewidth"]
            #ax.plot(x1_sep, x2_sep, linewidth=linewidth, color="white")
            output_file = os.path.join( self.path_object.path, "txt/1D/scalar/png/frint_{0:04d}".format(self.index))
            fig.savefig( output_file, bbox_inches="tight", dpi=400)
            plt.close()

        draw()

        # Averaging
        data_area_masked    = np.array(ad["dx"][mask_ellipse])**2
        data_p_masked       = np.array(ad["p"][mask_ellipse])
        data_Te_masked      = np.array(ad["Te"][mask_ellipse])
        data_btot_masked    = np.array(ad["btot"][mask_ellipse])
        data_v2_masked      = np.array(ad["v2"][mask_ellipse])
        data_netheat_masked = np.array(ad["netheat"][mask_ellipse])
        data_FLor_masked    = np.array(ad["FLor"][mask_ellipse])
        data_j_masked       = np.array(ad["j"][mask_ellipse])

        print(len(data_netheat_masked[data_netheat_masked > 0]), len(data_netheat_masked[data_netheat_masked < 0]))

        masked_area         = np.sum(data_area_masked)
        average_rho         = np.sum(data_area_masked * data_rho_masked     ) / masked_area
        average_p           = np.sum(data_area_masked * data_p_masked       ) / masked_area
        average_Te          = np.sum(data_area_masked * data_Te_masked      ) / masked_area
        average_btot        = np.sum(data_area_masked * data_btot_masked    ) / masked_area
        average_v2          = np.sum(data_area_masked * data_v2_masked      ) / masked_area
        average_netheat     = np.sum(data_area_masked * data_netheat_masked ) / masked_area
        average_FLor        = np.sum(data_area_masked * data_FLor_masked    ) / masked_area
        average_j           = np.sum(data_area_masked * data_j_masked       ) / masked_area

        data[0, :]          = np.array([time, masked_area, average_rho, average_p, average_Te, average_btot, average_v2, average_netheat,average_FLor, average_j])

        return data

    def calcEvaporation(self):
        data        = np.zeros(shape=(1, 12))
        time        = self.dat.getTime()
        boundaries_full         = self.dat.getBoundariesGrid()
        xmin_full, xmax_full    = boundaries_full[0, :]
        ymin_full, ymax_full    = boundaries_full[1, :]
        

        # Streamline data
        slData            = sl.Streamlines(self.path_object, self.index, self.dict_dft)
        data_dict_sl      = slData.retrieveStreamLines()
        index_separatrix = 2*88 
        if (len(data_dict_sl[index_separatrix + 1]["x"]) > len(data_dict_sl[index_separatrix]["x"])): index_separatrix += 1
        x1_sep            = data_dict_sl[index_separatrix]["x"]
        x2_sep            = data_dict_sl[index_separatrix]["y"]
        index_frc         = 2*89
        x1_frc            = float(data_dict_sl[index_frc]["x"][0])
        x2_frc            = float(data_dict_sl[index_frc]["y"][0])

        # Synthetic data
        image_dir_syn_fmt       = os.path.join(self.path_object.path, "png/homemade_EUV/{0:s}/{1:d}")
        synObj            = syn.Synthetic(self.path_object, self.dat, self.dict_arg, self.dict_dft, self.index)
        synObj.create(image_dir_syn_fmt)

        data_171          = synObj.image_ires[171]
        data_304          = synObj.image_ires[304]
        data_rho          = self.dat.full_ad["rho"]
        data_H0           = self.dat.full_ad["H0"]
        data_lambda       = self.dat.full_ad["Lambda"]
        data_j            = self.dat.full_ad["j"]
        data_Te           = self.dat.full_ad["Te"]
        data_x            = self.dat.full_ad["x"]
        data_y            = self.dat.full_ad["y"] 
        data_dx           = self.dat.full_ad["dx"]
        data_tc           = self.dat.full_ad["tc"]
        data_ce           = self.dat.full_ad["ce"]
        data_divS         = self.dat.full_ad["divS"]
        data_gw           = self.dat.full_ad["gw"]
        prom_mask         = data_Te < 0.1

        y_prom_min        = 0.0
        y_prom_max        = 0.0
        y_prom_centre     = 0.0
        if any(prom_mask):
            y_prom_min        = float(np.min(data_y[prom_mask]))
            y_prom_max        = float(np.max(data_y[prom_mask]))
            y_prom_centre     = (y_prom_min + y_prom_max) / 2.

        # Find dx 
        resolution_ires   = np.flip(self.dat.ds.domain_dimensions[0:2])
        dx_ires           = float((self.dat.ds.domain_right_edge[0] - self.dat.ds.domain_left_edge[0]) / resolution_ires[1])

        # Dimensions of masked rectangle 
        growth_factor     = (np.max(x2_sep) - np.min(x2_sep)) / (46.7 - 18.0)
        index_onset_unreliable_separatrix = 764
        xmin_def          = -2.5
        xmax_def          = -xmin_def
        if (self.index >= index_onset_unreliable_separatrix) or (not any(prom_mask)):
            y_prom_centre     = 45.234375 + (x2_frc - 53.72396)
            y_prom_min        = y_prom_centre
            y_prom_max        = y_prom_centre
            growth_factor     = 1.
            xmin_def          = -4.5
            xmax_def          =  4.5

        x_ires_min        = xmin_def * growth_factor 
        x_ires_max        = xmax_def * growth_factor
        y_ires_min        = y_prom_centre - max(2.3, y_prom_centre - y_prom_min)
        y_ires_max        = y_prom_centre + max(2.3, y_prom_max - y_prom_centre)

        # Indexing of the masked rectangle
        x_index_ires_min  = int( (x_ires_min - xmin_full) // dx_ires)
        x_index_ires_max  = int( (x_ires_max - xmin_full) // dx_ires)
        
        # Image origin starts from the top left corner
        y_index_ires_min  = int( (ymax_full - y_ires_max) // dx_ires)
        y_index_ires_max  = int( (ymax_full - y_ires_min) // dx_ires)

    
        def draw(wavelength):
            ymax_full_index = ymax_full // dx_ires + 1
            xmin_plot = x_index_ires_min * dx_ires + xmin_full
            xmax_plot = x_index_ires_max * dx_ires + xmin_full
            ymin_plot = (ymax_full_index - y_index_ires_max) * dx_ires
            ymax_plot = (ymax_full_index - y_index_ires_min) * dx_ires

            sdoaiacmap  = mpl.colormaps['sdoaia{0:d}'.format(wavelength)]

            fig = plt.figure(figsize=(8, 24))
            ax  = fig.add_subplot()

            X, Y        = None, None
            Z           = synObj.image_ires[wavelength]
            colorlabel      = r"DN s$^{-1}$"
            c           = None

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
                vmin = 0.0e-8
                vmax = 3.5e-7

            elif wavelength == 304:
                vmin = 1.0e-10
                vmax = 5.0e-8

            """
            Z[Z < 1.e-99]   = 1.e-99
            Z               = np.log10(Z)
            vmin            = np.log10(vmin)
            vmax            = np.log10(vmax)
            colorlabel      = r"$\log \,$ DN s$^{-1}$"
            """
            
            c = ax.imshow(Z, cmap=sdoaiacmap, vmin=vmin, vmax=vmax, extent=(xmin_full, xmax_full, ymin_full, ymax_full))
            #ax.imshow(Z[y_index_ires_min:y_index_ires_max, x_index_ires_min:x_index_ires_max], cmap=sdoaiacmap, vmin=vmin, vmax=vmax, extent=(xmin_plot, xmax_plot, ymin_plot, ymax_plot), alpha=0.8, zorder=10)

            x_rect, y_rect = np.array([xmin_plot, ymin_plot])
            width_rect  = xmax_plot - xmin_plot
            height_rect = ymax_plot - ymin_plot

            rect = plt.Rectangle( (x_rect, y_rect), width_rect, height_rect, edgecolor="white", linestyle="--", facecolor="none") 
            ax.scatter(x1_frc, x2_frc, marker="x", color="white")
            ax.add_patch(rect)

            ax.set_xlim(-15, 15)
            ax.set_ylim( 0, 75)
            x_label            = r"$x \ [\mathrm{Mm}]$"
            y_label            = r"$y \ [\mathrm{Mm}]$"
            
            #ax.set_title("t = {0:6.0f} {1:s}".format(time, self.dat.getUnit("time")), fontsize=self.dict_dft["fontsize_title"])
            ax.set_title("t = {0:6.1f} {1:s}".format(time * 8.5873143947605932 / 60.0, "min"), fontsize=self.dict_dft["fontsize_title"])
            ax.tick_params(axis="both")
            ax.set_aspect('equal')
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)

            # colorbar 
            # create an axes on the right side of ax. The width of cax will be 5%
            # of ax and the padding between cax and ax will be fixed at 0.05 inch.
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.1)
            cbar = fig.colorbar(c, ax=ax, cax=cax, label=colorlabel, ticks=np.linspace(vmin, vmax, 6)) 

            linewidth = 4. * self.dict_dft["streamlines_linewidth"]
            ax.plot(x1_sep, x2_sep, linewidth=linewidth, color="white")
            output_file = os.path.join( self.path_object.path, "txt/1D/scalar/png/evap_{0:d}_{1:04d}".format(wavelength, self.index))
            fig.savefig( output_file, bbox_inches="tight", dpi=400)
            plt.close()
        
        draw(304)

        data_171_masked = data_171[y_index_ires_min:y_index_ires_max, x_index_ires_min:x_index_ires_max]
        data_304_masked = data_304[y_index_ires_min:y_index_ires_max, x_index_ires_min:x_index_ires_max]
        averaged_171 = np.sum(data_171_masked) / np.size(data_171_masked)
        averaged_304 = np.sum(data_304_masked) / np.size(data_304_masked)

        data_mask           = (x_ires_min < data_x) & (data_x < x_ires_max) & (y_ires_min < data_y) & (data_y < y_ires_max)
        data_rho_masked     = data_rho[data_mask]
        data_Te_masked      = data_Te[data_mask]
        data_H0_masked      = data_H0[data_mask]
        data_lambda_masked  = data_lambda[data_mask]
        data_j_masked       = data_j[data_mask]
        data_area_masked    = data_dx[data_mask]**2
        data_tc_masked      = data_tc[data_mask]
        data_ce_masked      = data_ce[data_mask]
        data_divS_masked    = data_divS[data_mask]
        data_gw_masked      = data_gw[data_mask]


        average_density     = np.sum(data_rho_masked     * data_area_masked) / np.sum(data_area_masked)
        average_temperature = np.sum(data_Te_masked      * data_area_masked) / np.sum(data_area_masked)
        average_H0          = np.sum(data_H0_masked      * data_area_masked) / np.sum(data_area_masked)
        average_lambda      = np.sum(data_lambda_masked  * data_area_masked) / np.sum(data_area_masked)
        average_j           = np.sum(data_j_masked       * data_area_masked) / np.sum(data_area_masked)
        average_tc          = np.sum(data_tc_masked      * data_area_masked) / np.sum(data_area_masked)
        average_ce          = np.sum(data_ce_masked      * data_area_masked) / np.sum(data_area_masked)
        average_divS        = np.sum(data_divS_masked    * data_area_masked) / np.sum(data_area_masked)
        average_gw          = np.sum(data_gw_masked      * data_area_masked) / np.sum(data_area_masked)
        
        data[0, :] = np.array([time, averaged_171, averaged_304, average_density, average_temperature, average_H0, average_lambda, average_j, average_tc, average_ce, average_divS, average_gw])

        return data
    
    def calcAverageProm(self):
        data        = np.zeros(shape=(1, 5))
        time        = self.dat.getTime()        

        data_rho          = self.dat.full_ad["rho"]
        data_Te           = self.dat.full_ad["Te"]
        data_dx           = self.dat.full_ad["dx"]
        prom_mask         = data_Te < 0.1


        average_density     = 0.0
        average_temperature = 0.0
        area                = 0.0
        total_prom_mass     = 0.0 
        if any(prom_mask):
            data_rho_masked     = data_rho[prom_mask]
            data_Te_masked      = data_Te[prom_mask]
            data_area_masked    = data_dx[prom_mask]**2
            area                = np.sum(data_area_masked)
            average_density     = np.sum(data_rho_masked * data_area_masked)  / area
            average_temperature = np.sum(data_Te_masked * data_area_masked)   / area
            total_prom_mass     = np.sum(data_rho_masked * data_area_masked)

        data[0, :] = np.array([time, area, average_density, average_temperature, total_prom_mass])

        return data

    def calcErec(self):
        data        = np.zeros(shape=(1, 4))
        time        = self.dat.getTime()   

        v1 = np.array(self.dat.full_ad["amrvac", "m1"]) / np.array(self.dat.full_ad["amrvac", "rho"]) * 11645084.295622544
        v2 = np.array(self.dat.full_ad["amrvac", "m2"]) / np.array(self.dat.full_ad["amrvac", "rho"]) * 11645084.295622544
        c  = 29979245800.0

        Erec =  (0.001*np.array(self.dat.full_data["amrvac", "j3"]) * 1.5896466380078866E-009 * 1164508429562254.5 + 
                 np.array(self.dat.full_ad["amrvac", "b1tot"] * 1.9976088799077159 * v2) / c  - 
                 np.array(self.dat.full_ad["amrvac", "b2tot"] * 1.9976088799077159 * v1) / c )
        
    
        index_max  = np.argmax(Erec)

        Erec_SI    = Erec
        Erec_max   = Erec[index_max] 
        x_Erec_max = self.dat.full_ad["x"][index_max]
        y_Erec_max = self.dat.full_ad["y"][index_max] 
        
        data[0, :] = np.array([time, x_Erec_max, y_Erec_max, Erec_max])

        return data

    def calcAroundXPoint(self):
        # Streamline data
        slData            = sl.Streamlines(self.path_object, self.index, self.dict_dft)
        data_dict_sl      = slData.retrieveStreamLines()
        index_separatrix = 2*88 
        if (len(data_dict_sl[index_separatrix + 1]["x"]) > len(data_dict_sl[index_separatrix]["x"])): index_separatrix += 1
        x1_sep            = data_dict_sl[index_separatrix]["x"][0]
        x2_sep            = data_dict_sl[index_separatrix]["y"][0] - 0.5 # The separatrix tracking is artificially incremented by 0.5 to track the upper separatrix 

        r0 = np.array([x1_sep - 1., x2_sep, 0.5])
        r1 = np.array([x1_sep + 1., x2_sep, 0.5])
        ray_data = self.calcRay(r0, r1)

        file_name           = file_name_format_ray.format(self.index)
        folder_name         = "{0:s}/{1:s}".format(data_folder_ray, "xpoint")

        variables           = self.dat.getAllFields()
        units               = self.dat.getAllUnits()
        n_variables         = len(variables)
        header              = []
        for i in range(n_variables):
            variable        = variables[i]
            unit            = units[i]
            header.append("{0:s} [{1:s}]".format(variable, unit))

        write_mode  = "w"
        self.writeData(file_name, folder_name, ray_data, 1, header, write_mode)

    def calcSizeFluxRope(self):
        data        = np.zeros(shape=(1, 5))
        time        = self.index

        # Streamline data
        slData            = sl.Streamlines(self.path_object, self.index, self.dict_dft)
        data_dict_sl      = slData.retrieveStreamLines()
        index_separatrix = 2*88 
        if (len(data_dict_sl[index_separatrix + 1]["x"]) > len(data_dict_sl[index_separatrix]["x"])): index_separatrix += 1
        x2_sep            = data_dict_sl[index_separatrix]["y"]

        x2_sep_max        = np.max(x2_sep)
        x2_sep_min        = np.min(x2_sep)

        diff_rc_frmin     = x2_sep_min - x2_sep[0]
        valid_result      = 0
        if diff_rc_frmin >= -0.05: valid_result = 1
        
        data[0, :]        = np.array([time, valid_result, x2_sep_min, x2_sep_max, x2_sep_max - x2_sep_min])

        return data

    def calcMagneticFreeEnergy(self):
        data        = np.zeros(shape=(1, 4))
        time        = self.index
        
        surface     = self.dat.full_ad["dx"]**2
        delta_l     = 1.0
        vol         = surface * delta_l  # 2.5D

        print('yeah')
        # I have saved the potential energy in the j-variables
        data_bf1         = self.dat.full_ad["bf1"]
        data_bf2         = self.dat.full_ad["bf2"]
        data_bf3         = self.dat.full_ad["bf3"]
        data_b1tot       = self.dat.full_ad["b1tot"]
        data_b2tot       = self.dat.full_ad["b2tot"]
        data_b3tot       = self.dat.full_ad["b3tot"]
        data_potenergy   = np.sum( vol * np.sqrt(data_bf1**2 + data_bf2**2 + data_bf3**2)**2 ) / 2.
        data_tot         = np.sum( vol * np.sqrt(data_b1tot**2 + data_b2tot**2 + data_b3tot**2)**2 ) / 2.
        data_mfe         = data_tot - data_potenergy

            
        data[0, :] = np.array([time, data_potenergy, data_mfe, data_tot])
        return data

    def interpolate_slice(self, variable_name, coordinate_name, axis_int, axis_dx_name, bound, slice_data, mask=None, tolerance=0.001):
        data        = slice_data
        N           = len(data[variable_name][mask])
        unit_length = float(self.dat.ds.length_unit)
        bound      *= unit_length

        # The return object
        interpolated_data  = np.zeros(N)

        # Currently, only works for the xz-plane
        if coordinate_name != "y": 
            eh.Error().notImplemented()
            
        for index in range(N):
            x  = float(data["x"][mask][index]) 
            y  = float(data["y"][mask][index]) 
            z  = float(data["z"][mask][index]) 

            # We are looking for nearby neighbours so we must be within the bounds of the neeighbouring cell
            # Hence, the added tolerance to overshoot
            dy   = (1.0 + tolerance) * float(data[axis_dx_name][mask][index]) / 2.
            ymin, ymax = self.dat.getBoundariesGrid()[1]

            r0   = np.array([x, max(ymin, y - dy), z]) / unit_length
            r1   = np.array([x, y     , z])            / unit_length
            r2   = np.array([x, min(ymax, y + dy), z]) / unit_length

            interpolated_value = data[variable_name][mask][index]
            diff = np.abs(y - bound) / bound

            if  diff >= tolerance:
                ray = np.zeros((2, 4))
                point1 = None
                point2 = None

                # Due to some unknown reason, yt sometimes returns an empty array for specific coordinates. 
                # The solution is to displace the y-coordinate by a tiny amount to find another cell
                failed = False
                try:
                    if y > bound:
                        point1     = self.dat.ds.point(r0) 
                        point2     = self.dat.ds.point(r1) 
                    elif y < bound:
                        point1     = self.dat.ds.point(r1) 
                        point2     = self.dat.ds.point(r2) 

                    ray[0, :]  = np.array([point1["x"][0],  point1["y"][0], point1["z"][0], point1[variable_name][0]])
                    ray[1, :]  = np.array([point2["x"][0],  point2["y"][0], point2["z"][0], point2[variable_name][0]])

                except IndexError:
                    if y > bound:
                        r0        -= tolerance 
                        point1     = self.dat.ds.point(r0) 
                        point2     = self.dat.ds.point(r1) 
                    elif y < bound:
                        r2        += tolerance 
                        point1     = self.dat.ds.point(r1) 
                        point2     = self.dat.ds.point(r2) 

                    ray[0, :]  = np.array([point1["x"][0],  point1["y"][0], point1["z"][0], point1[variable_name][0]])
                    ray[1, :]  = np.array([point2["x"][0],  point2["y"][0], point2["z"][0], point2[variable_name][0]])
                
                interpolated_value = self.interpolate(ray, axis_int, bound)

            interpolated_data[index] = interpolated_value

        return interpolated_data

    def interpolate(self, ray_data, axis_int, x_val):
        # Remember the parametrisation of a straight line: y = a * x + y0
        # with a = (y1 - y0) / (x1 - x0)
        x0, x1  = ray_data[:, axis_int]
        y0, y1  = ray_data[:, -1]
        delta_y = y1 - y0
        delta_x = x1 - x0
        a       = delta_y / delta_x

        value   = a * (x_val - x0) + y0

        return value

    def calcRay(self, r0, r1):
        ray_obj     = self.dat.ds.ray(r0, r1)
        variables   = self.dat.getAllFields()

        n_variables = len(variables)
        n_points    = len(ray_obj["x"])
        data        = np.zeros(shape=(n_points, n_variables))

        data[:,0]   = ray_obj["x"]
        data[:,1]   = ray_obj["y"]        
        data[:,2]   = ray_obj["z"]

        x0 = r0[0] * float(self.dat.ds.length_unit)
        y0 = r0[1] * float(self.dat.ds.length_unit)
        z0 = r0[2] * float(self.dat.ds.length_unit)

        x  = np.array(ray_obj["x"], dtype=float) 
        y  = np.array(ray_obj["y"], dtype=float)
        z  = np.array(ray_obj["z"], dtype=float)
        s  = np.sqrt( (x - x0)**2 + (y - y0)**2 + (z - z0)**2)

        sorted_ray = np.argsort(s)
        for i, variable in enumerate(variables):
            data[:, i] = ray_obj[variable][sorted_ray] * self.dat.getUnitFactor(variable)
        
        return data

    def writeData(self, data_name, data_folder, data, dimension, header, write_mode):
        if data is not None:
            self.path_object.createDir(self.output_dir, "txt", data_folder, dimension)
            data_path = os.path.join(self.output_dir, "txt/{0:d}D/{1:s}/{2:s}".format(dimension, data_folder, data_name))

            if write_mode == "a":
                if not os.path.isfile(data_path): 
                    file = open(data_path, "w")

                    # Write header
                    line = ''
                    for title in header:
                        line += title.rjust(35)
                    
                    line += "\n"
                    file.write(line)

                file = open(data_path, write_mode)
                for row in data:
                    line = ""
                    for data_val in row:
                        line += "{0:35.8e}".format(data_val)

                    line += "\n"
                    file.write(line)

                file.close()

            # In this write mode, header and data should be written at the same time
            if write_mode == "w":
                file = open(data_path, "w")

                if "ray" in data_name: file.write("time = {0:f} s\n".format(self.dat.getTime()))

                # Write header
                line = ''
                for title in header:
                    line += title.rjust(35)
                
                line += "\n"
                file.write(line)

                for row in data:
                    line = ""
                    for data_val in row:
                        line += "{0:35.8e}".format(data_val)

                    line += "\n"
                    file.write(line)

                file.close()

    # Due to MPI, files are written randomly. So at the final index, sort the file according to time
    def sortFile(self, file_name, folder_name, data_path, header):
        unsorted_data = np.loadtxt(data_path, skiprows=1)
        sorted_data   = unsorted_data[unsorted_data[:,0].argsort()]

        self.writeData(file_name, folder_name, sorted_data, 1, header, "w")


    # Writes the start- and end coordinates of the new ray into a json file
    def writeRayJSON(self, ray_name, ray_start, ray_end):
        dictionary = {"ray_start" : ray_start, "ray_end" : ray_end}
        self.path_object.writeJSONFile(dictionary, ray_name, name_format=json_name_format_ray)

    def retrieveRayEndPoints(self, ray_name):
        output_dir      = os.getcwd()
        output_dir      = os.path.expanduser(output_dir)

        json_file_name  = json_name_format_ray.format(ray_name) + ".json"
        inputDirJSON    = os.path.join(output_dir, "json")
        inputFileJSON   = os.path.join(inputDirJSON, json_file_name)

        ray_start       = None
        ray_end         = None
        if self.path_object.JSONFileExists(ray_name, name_format=json_name_format_ray):
            with open(inputFileJSON, 'r') as openfile:

                # Reading from json file
                ray = json.load(openfile)

                ray_start    = np.asarray(ray["ray_start"], dtype=float)
                ray_end      = np.asarray(ray["ray_end"],dtype=float)

        return [ray_start, ray_end]

    def kronecker_delta(i, j):
        return np.equal(i, j).astype(int)

    def trapezoidal(self, x, y, return_array = False):
        integral = None

        y[0]    /= 2.e0
        y[-1]   /= 2.e0
 
        if return_array: integral = y * x
        else: integral = np.sum(y * x)

        return integral
