import datprocessing as dp
import jsonprocessing as jp
import filehandling as hp
import numpy as np
import matplotlib.pyplot as plt
import errorhandling as eh
import json
import yt
import os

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


    # Calculate the asked ray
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
                if scalar == 'mass':
                    data = self.calcMass()
                    file_name, folder_name, header  = self.fileDetails(scalar=scalar, data_type=data_type)
                    write_mode  = "a"

                elif scalar == 'mass_rate':
                    data = self.calcMassRates()
                    file_name , folder_name, header = self.fileDetails(scalar=scalar, data_type=data_type)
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
            if scalar == "mass":
                header              = np.array(["time [s]", "prominence (0.1) [g]", "prominence (0.05) [g]", "prominence (0.025) [g]","simulation [g]", "flux rope (-3.3) [g]", "flux rope (-3.2) [g]"], dtype=str)
                file_name           = file_name_format_scalar.format(data_type, scalar)
                folder_name         = data_folder_scalar

            elif scalar == 'mass_rate':
                header              = np.array(["time [s]", "xmin_inflow [g/s]", "xmin_outflow [g/s]",
                                                            "xmax_inflow [g/s]", "xmax_outflow [g/s]",
                                                            "ymin_inflow [g/s]", "ymin_outflow [g/s]",
                                                            "ymax_inflow [g/s]", "ymax_outflow [g/s]",
                                                            "zmin_inflow [g/s]", "zmin_outflow [g/s]",
                                                            "zmax_inflow [g/s]", "zmax_outflow [g/s]"])
                file_name           = file_name_format_scalar.format(data_type, scalar)
                folder_name         = data_folder_scalar

        return [file_name, folder_name, header]


    def calcMass(self):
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
                
        time    = self.dat.getTime()

        data        = np.zeros(shape=(1, 7))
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
        self.path_object.createDir(self.output_dir, "txt", data_folder, dimension)
        data_path = os.path.join(self.output_dir, "txt/{0:d}D/{1:s}/{2:s}".format(dimension, data_folder, data_name))

        if write_mode == "a":
            if not os.path.isfile(data_path): 
                file = open(data_path, "w")

                # Write header
                line = ''
                for title in header:
                    line += title.rjust(25)
                
                line += "\n"
                file.write(line)

            file = open(data_path, write_mode)
            for row in data:
                line = ""
                for data_val in row:
                    line += "{0:25.5e}".format(data_val)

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
                line += title.rjust(25)
            
            line += "\n"
            file.write(line)

            for row in data:
                line = ""
                for data_val in row:
                    line += "{0:25.5e}".format(data_val)

                line += "\n"
                file.write(line)

            file.close()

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
