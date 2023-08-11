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
                    data = self.calcProminenceMass()
                    file_name, folder_name, header  = self.fileDetails(scalar=scalar, data_type=data_type)
                    write_mode  = "a"
                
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
                header              = np.array(["time [s]", "mass [g]"], dtype=str)
                file_name           = file_name_format_scalar.format(data_type, scalar)
                folder_name         = data_folder_scalar

        return [file_name, folder_name, header]


    def calcProminenceMass(self):
        cut_ad = self.dat.clipScalar(self.dat.ad, self.dict_dft["pm_variable"], 
                                         *self.dict_dft["pm_lim"],self.dict_arg["amr_level"])
        volume  = cut_ad["cell_volume"]
        density = cut_ad["density"]
        mass    = np.sum(density * volume)

        time    = self.dat.ds.current_time * cut_ad.ds.time_unit

        data        = np.zeros(shape=(1,2))
        data[0, :]  = np.array([time, mass])
        
        return data
    
    def calcRay(self, r0, r1):
        ray_obj     = self.dat.ds.ray(r0, r1)
        variables   = self.dat.getAllFields()
        n_variables = len(variables)
        n_points    = len(ray_obj["x"])
        data        = np.zeros(shape=(n_points, n_variables))

        data[:,0]   = ray_obj["x"]
        data[:,1]   = ray_obj["y"]        
        data[:,2]   = ray_obj["z"]

        for i, variable in enumerate(variables):
            data[:, i] = ray_obj[variable] * self.dat.getUnitFactor(variable)
        
        return data


    def energyBalanceEvolution(self, data_name = "energy_evolution_{0:04d}"):
        pass


    def writeData(self, data_name, data_folder, data, dimension, header, write_mode):
        self.path_object.createDir(self.output_dir, "txt", data_folder, dimension)
        data_path = os.path.join(self.output_dir, "txt/{0:d}D/{1:s}/{2:s}".format(dimension, data_folder, data_name))

        if write_mode == "a":
            if not os.path.isfile(data_path): 
                file = open(data_path, "w")

                # Write header
                line = ''
                for title in header:
                    line += title.rjust(20)
                
                line += "\n"
                file.write(line)

            file = open(data_path, write_mode)
            for row in data:
                line = ""
                for data_val in row:
                    line += "{0:20.5e}".format(data_val)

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
                line += title.rjust(20)
            
            line += "\n"
            file.write(line)

            for row in data:
                line = ""
                for data_val in row:
                    line += "{0:20.5e}".format(data_val)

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