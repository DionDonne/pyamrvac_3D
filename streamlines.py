import numpy as np

x_range_seeds  = None
y_range_seeds  = [0., 30.]
z_range_seeds  = None #[-25., 25.]

class Streamlines:
    def __init__(self, pathObject, index):
        self.pathObject = pathObject
        self.index      = index

    # Retrieves the field lines from a text file. This function should be adjusted by the user
    # depending on the format of their text file(s)
    # Returns:
    # -- tuple (1x2): 
    # ---- tuple[0]: vertices (array): array with points of each streamlines
    # ---- tuple[1]: lines (array): array that connects the necessary points
    def retrieveStreamLines(self):
        files    = self.pathObject.getFileFromIndex(self.index)
        txtFiles = self.pathObject.getTxtFiles(files)

        file1, file2 = txtFiles
        summaryFile = None
        streamlinesFile = None
        if "summary" in file1:
            summaryFile = np.loadtxt(file1, skiprows=1)
            streamlinesFile = np.loadtxt(file2, skiprows=1)

        else:
            summaryFile = np.loadtxt(file2, skiprows=1)
            streamlinesFile = np.loadtxt(file1, skiprows=1)
        
        data_header = None
        with open(file1, "r") as f:
            data_header = f.readline()
            data_header = np.array(data_header.split())

        def streamlineToPolyData(data, summary, data_header, x_range=None, y_range=None,
                                 z_range=None):
            # Summary indices is used to define the pointer_data variable
            n_points_array, summary_indices  = findSeeds(data, summary, x_range, y_range, z_range)
            n_all_points                                        = int(np.sum(n_points_array))
            # One line is one forward and one backward tracing

            vertices            = np.zeros((n_all_points, 3))
            lines               = []
            
            # Initialise dictionary
            data_dict       = {}
            variables       = data_header[5:]
            for variable in variables:
                data_dict[variable]   = []

            pointer_data = 0
            pointer_vertices = 0
            for i in range(len(summary_indices)):
                n_points        = n_points_array[i]
                summary_index   = summary_indices[i]

                pointer_data = int(np.sum(summary[0:summary_index, 1]))


                vertices[pointer_vertices : pointer_vertices + n_points, :] = data[pointer_data : pointer_data + n_points, 2:5]

                line    = np.arange(pointer_vertices - 1, pointer_vertices + n_points, dtype=int)
                line[0] = n_points
                lines += list(line)

                for l, variable in enumerate(variables):
                    data_dict[variable] += list(data[pointer_data : pointer_data + n_points, 5 + l])

                pointer_vertices += n_points
            
            # Turn list in data_dict into arrays
            for variable in variables:
                data_dict[variable] = np.array(data_dict[variable])

            return [vertices, lines, data_dict]

        # Find seeds of each streamine based on the coordinates
        def findSeeds(data, summary, x_range, y_range, z_range):
            all_seeds           = [np.sum(summary[0:i, 1]) for i in range(len(summary))]
            all_seeds           = np.array(all_seeds, dtype=int)
            n_points            = []
            seeds_summary_indices     = []


            x_min, x_max = 0., 0.
            y_min, y_max = 0., 0.

            if x_range is not None: x_min, x_max = x_range
            if y_range is not None: y_min, y_max = y_range
            if z_range is not None: z_min, z_max = z_range

            for j in range(len(all_seeds)):
                streamline_index = all_seeds[j]
                x_seed = data[streamline_index, 2]
                y_seed = data[streamline_index, 3]
                z_seed = data[streamline_index, 4]

                if x_range is not None:
                    if (x_seed <= x_min) or (x_max <= x_seed): continue 
                
                if y_range is not None:
                    if (y_seed <= y_min) or (y_max <= y_seed): continue

                if z_range is not None:
                    if (z_seed <= z_min) or (z_max <= z_seed): continue

                n_points.append(summary[j, 1])
                seeds_summary_indices.append(j)

            return [np.array(n_points, dtype=int), np.array(seeds_summary_indices, dtype=int)]

        return streamlineToPolyData(streamlinesFile, summaryFile, data_header, 
                                    x_range=x_range_seeds, y_range=y_range_seeds, 
                                    z_range=z_range_seeds)

    # Add custom variable in streamlines, will extend to volume plot later
    def addCustomVariables(self, data_dict):
        self.addLorentzForce(data_dict)
        self.addNetHeat(data_dict)
        self.addBeta(data_dict)
    
    def addLorentzForce(self, data_dict):
        Bvec         = np.column_stack([data_dict["b1"], data_dict["b2"], data_dict["b3"]])
        Jvec         = np.column_stack([data_dict["j1"], data_dict["j2"], data_dict["j3"]])
        lorentz_vec  = np.cross(Jvec, Bvec)
        lorentz      = np.sqrt(lorentz_vec[:,0]**2 + lorentz_vec[:,1]**2 + lorentz_vec[:,2]**2)
        data_dict["lorentz"] = lorentz

    def addNetHeat(self, data_dict):
        netHeat = data_dict["H"] - data_dict["Lambda"]
        data_dict["net_heat"] = netHeat

    def addBeta(self, data_dict):
        p_mag = np.sqrt(data_dict["b1"]**2 + data_dict["b2"]**2 + data_dict["b3"]**2) / 2.
        beta  = data_dict["p"] / p_mag
        data_dict["beta"] = beta
