import numpy as np
import yt
from yt.visualization.api import Streamlines as ytstreamlines
import errorhandling as eh
import matplotlib.pyplot as plt

class Streamlines:
    def __init__(self, pathObject, index, dict_dft):
        self.pathObject = pathObject
        self.index      = index
        self.dict_dft   = dict_dft

    def loadStreamlineData(self):
        files    = self.pathObject.getFileFromIndex(self.index)
        txtFiles = self.pathObject.getTxtFiles(files)

        streamlines_file_path, summary_file_path = txtFiles
        summary_file = np.loadtxt(summary_file_path, skiprows=1)
        streamlines_file = np.loadtxt(streamlines_file_path, skiprows=1)
        data_header = None

        with open(streamlines_file_path, "r") as f:
            data_header = f.readline()
            data_header = np.array(data_header.split())

        f.close()
        return [streamlines_file, summary_file, data_header]

    
    # Streamlines inserted into a functional and intelligible dictionary
    def retrieveStreamLines(self):
        indices_data   = self.dissectDataDict()
    
        vertices, lines, data_sl   = self.streamlineToPolyData()
        variables                  = list(data_sl.keys())
        n_lines                    = len(indices_data)  
        data_lines                 = []
        
        for j, index_line in enumerate(indices_data):
            n_points        = 0
            index_next_line = 0

            # If reading the data from the last streamline
            if j == n_lines - 1: index_next_line = len(data_sl["rho"])
            
            # Else, j automatically gives the starting index of the next line
            else:                index_next_line = indices_data[j + 1]
    
            n_points        = len(data_sl["rho"][index_line: index_next_line])
            if n_points > 1:
                line_data_dict = {}
                for variable in variables:
                    line_data_dict[variable]   = data_sl[variable][index_line: index_next_line]
    
                for k, coordinate in enumerate(["x", "y", "z"]):
                    line_data_dict[coordinate] = vertices[index_line: index_next_line, k]
    
                # Calculate arc length
                dx  = np.gradient(vertices[index_line: index_next_line], axis=0)
                ds  = np.sqrt(np.sum(dx**2, axis=1))
                s   = np.cumsum(ds)
                
                line_data_dict["s"] = s 
                data_lines.append(line_data_dict)
        
        return data_lines



    # Retrieves the field lines from a text file. This function should be adjusted by the user
    # depending on the format of their text file(s)
    # Returns:
    # -- tuple (1x3): 
    # ---- tuple[0]: vertices (array): array with points of each streamlines
    # ---- tuple[1]: lines (array): array that connects the necessary points
    # ---- tuple[2]: data_dct (dict): dictionary that contains the data along the lines
    def streamlineToPolyData(self):
        data, summary, data_header = self.loadStreamlineData() 
        x_range = self.dict_dft["x_range_seeds"]
        y_range = self.dict_dft["y_range_seeds"]
        z_range = self.dict_dft["z_range_seeds"]

        # Summary indices is used to define the pointer_data variable
        n_points_array, summary_indices  = self.findSeeds(data, summary, x_range, y_range, z_range)
        n_all_points                     = int(np.sum(n_points_array))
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

    # Find seeds of each streamline based on whether their coordinates lie within a user-defined range. Streamlines with seedpoints
    # outside these ranges or if these lines contain zero points, remove their reference.
    def findSeeds(self, data, summary, x_range, y_range, z_range):
        # Gives the indices of all seeds in the 'data'-array
        all_seeds               = [np.sum(summary[0:i, 1]) for i in range(len(summary))]
        all_seeds               = np.array(all_seeds, dtype=int)
        n_points_list           = []
        seeds_summary_indices   = []


        x_min, x_max = 0., 0.
        y_min, y_max = 0., 0.
        z_min, z_max = 0., 0.

        if x_range is not None: 
            x_min, x_max = x_range
        if y_range is not None: 
            y_min, y_max = y_range
        if z_range is not None: 
            z_min, z_max = z_range

        for j in range(len(all_seeds)):
            streamline_index = all_seeds[j]

            # If the last line has zero points, the streamline_index-variable will result in an out-of-bounds error in "data"
            if streamline_index < len(data):
                x_seed      = data[streamline_index, 2]
                y_seed      = data[streamline_index, 3]
                z_seed      = data[streamline_index, 4]

                if x_range is not None:
                    if (x_seed <= x_min) or (x_max <= x_seed): continue 
                
                if y_range is not None:
                    if (y_seed <= y_min) or (y_max <= y_seed): continue

                if z_range is not None:
                    if (z_seed <= z_min) or (z_max <= z_seed): continue

                n_points_list.append(summary[j, 1])
                seeds_summary_indices.append(j)

        return [np.array(n_points_list, dtype=int), np.array(seeds_summary_indices, dtype=int)]


    # Find the starting indices of each line's data in the 'data_dict' dictionary (or the indices of the seedpoints)
    def dissectDataDict(self):
        x_range = self.dict_dft["x_range_seeds"]
        y_range = self.dict_dft["y_range_seeds"]
        z_range = self.dict_dft["z_range_seeds"]
        streamlines_file, summary_file, data_header = self.loadStreamlineData()
        n_points_array, seeds_summary_indices       = self.findSeeds(streamlines_file, summary_file, x_range, y_range, z_range)

        n_lines                                     = len(seeds_summary_indices)
        data_seeds_indices                          = []
        for i in range(n_lines):
            summary_index                           = seeds_summary_indices[i]

            pointer_data                            = int(np.sum(summary_file[0:summary_index, 1]))
            data_seeds_indices.append(pointer_data)

        return np.array(data_seeds_indices, dtype=int)

    # Find the starting indices of each line in the 'lines' array (the indices of a line's total number of points)
    def dissectLinesArray(self):
        data_seeds_indices                          = self.dissectDataDict()

        n_lines                                     = len(data_seeds_indices)
        correction_term                             = np.arange(1, n_lines, dtype=int)
        lines_npoints_indices                       = np.zeros(n_lines, dtype=int)

        # Lines-array always start with the number of points within a line before the coordinates of the lines. So the correction term is add this additional element in the indexing
        lines_npoints_indices[1:]                   = data_seeds_indices[1:] + correction_term

        return lines_npoints_indices

    # Add custom variable in streamlines, will extend to volume plot later
    def addCustomVariables(self, data_dict):
        variables = list(data_dict.keys())

        if ("j1" in variables) and ("j2" in variables) and ("j3" in variables): self.addLorentzForce(data_dict)
        if "H" in variables and "Lambda" in variables: self.addNetHeat(data_dict)
        if "p" in variables: self.addBeta(data_dict)
    
    def addLorentzForce(self, data_dict):
        Bvec         = np.column_stack([data_dict["b1"], data_dict["b2"], data_dict["b3"]])
        Jvec         = np.column_stack([data_dict["j1"], data_dict["j2"], data_dict["j3"]])
        lorentz_vec  = np.cross(Jvec, Bvec)
        lorentz      = np.sqrt(lorentz_vec[:,0]**2 + lorentz_vec[:,1]**2 + lorentz_vec[:,2]**2)
        data_dict["lorentz"] = lorentz

    def addNetHeat(self, data_dict):

        netHeat = data_dict["H"] - data_dict["rho"]**2 * data_dict["Lambda"]
        data_dict["net_heat"] = netHeat

    def addBeta(self, data_dict):
        p_mag = np.sqrt(data_dict["b1"]**2 + data_dict["b2"]**2 + data_dict["b3"]**2) / 2.
        beta  = data_dict["p"] / p_mag
        data_dict["beta"] = beta

    def filter(self, vertices, lines, data_dict_sl):
        lines_index_array = self.dissectLinesArray()
        data_index_array  = self.dissectDataDict()

        index_array_data_filtered   = []
        index_array_lines_filtered  = []

        vertices_filtered           = []
        lines_filtered              = []
        data_dict_sl_filtered       = {}

        variables = list(data_dict_sl.keys())
        for variable in variables:
            data_dict_sl_filtered[variable] = []

        n_lines                     = len(lines_index_array)
        pointer_data                = 0
        for i in range(n_lines):
            # Data_dict and vertices have the same indexing
            data_index              = data_index_array[i] - data_index_array[0]
            x_seed, y_seed, z_seed  = vertices[data_index, :]

            n_points = 0

            if i < n_lines - 1: n_points = data_index_array[i + 1] - data_index_array[i]
            else: n_points = len(data_dict_sl[variables[0]]) - data_index
            
            # If less than 1 point, skip to the next field line
            if n_points < 1: continue

            if data_index + n_points == 194485:
                print()

            # Constraints
            constraint1         = True#filter_topology(vertices, data_index, n_points, "helical")
            constraint2         = True#filter_twist(vertices, data_index, n_points)
            constraint3         = filter_location(vertices, data_index, n_points)

            

            if constraint1 and constraint2 and constraint3:
                line_array      = np.arange(pointer_data - 1, pointer_data + n_points, dtype=int)
                line_array[0]   = n_points
                lines_filtered += list(line_array)
                
                vertices_filtered += list(vertices[data_index:data_index + n_points])

                for variable in variables:
                    data_dict_sl_filtered[variable] += list(data_dict_sl[variable][data_index: data_index + n_points])

                pointer_data += n_points

            
        for variable in variables:
            data_dict_sl_filtered[variable] = np.array(data_dict_sl_filtered[variable], dtype=float)

        return [vertices_filtered, lines_filtered, data_dict_sl_filtered]

def filter_condensation(data_dict_sl, data_index, n_points):
    return np.min(data_dict_sl["Te"][data_index: data_index + n_points]) <= 0.1   

def filter_topology(vertices, data_index, n_points, topology):
    # Additional variables
    ds      = 200.0 / 300.0 * 2**(-4)
    y       = vertices[data_index: data_index + n_points, 1]

    index_loc_min = None 
    if n_points > 1:
        y_grad          = np.gradient(y)
        index_loc_min   = np.logical_and(y_grad <= 0.0, np.roll(y_grad, -1) >= 0.0)
        index_loc_min = index_loc_min[1:-1]
        
        if topology == "helical": return any(index_loc_min)
        else: return not any(index_loc_min)

    else:
        return False

def filter_twist(vertices, data_index, n_points):
    x, y, z = vertices[data_index, :]

    
    x0      = 10
    z0      = 30
    R       = np.sqrt(10.0)
    a       = 10#R / np.sqrt(8)
    b       = 10#R

    circle1 = np.sqrt((x - x0)**2 / a**2 + (z - z0)**2 / b**2)
    circle2 = np.sqrt((x + x0)**2 / a**2 + (z + z0)**2 / b**2)

    return (circle1 <= R) #or (circle2 <= R)

def filter_b3(data_dict_sl, data_index, n_points):
    b3min = -3.3
    
    return np.min(data_dict_sl["b3"][data_index: data_index + n_points]) <= b3min

def filter_location(vertices, data_index, n_points):
    x       = vertices[data_index: data_index + n_points, 0]
    z       = vertices[data_index: data_index + n_points, 2]

    correct_fieldline = False

    if n_points > 1:
        if   (-np.abs(z[0]) < 0 and -np.abs(z[0]) > 10) \
         and (-np.abs(x[0]) < 0 and -np.abs(x[0]) > 15): correct_fieldline = True

    return correct_fieldline

def calculateStreamlines(dat, dimension, index):

    def getSeedPoints():
        path_seeds = r"/Users/diond/numerical/amrvac/tests/cme_2.5D/seedPoints/seedPoints{0:04d}.txt".format(index)
        seed_file  = open(path_seeds, "r").readlines()
        
        number_seeds = int(seed_file[0])
        
        seeds = np.zeros((number_seeds, 3))
        for i in range(1,number_seeds+1):
            seeds[i-1, :] = np.array(seed_file[i].split(), dtype=float)

        return seeds


    def filter_streamline_positions(streamline_positions):
        # Remove excess zeroes
        streamline_positions_filtered = streamline_positions[~np.all(streamline_positions == 0.0, axis=1)]

        # Check domain
        boundaries = dat.getBoundariesCuttedGrid()
        lower_bounds = boundaries[:, 0]
        upper_bounds = boundaries[:, 1]
        index_break  = -1
        for i, row in enumerate(streamline_positions_filtered):
            if np.any(row < lower_bounds, axis=0) or np.any(upper_bounds < row, axis=0):
                index_break = i
                break
        
        streamline_positions_filtered = streamline_positions_filtered[:index_break]
        return streamline_positions_filtered

    # add streamlines, from https://chrishavlin.github.io/post/yt-vr-w-streamlines/
    x_field = ("amrvac", "b1tot")
    y_field = ("amrvac", "b2tot")
    z_field = ("amrvac", "b3tot")

    seeds       = getSeedPoints()
    field_lines = None

    dat.ds.force_periodicity()
    if dimension == 2.0 or dimension == 2.5:
        field_lines = ytstreamlines(
            dat.ds, 
            seeds, 
            x_field, y_field, 
            length=2.0*np.sqrt(dat.ds.domain_width[0]**2 + dat.ds.domain_width[1]**2),
            get_magnitude=False    
            )
    
    elif dimension == 3.0:
        field_lines = ytstreamlines(
            dat.ds, 
            seeds, 
            x_field, y_field, z_field,
            length=2.0*np.sqrt(dat.ds.domain_width[0]**2 + dat.ds.domain_width[1]**2 + dat.ds.domain_width[2]**2),
            get_magnitude=False    
            )
    
    else:
        eh.Error().notImplemented()

    field_lines.integrate_through_volume()


    fig = plt.figure()
    ax  = fig.add_subplot()
    ax.set_xlim(-30,0)
    data_lines = []
    x1, x2, x3, dx1, dx2, dx3  = dat.getCoordinates()
    for seed_index in range(len(seeds[3:5])):
        print("Finding field values for the streamline of seed {0:d} out of {1:d}".format(seed_index, len(seeds)))
        streamline           = field_lines.path(seed_index)
        streamline_positions = np.array(streamline.positions, dtype=float)
        streamline_positions = filter_streamline_positions(streamline_positions)

        if len(streamline_positions) > 1:
            line_data_dict = {}

            field_values_streamline = dat.ds.find_field_values_at_points(dat.getAllFields(), streamline_positions)
            for v, variable in enumerate(dat.getAllFields()):
                if   variable == x1: line_data_dict[variable] = streamline_positions[:,0]
                elif variable == x2: line_data_dict[variable] = streamline_positions[:,1]
                elif variable == x3: line_data_dict[variable] = streamline_positions[:,2]
                else: line_data_dict[variable] = np.array(field_values_streamline[v], dtype=float)

            # Calculate arc length
            coordinates = np.column_stack([line_data_dict[x1], line_data_dict[x2], line_data_dict[x3]])
            dx  = np.gradient(coordinates, axis=0)
            ds  = np.sqrt(np.sum(dx**2, axis=1))
            s   = np.cumsum(ds)
            
            line_data_dict["s"] = s

            data_lines.append(line_data_dict)

    #writeStreamlines(data_lines)

    plt.show()
