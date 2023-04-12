import yt 
import numpy as np
import errorhandling as eh
import filehandling as fh

class Dat:
    # Arguments are:
    # -- paht (str): string of the path to the dat file
    # -- dict_arg (object):     dictionary with user commands
    # -- dict_dft (object):     dictionary with default settings 
    # -- enable_units (bool):   boolean to indicate whether units need to be enabled.
    # -- unit_list (list):      list with the correspondings units [length, temperature, number_density] 
    def __init__(self, path, dict_arguments, default_settings, enable_units=True, unit_list=[]):
        self.path           = path
        self.ds             = None
        self.ad             = None
        self.enable_units   = enable_units
        self.unit_list      = unit_list
        self.dict_arg       = dict_arguments
        self.dict_dft       = default_settings
        
        is_dat_file = fh.Path(path).isDatFile()

        if not is_dat_file: eh.Error().errorFileNotDat()

        self.loadData()
        self.initialiseVariables()
        

    # Loads the .dat files of amrvac using yt. Arguments are 
    # -- enableUnit (boolean): enable units or not
    # -- unitList (list): list of units. Order should be:
    #    [unit_length, unit_temperature, unit_numberdensity]
    def loadData(self):
        ds    = None
        ad    = None
        
        if self.enable_units:
            units = None
            
            if len(self.unit_list) != 0:
                units = dict(length_unit=(self.unit_list[0], 'cm'), 
                             temperature_unit=(self.unit_list[1], 'K'), 
                             numberdensity_unit=(self.unit_list[2], 'cm**-3'))
            else:
                units = dict(length_unit=(1e8, 'cm'), temperature_unit=(1e6, 'K'), numberdensity_unit=(1e9, 'cm**-3'))

            ds = yt.load(self.path, units_override=units, unit_system='cgs')
            ad = ds.all_data()
        
        else:
            ds = yt.load(self.path)
            ad = ds.all_data()


        self.ds      = ds
        self.ad      = ad   
        return [ds, ad]

    # Initialise class variables
    def initialiseVariables(self):
        # Check if user assigned the bounds of the system
        lower_bounds = np.array([self.dict_dft["xmin"], self.dict_dft["ymin"], self.dict_dft["zmin"]])
        upper_bounds = np.array([self.dict_dft["xmax"], self.dict_dft["ymax"], self.dict_dft["zmax"]])
        if (all(lower_bounds) != "min") or (all(upper_bounds) != "max"): 
            self.clipLocation(lower_bounds, upper_bounds)

    # Returns the maximum refinement level (in AMR standard, i.e. refinement_level = 1 is equal to no AMR)
    def getMaxAMRLevel(self):
        return self.ds.parameters["levmax"] + 1 

    # Prints the physical units
    def printUnits(self):
        print("Unit density        :{0:16.5e}".format(self.ad.ds.density_unit))
        print("Unit length         :{0:16.5e}".format(self.ad.ds.length_unit))
        print("Unit magnetic field :{0:16.5e}".format(self.ad.ds.magnetic_unit))
        print("Unit mass           :{0:16.5e}".format(self.ad.ds.mass_unit))
        print("Unit pressure       :{0:16.5e}".format(self.ad.ds.pressure_unit))
        print("Unit temperature    :{0:16.5e}".format(self.ad.ds.temperature_unit))
        print("Unit time           :{0:16.5e}".format(self.ad.ds.time_unit))
        print("Unit velocity       :{0:16.5e}".format(self.ad.ds.velocity_unit))

    # Print all the fields of the .dat file
    def printAllFields(self):
        for un in dir(self.ad.ds):
            if "_unit" in un: 
                print("{0:10s}".format(un))

    # Transforms the yt object into a readable numpy object by creating a uniform mesh. 
    # Arguments are:
    # -- level_amrvac (int): level of the AMR as noted in the .par file
    # -- variables (str): variables to regrid. Add space between each variable for multiple 
    #    regrids. For example: variables = "x y z density Te"
    # Returns are:
    # -- regriddedData (dict): dictionary of the regridded variables
    def regridData(self, level_amrvac, variables):
        ds    = self.ds

        level = level_amrvac - 1
        variableList = np.array(variables.split())

        regriddedData = {}
        for variable in variableList:
            try:
                regriddedData_var       = ds.covering_grid(level, 
                                                           left_edge=ds.domain_left_edge, 
                                                           dims=ds.domain_dimensions * ds.refine_by**level)[variable]
                regriddedData[variable] = np.array(regriddedData_var)
            except:
                eh.Error().errorVariableNotInDatFile(variable)

        return regriddedData

    # Enable units 
    def enableUnits(self, unit_list=[]):
        self.enable_units    = True
        self.unit_list      = unit_list
        self.loadData()

    # Returns the dimensions of a block
    def getBlockShape(self):
        return np.array(self.ds.parameters["block_nx"], dtype=np.int64)

    # Return the block volume at refinement level one
    def getStandardBlockVolume(self):
        block_nx1, block_nx2, block_nx3 = self.getBlockShape()

        return block_nx1 * block_nx2 * block_nx3

    # Get total number of blocks
    def getNumberBlocks(self):
        dimensions_grid                 = self.getDimensions()
        block_shape                     = self.getBlockShape()

        multiples                       = dimensions_grid / block_shape

        return int(multiples[0] * multiples[1] * multiples[2])

    # Returns the dimensions of the grid
    def getDimensions(self):
        return np.array(self.ds.domain_dimensions, dtype=np.int64)

    # Returns the physical boundaries of the grid
    def getBoundariesGrid(self):
        lower_bounds    = np.array(self.ds.domain_left_edge, dtype=float)  * float(self.ds.length_unit) 
        upper_bounds    = np.array(self.ds.domain_right_edge, dtype=float) * float(self.ds.length_unit)

        # Transform into a (N, 2) matrix, depending on the dimensions N
        boundaries      = np.zeros((len(lower_bounds), 2))
        boundaries[:,0] = lower_bounds
        boundaries[:,1] = upper_bounds

        return boundaries 
        
    # Returns the physical boundaries of the cutted grid
    def getBoundariesCuttedGrid(self):
        boundaries = self.getBoundariesGrid()
        lower_bounds = boundaries[:, 0]
        upper_bounds = boundaries[:, 1]

        user_bounds_lower = np.array([self.dict_dft["xmin"], self.dict_dft["ymin"], self.dict_dft["zmin"]])
        user_bounds_upper = np.array([self.dict_dft["xmax"], self.dict_dft["ymax"], self.dict_dft["zmax"]])

        if user_bounds_lower[0] != "min": 
            lower_bounds[0] = float(user_bounds_lower[0]) * float(self.ds.length_unit)
        if user_bounds_lower[1] != "min": 
            lower_bounds[1] = float(user_bounds_lower[1]) * float(self.ds.length_unit)
        if user_bounds_lower[2] != "min": 
            lower_bounds[2] = float(user_bounds_lower[2]) * float(self.ds.length_unit)

        if user_bounds_upper[0] != "max": 
            upper_bounds[0] = float(user_bounds_upper[0]) * float(self.ds.length_unit)
        if user_bounds_upper[1] != "max": 
            upper_bounds[1] = float(user_bounds_upper[1]) * float(self.ds.length_unit)
        if user_bounds_upper[2] != "max": 
            upper_bounds[2] = float(user_bounds_upper[2]) * float(self.ds.length_unit)

        boundaries[:, 0] = lower_bounds
        boundaries[:, 1] = upper_bounds

        return boundaries

    # Get the physical coordinate boundaries of all blocks
    #
    # Notes:
    # -- Return cannot be saved as an array because of the length of each subarray is
    #    inhomogenous 
    def getBoundariesAllBlocks(self):
        nx1, nx2, nx3                   = self.getDimensions()
        block_nx1, block_nx2, block_nx3 = self.getBlockShape()
        boundaries_grid                 = self.getBoundariesGrid()
        grid_min_x1, grid_max_x1        = boundaries_grid[0]  
        grid_min_x2, grid_max_x2        = boundaries_grid[1]    
        grid_min_x3, grid_max_x3        = boundaries_grid[2]

        boundaries_block_dx1            = ((grid_max_x1 - grid_min_x1) / nx1) * block_nx1   
        boundaries_block_dx2            = ((grid_max_x2 - grid_min_x2) / nx2) * block_nx2
        boundaries_block_dx3            = ((grid_max_x3 - grid_min_x3) / nx3) * block_nx3

        boundaries_block_x1             = np.arange(grid_min_x1, grid_max_x1+1.,boundaries_block_dx1)    
        boundaries_block_x2             = np.arange(grid_min_x2, grid_max_x2+1.,boundaries_block_dx2)
        boundaries_block_x3             = np.arange(grid_min_x3, grid_max_x3+1.,boundaries_block_dx3)

        return [boundaries_block_x1, boundaries_block_x2, boundaries_block_x3]

    # Get the physical coordinate boundaries of one block, specified by its lower left boundary
    # Arguments are:
    # -- coordinates (array): (1 x 3)-array of the coordinates of the block's lower leftt boundary
    # Returns:
    # -- (3 x 2)-array with x-, y- and z- boundaries of the block
    def getBoundariesBlock(self, coordinates):
        x1, x2, x3    = coordinates

        boundaries_all_blocks           = self.getBoundariesAllBlocks()
        boundaries_all_blocks_x1        = boundaries_all_blocks[0]    
        boundaries_all_blocks_x2        = boundaries_all_blocks[1]
        boundaries_all_blocks_x3        = boundaries_all_blocks[2]

        index_x1_min                    = np.argmax(boundaries_all_blocks_x1 > x1) - 1
        index_x2_min                    = np.argmax(boundaries_all_blocks_x2 > x2) - 1
        index_x3_min                    = np.argmax(boundaries_all_blocks_x3 > x3) - 1

        index_x1_max                    = index_x1_min + 1
        index_x2_max                    = index_x2_min + 1
        index_x3_max                    = index_x3_min + 1    

        block_x1_min                    = boundaries_all_blocks_x1[index_x1_min]    
        block_x2_min                    = boundaries_all_blocks_x2[index_x2_min]
        block_x3_min                    = boundaries_all_blocks_x3[index_x3_min]

        block_x1_max                    = boundaries_all_blocks_x1[index_x1_max]    
        block_x2_max                    = boundaries_all_blocks_x2[index_x2_max]
        block_x3_max                    = boundaries_all_blocks_x3[index_x3_max]

        boundaries_block                = np.array([[block_x1_min, block_x1_max],
                                                    [block_x2_min, block_x2_max],
                                                    [block_x3_min, block_x3_max]])


        return boundaries_block

    # Find the size of a specific block, based on the coordinates of a point and its refinement level.
    # Arguments are:
    # -- differentials (array): the (dx, dy, dz) of the block of interest
    # Returns:
    # -- integer that gives the total amount of cells within a block
    def calcBlockSize(self, differentials):
        dx1, dx2, dx3                   = differentials

        standardBlockVolume             = self.getStandardBlockVolume()

        dx1_lvlone                      = self.calcDifferenialsAtLevelOne()[0]
        refinementLevel_AMRVAC          = self.calcRefinementLevelOfBlock(dx1, dx1_lvlone)
        refinementLevel                 = refinementLevel_AMRVAC - 1

        blockSize                       = standardBlockVolume * 2**refinementLevel
        return blockSize 

    # Calculates the cell dimensions within one block
    # Arguments are:
    # -- ad (dat): the data of the volume
    # -- index (int): the index in the data
    # Returns:
    # -- (1 x 3)-array (dx, dy, dz) within a block
    def calcDifferentials(self, ad, index):
        # Two out of three values will be zero so we need to find the non-zero value.
        dx1                     = np.abs(float(ad["x"][index + 1] - ad["x"][index]))
        dx2                     = np.abs(float(ad["y"][index + 1] - ad["y"][index]))
        dx3                     = np.abs(float(ad["z"][index + 1] - ad["z"][index]))
        differentials           = np.array([dx1, dx2, dx3])
        dx_nonzero_index        = np.argmax(differentials)
        dx_nonzero              = differentials[dx_nonzero_index]

        # Check if the axes are stretched relative to x3
        factors                 = self.calcStretch()
        stretched_axes          = self.checkStretch(factors)
        if not stretched_axes:
            dx1                 = dx_nonzero
            dx2                 = dx_nonzero
            dx3                 = dx_nonzero

        # Renormalise with respect to non-zero differential
        else:
            factors             = factors / factors[dx_nonzero_index]
            dx1                 = factors[0] * dx_nonzero   
            dx2                 = factors[1] * dx_nonzero
            dx3                 = factors[2] * dx_nonzero

        differentials           = np.array([dx1, dx2, dx3])
        differentials_level1    = self.calcDifferenialsAtLevelOne()
        differentials           = np.min((differentials, differentials_level1), axis=0)
        return differentials

    # Calculates the cell dimensions at refinement level 1
    def calcDifferenialsAtLevelOne(self):
        dimensions_grid                         = self.getDimensions()
        boundaries_grid                         = self.getBoundariesGrid()

        size_grid                               = boundaries_grid[:,1] - boundaries_grid[:,0]
        return np.array(size_grid / dimensions_grid)

    # Finds the refinement level based on cell dimensions.
    # Note that no refinement means level 1 (AMRVAC standard)
    # Arguments are:
    # -- differential (float): the dx/dy/dz of a block
    # -- differenial_lvlone (float): the dx/dy/dz when refinement level is equal to one
    # Returns:
    # -- integer of the refinement level  (AMRVAC standard)
    def calcRefinementLevelOfBlock(self, differential, differenial_lvlone):
        return int(round(differential/differenial_lvlone))

    # Calculates any stretched of the axes relative to x3
    def calcStretch(self):
        dimensions_grid                     = self.getDimensions()
        boundaries_grid                     = self.getBoundariesGrid()
        size_grid                           = boundaries_grid[:,1] - boundaries_grid[:,0]

        factor_stretch                      = size_grid / dimensions_grid
        factor_stretch_norm                 = factor_stretch / factor_stretch[2]

        return factor_stretch_norm

    # Checks if the axes are stretched from the results of function stretchedAxes(ds)
    # Arguments are:
    # -- factors (array): (1 x 3)-array with ratio of each axis
    # Returns: 
    # -- True if each ratio in 'factors' takes on the same value
    # -- False otherwise
    def checkStretch(self, factors):
        return all((factors - factors[2]) != 0.)

    # Convert amrvac point data into cell data. (Note that amrvac saves cell centres)
    # Returns a tuple [corners, cell_references] where 
    # -- corners (array): (8 * N x 3)-array with coordinates of every cell corner
    # -- cell_references (array): (N x 8)-array with references within the 'corners' variable
    def pointToCellData(self, ad):
        # Every cell/cube has 8 corners
        N_points                = ad["density"].size
        if N_points == 0: return [[], []]

        N_cellcorners           = 8 * N_points
        corners                 = np.zeros((N_cellcorners, 3)) 
        cell_references         = np.zeros((N_points, 9), dtype=np.int64)
        cell_references[:, 0]   = 8

        block_indices    = self.examineVolume(ad)

        N_blocks        = len(block_indices)
        start_block_index = 0
        pointer_cc      = 0
        # Calculate corners of cells from cell centre per block
        for i in range(N_blocks):
            start_block_index  = block_indices[i]

            dx, dy, dz          = [0., 0., 0.]

            # If only one cell is present within the last block
            if start_block_index == int(ad["z"].size) - 1:
                dx, dy, dz      = self.calcDifferenialsAtLevelOne()

            elif i < N_blocks - 1:
                # If only one cell is present within a block 
                if block_indices[i + 1] - block_indices[i] == 1:
                    dx, dy, dz      = self.calcDifferenialsAtLevelOne()

                # If multiple cells are present in a block
                else:
                    # Calculate differentials
                    differentials       = self.calcDifferentials(ad, start_block_index)
                    dx, dy, dz          = differentials

            # Calculate block size (within each block the differential is the same)
            blockSize       = 0
            if i < N_blocks - 1: blockSize = block_indices[i + 1] - start_block_index
            else:                blockSize = N_points - start_block_index
            
            # Slice the block out of the output
            x1  = np.array(ad["x"][start_block_index : start_block_index + blockSize])        
            x2  = np.array(ad["y"][start_block_index : start_block_index + blockSize])        
            x3  = np.array(ad["z"][start_block_index : start_block_index + blockSize])

            # Calculate cell corners
            offset  = np.arange(0, 8, 1, dtype=int) * blockSize + pointer_cc
            
            corners[offset[0] : offset[0] + blockSize]  = np.stack((x1 - dx/2., x2 - dy/2., x3 - dz/2.), axis=1)
            corners[offset[1] : offset[1] + blockSize]  = np.stack((x1 + dx/2., x2 - dy/2., x3 - dz/2.), axis=1)  
            corners[offset[2] : offset[2] + blockSize]  = np.stack((x1 + dx/2., x2 + dy/2., x3 - dz/2.), axis=1)  
            corners[offset[3] : offset[3] + blockSize]  = np.stack((x1 - dx/2., x2 + dy/2., x3 - dz/2.), axis=1)  
            corners[offset[4] : offset[4] + blockSize]  = np.stack((x1 - dx/2., x2 - dy/2., x3 + dz/2.), axis=1)  
            corners[offset[5] : offset[5] + blockSize]  = np.stack((x1 + dx/2., x2 - dy/2., x3 + dz/2.), axis=1)  
            corners[offset[6] : offset[6] + blockSize]  = np.stack((x1 + dx/2., x2 + dy/2., x3 + dz/2.), axis=1)  
            corners[offset[7] : offset[7] + blockSize]  = np.stack((x1 - dx/2., x2 + dy/2., x3 + dz/2.), axis=1)  

            # Write cell references in the array
            cell_references[start_block_index: start_block_index + blockSize][:,1] = pointer_cc + np.arange(          0,   blockSize, 1)  
            cell_references[start_block_index: start_block_index + blockSize][:,2] = pointer_cc + np.arange(1*blockSize, 2*blockSize, 1)  
            cell_references[start_block_index: start_block_index + blockSize][:,3] = pointer_cc + np.arange(2*blockSize, 3*blockSize, 1) 
            cell_references[start_block_index: start_block_index + blockSize][:,4] = pointer_cc + np.arange(3*blockSize, 4*blockSize, 1)  
            cell_references[start_block_index: start_block_index + blockSize][:,5] = pointer_cc + np.arange(4*blockSize, 5*blockSize, 1)  
            cell_references[start_block_index: start_block_index + blockSize][:,6] = pointer_cc + np.arange(5*blockSize, 6*blockSize, 1)  
            cell_references[start_block_index: start_block_index + blockSize][:,7] = pointer_cc + np.arange(6*blockSize, 7*blockSize, 1)  
            cell_references[start_block_index: start_block_index + blockSize][:,8] = pointer_cc + np.arange(7*blockSize, 8*blockSize, 1)  

            # Update variables
            pointer_cc         += 8*blockSize

        return [corners, cell_references]


    # Clip data based on the location
    def clipLocation(self, bounds1, bounds2):
        unit_length         = float(self.ds.length_unit)
        xmin, ymin, zmin    = bounds1 
        xmax, ymax, zmax    = bounds2 

        cut_ad = self.ad
        if xmin != "min": 
            cut_ad = cut_ad.cut_region(['(obj["x"] > {0:f})'.format(float(xmin)*unit_length)])
        if ymin != "min": 
            cut_ad = cut_ad.cut_region(['(obj["y"] > {0:f})'.format(float(ymin)*unit_length)])
        if zmin != "min": 
            cut_ad = cut_ad.cut_region(['(obj["z"] > {0:f})'.format(float(zmin)*unit_length)])

        if xmax != "max": 
            cut_ad = cut_ad.cut_region(['(obj["x"] < {0:f})'.format(float(xmax)*unit_length)])
        if ymax != "max": 
            cut_ad = cut_ad.cut_region(['(obj["y"] < {0:f})'.format(float(ymax)*unit_length)])
        if zmax != "max": 
            cut_ad = cut_ad.cut_region(['(obj["z"] < {0:f})'.format(float(zmax)*unit_length)])

        self.ad = cut_ad

    # Clip data based on the scalar value
    def clipScalar(self, ad, variable, vlim1, vlim2):
        minval = float(ad[variable].min())
        maxval = float(ad[variable].max())

        if vlim1 != "min": minval = vlim1
        if vlim2 != "max": maxval = vlim2

        cut_ad = ad.cut_region([
            '(obj["{0:s}"] >= {1:e}) & \
             (obj["{0:s}"] <= {2:e})'.format(variable, minval, maxval)
        ])

        return cut_ad

    # Examines when the cutted volume passes through each block. Used when converting data to cell data
    # Arguments are:
    # -- ad (yt): The yt object of the cutted volume 
    #
    # Returns:
    # -- blockIndices (array): (1 x k)-array where k is the number of blocks that contain the 
    #                          cutted volume. Elements give the starting index of a new block
    #
    # Notes:
    # -- x1 is the most slowest varying variable in the data. Because of the cutted volume, 
    #    the regularity in the data is broken and we need to iterate manually over the data
    def examineVolume(self, ad, tolerance=1.e-3):
        N                       = ad["x"].size
        coordinates_array       = np.zeros((3, N)) 
        coordinates_array[0, :] = np.array(ad["x"])
        coordinates_array[1, :] = np.array(ad["y"])
        coordinates_array[2, :] = np.array(ad["z"])

        # This variable is not an array, see 'Notes' of associated function
        boundariesAllBlocks     = self.getBoundariesAllBlocks()
        i1_max = len(boundariesAllBlocks[0]) - 1
        i2_max = len(boundariesAllBlocks[1]) - 1
        i3_max = len(boundariesAllBlocks[2]) - 1

        # We look for sign flips, indicating that a block boundary has been crossed. Find all occurrences
        smallest_differential   = []
        coordinates_iplus1      = np.zeros((3, N))
        coordinates_i           = np.zeros((3, N))

        len_lists               = [len(boundariesAllBlocks[i]) for i in range(3)]
        largest_list_len        = int(max(len_lists))
        max_blocks              = self.getNumberBlocks()
        block_indices           = np.zeros((3*largest_list_len, max_blocks))
        for i in range(largest_list_len):
            i1 = int(min(i, i1_max))
            i2 = int(min(i, i2_max))
            i3 = int(min(i, i3_max))
            
            boundaries_block_i1 = boundariesAllBlocks[0][i1]
            boundaries_block_i2 = boundariesAllBlocks[1][i2]
            boundaries_block_i3 = boundariesAllBlocks[2][i3]

            coordinates_iplus1[0, :]    =  coordinates_array[0, :] - boundaries_block_i1 
            coordinates_iplus1[1, :]    =  coordinates_array[1, :] - boundaries_block_i2 
            coordinates_iplus1[2, :]    =  coordinates_array[2, :] - boundaries_block_i3 

            coordinates_i[0, :]       = np.roll(coordinates_array, 1, axis=1)[0, :] - boundaries_block_i1 
            coordinates_i[1, :]       = np.roll(coordinates_array, 1, axis=1)[1, :] - boundaries_block_i2 
            coordinates_i[2, :]       = np.roll(coordinates_array, 1, axis=1)[2, :] - boundaries_block_i3 

            sign_x              = np.sign(coordinates_iplus1 * coordinates_i) 

            if i < i1_max:
                indices             = np.where(sign_x[0] <= 0)[0]
                n_indices           = len(indices)
                if n_indices != 0: block_indices[3*i, :n_indices] = indices

            if i < i2_max:
                indices             = np.where(sign_x[1] <= 0)[0]
                n_indices           = len(indices)
                if n_indices != 0: block_indices[3*i + 1, :n_indices] = indices

            if i < i3_max:
                indices             = np.where(sign_x[2] <= 0)[0]
                n_indices           = len(indices)
                if n_indices != 0: block_indices[3*i + 2, :n_indices] = indices


        block_indices = np.unique(block_indices)
        block_indices = block_indices.astype(dtype=int)
        return block_indices

