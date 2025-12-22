import yt 
import numpy as np
import errorhandling as eh
import filehandling as fh

class Dat:
    # Arguments are:
    # -- path (str): string of the path to the dat file
    # -- dict_arg (object):     dictionary with user commands
    # -- dict_dft (object):     dictionary with default settings 
    # -- enable_units (bool):   boolean to indicate whether units need to be enabled.
    # -- unit_list (list):      list with the correspondings units [length, temperature, number_density] 
    def __init__(self, path, dict_arguments, default_settings, enable_units=False, unit_list=[1.e8,1.e6,1.e9]):
        self.path           = path
        self.ds             = None
        self.full_ad        = None
        self.cut_ad         = None
        self.enable_units   = enable_units
        self.unit_list      = unit_list
        self.dict_arg       = dict_arguments
        self.dict_dft       = default_settings
        
        is_dat_file = fh.Path(path).isDatFile()

        if is_dat_file: #eh.Error().errorFileNotDat()
            self.loadData()
            self.initialiseVariables()
        
    def getGeometry(self):
        return str(self.ds.geometry)

    def getCoordinates(self):
        coordinates = None
        geometry = self.getGeometry()
        if geometry == "cartesian":     coordinates = ["x", "y", "z", "dx", "dy", "dz"]
        elif geometry == "spherical":   coordinates = ["r", "theta", "phi", "dr", "dtheta", "dphi"]
        elif geometry == "polar":       coordinates = ["r", "theta", "z", "dr", "dtheta", "dz"]

        coordinates = np.array(coordinates)
        return coordinates


    def coordinateToCartesian(self, x1, x2, x3):
        geometry = self.getGeometry()

        x, y, z = None, None, None

        if geometry == "cartesian":
            x, y, z = x1, x2, x3

        elif geometry == "polar": 
            x = x1 * np.cos(x2)
            y = x1 * np.sin(x2)
            z = x3

        elif geometry == "spherical":
            x = x1 * np.sin(x2) * np.cos(x3)
            y = x1 * np.sin(x2) * np.sin(x3)
            z = x1 * np.cos(x2)

        else:
            eh.Error().notImplemented()

        return np.array([x, y, z])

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
        
        else:
            ds = yt.load(self.path, unit_system="code")

        self.ds = ds
        
        # Add custom variables
        if self.dict_arg["dimension"] >= 2.5: self.addCustomFields()

        # Unstructured Grid
        usr_amr_level = self.dict_arg["amr_level"]
        if usr_amr_level == -1:
            ad = self.ds.all_data()

        # Uniform Data
        else:
            ad = {}
            regridded_data  = self.regridData(usr_amr_level)
            field_list      = self.getNecessaryVariables()
            
            coordinates     = self.getCoordinates()
            field_list.add(coordinates[0])
            field_list.add(coordinates[1])
            if self.dict_arg["dimension"] == 3: field_list.add(coordinates[2])

            for field in field_list:
                ad[field] = np.array(regridded_data[field]).flatten("F")

        self.full_ad      = ad   
        print("Number of blocks: {0:9d}".format(self.getNumberBlocks()))
        return [ds, ad]

    def getNecessaryVariables(self):
        variables = set()
        if self.dict_arg["slice_scalar"] is not None:        variables = variables.union(set(self.dict_arg["slice_scalar"]))
        if self.dict_arg["volume_scalar"] is not None:       variables = variables.union(set(self.dict_arg["volume_scalar"]))
        if self.dict_arg["vector_scalar"] is not None:       variables = variables.union(set(self.dict_arg["vector_scalar"]))
        if self.dict_arg["quantitative_scalar"] is not None: variables = variables.union(set(["btot", "v", "j"]))

        return variables
    

    def addCustomFields(self):
        variables = self.getNecessaryVariables()

        for variable in variables: 
            if variable == "mach":
                def _mach(field,data):
                    btot = np.sqrt(np.array(data["amrvac", "b1tot"])**2 + np.array(data["amrvac", "b2tot"])**2 + np.array(data["amrvac", "b3tot"])**2 )
                    va   = btot / np.sqrt(np.array(data["amrvac", "rho"]))
                    v1 = np.array(data["amrvac", "m1"]) / np.array(data["amrvac", "rho"])
                    return v1 / va

                self.ds.add_field(
                    name=("gas", "mach"),
                    function=_mach,
                    sampling_type="local",
                    units="auto"
                )

                


            if variable == "Erec":
                def _Erec(field, data):
                    v1 = np.array(data["amrvac", "m1"]) / np.array(data["amrvac", "rho"]) * 11645084.295622544
                    v2 = np.array(data["amrvac", "m2"]) / np.array(data["amrvac", "rho"]) * 11645084.295622544
                    c  = 29979245800.0

                    return (
                            0.001*np.array(data["amrvac", "j3"]) * 1.5896466380078866E-009 * 1164508429562254.5 + 
                            np.array(data["amrvac", "b1tot"] * 1.9976088799077159 * v2) / c  - 
                            np.array(data["amrvac", "b2tot"] * 1.9976088799077159 * v1) / c
                    )

                self.ds.add_field(
                    name=("gas", "Erec"),
                    function=_Erec,
                    sampling_type="local",
                    units="auto"
                ) 

            if variable == "pmag2min":
                def _pmag2min(field, data):
                    return (
                            -data["amrvac", "pmag2"]
                    )

                self.ds.add_field(
                    name=("gas", "pmag2min"),
                    function=_pmag2min,
                    sampling_type="local",
                    units="auto"
                )
                
            # Schlieren is calculated separately
            if variable == "schlieren":
                # Current density magnitude
                def _schlieren(field, data):
                    return (
                        np.log10(np.abs(
                            data["amrvac", "gradRho"]
                        ))
                    )

                self.ds.add_field(
                    name=("gas", "schlieren"),
                    function=_schlieren,
                    sampling_type="local",
                    units="auto"
                )

            elif variable == "j":
                if "j1" in self.getAllFields() and "j2" in self.getAllFields() and "j3" in self.getAllFields():

                    # Current density magnitude
                    def _j(field, data):
                        return (
                            np.sqrt(
                              data["amrvac", "j1"]**2
                            + data["amrvac", "j2"]**2
                            + data["amrvac", "j3"]**2
                            )
                        )

                    self.ds.add_field(
                        name=("gas", "j"),
                        function=_j,
                        sampling_type="local",
                        units="auto"
                    )

                else:
                    eh.Error().notImplemented()

            elif variable == "ohm":
                # Current density magnitude
                def _ohm(field, data):
                    return (
                        0.001 * (
                            data["amrvac", "j1"]**2
                        + data["amrvac", "j2"]**2
                        + data["amrvac", "j3"]**2
                        )
                    )

                self.ds.add_field(
                    name=("gas", "ohm"),
                    function=_ohm,
                    sampling_type="local",
                    units="auto"
                )
            

                # Magnetic field magnitude
            elif variable == "FLor":
                def _FLor(field, data):
                    F1 = data["amrvac", "j2"] * data["amrvac", "b3"] - data["amrvac", "j3"] * data["amrvac", "b2"]
                    F2 = data["amrvac", "j3"] * data["amrvac", "b1"] - data["amrvac", "j1"] * data["amrvac", "b3"]
                    F3 = data["amrvac", "j1"] * data["amrvac", "b2"] - data["amrvac", "j2"] * data["amrvac", "b1"]
                    
                    return (
                        np.sqrt(
                        F1**2 + F2**2 + F3**2
                        )
                    )

                self.ds.add_field(
                    name=("gas", "FLor"),
                    function=_FLor,
                    sampling_type="local",
                    units="auto"
                )

            # Magnetic field magnitude
            elif variable == "b":
                def _B(field, data):
                    return (
                        np.sqrt(
                        data["amrvac", "b1"]**2
                        + data["amrvac", "b2"]**2
                        + data["amrvac", "b3"]**2
                        )
                    )

                self.ds.add_field(
                    name=("gas", "b"),
                    function=_B,
                    sampling_type="local",
                    units="auto"
                )

            # Velocity magnitude
            if variable == "v":
                def _v(field,data):
                    rho = np.array(data["amrvac", "rho"])
                    v1  = np.array(data["amrvac", "m1"])  / rho
                    v2  = np.array(data["amrvac", "m2"])  / rho
                    v3  = np.array(data["amrvac", "m3"])  / rho

                    return np.sqrt(v1**2 + v2**2 + v3**2)

                self.ds.add_field(
                    name=("gas", "v"),
                    function=_v,
                    sampling_type="local",
                    units="auto"
                    )

            # v1
            if variable == "v" or variable == "v1":
                def _v1(field,data):
                    rho = np.array(data["amrvac", "rho"])
                    v1  = np.array(data["amrvac", "m1"])  / rho

                    return v1

                self.ds.add_field(
                    name=("gas", "v1"),
                    function=_v1,
                    sampling_type="local",
                    units="auto"
                    )

            # v2
            if variable == "v" or variable == "v2":
                def _v2(field,data):
                    rho = np.array(data["amrvac", "rho"])
                    v2  = np.array(data["amrvac", "m2"])  / rho

                    return v2

                self.ds.add_field(
                    name=("gas", "v2"),
                    function=_v2,
                    sampling_type="local",
                    units="auto"
                    )

            # v3
            if variable == "v" or variable == "v3":
                def _v3(field, data):
                    rho = np.array(data["amrvac", "rho"])
                    v3  = np.array(data["amrvac", "m3"])  / rho

                    return v3

                self.ds.add_field(
                    name=("gas", "v3"),
                    function=_v3,
                    sampling_type="local",
                    units="auto"
                )

            # v3
            elif variable == "v13":
                def _v13(field, data):
                    rho = np.array(data["amrvac", "rho"])
                    v1  = np.array(data["amrvac", "m1"])  / rho
                    v3  = np.array(data["amrvac", "m3"])  / rho

                    return np.sqrt(v1**2 + v3**2)

                self.ds.add_field(
                    name=("gas", "v13"),
                    function=_v13,
                    sampling_type="local",
                    units="auto"
                )

            # Magnetic field magnitude
            elif variable == "btot" or variable == "S1" or variable == "S2" or variable == "S3":
                if "b1tot" in self.getAllFields() and "b2tot" in self.getAllFields() and "b3tot" in self.getAllFields(): 
                    def _Btot(field, data):
                        return (
                            np.sqrt(
                              data["amrvac", "b1tot"]**2
                            + data["amrvac", "b2tot"]**2
                            + data["amrvac", "b3tot"]**2
                            )
                        )

                    self.ds.add_field(
                        name=("gas", "btot"),
                        function=_Btot,
                        sampling_type="local",
                        units="auto"
                    )

                else:
                    eh.Error().notImplemented()

                if "E1" in self.getAllFields() and "E2" in self.getAllFields() and "E3" in self.getAllFields():
                    def _S1(field, data):
                        return (
                            
                            data["amrvac", "E2"] * data["amrvac", "b3tot"]**2
                        -data["amrvac", "E3"] * data["amrvac", "b2tot"]**2
                            
                        )

                    self.ds.add_field(
                        name=("gas", "S1"),
                        function=_S1,
                        sampling_type="local",
                        units="auto"
                    )

                    def _S2(field, data):
                        return (
                            
                        -data["amrvac", "E1"] * data["amrvac", "b3tot"]**2
                        +data["amrvac", "E3"] * data["amrvac", "b1tot"]**2
                            
                        )

                    self.ds.add_field(
                        name=("gas", "S2"),
                        function=_S2,
                        sampling_type="local",
                        units="auto"
                    )

                    def _S3(field, data):
                        return (
                            
                            data["amrvac", "E1"] * data["amrvac", "b2tot"]**2
                        -data["amrvac", "E2"] * data["amrvac", "b1tot"]**2
                            
                        )

                    self.ds.add_field(
                        name=("gas", "S3"),
                        function=_S3,
                        sampling_type="local",
                        units="auto"
                    )


            # Magnetic tension
            elif variable == "curv":
                if "curv1" in self.getAllFields() and "curv2" in self.getAllFields() and "curv3" in self.getAllFields():
                    def _curv(field, data):
                        return np.sqrt(np.array(data["amrvac", "curv1"])**2 
                                    + np.array(data["amrvac", "curv2"])**2 
                                    + np.array(data["amrvac", "curv3"])**2)

                    self.ds.add_field(
                        name=("gas", "curv"),
                        function=_curv,
                        sampling_type="local",
                        units="auto"
                    )

                else:
                    eh.Error().notImplemented()

            if self.get_mhd_energy(): 
                
                # Pressure
                if variable == "p":
                    def _p(field,data):
                        e   = np.array(data["amrvac", "e"])
                        return e * (self.ds.parameters["gamma"] - 1.)

                    self.ds.add_field(
                        name=("gas", "p"),
                        function=_p,
                        sampling_type="local",
                        units="auto"
                        )

                elif variable == "netheats":
                    if "H0" in self.getAllFields() and "H1" in self.getAllFields() and "Lambda" in self.getAllFields():
                        # Net heating
                        def _netheats(field, data):
                            return (
                                np.array(data["amrvac", "H0"]) + np.array(data["amrvac", "H1"]) - np.array(data["amrvac", "Lambda"])
                            )

                        self.ds.add_field(
                            name=("gas", "netheats"),
                            function=_netheats,
                            sampling_type="local",
                            units="auto"
                        )

                    eh.Error().notImplemented()

                elif variable == "netheat":
                    if "H0" in self.getAllFields() and "Lambda" in self.getAllFields():
                        # Net heating
                        def _netheat(field, data):
                            return (
                                np.array(data["amrvac", "H0"]) - np.array(data["amrvac", "Lambda"])
                            )

                        self.ds.add_field(
                            name=("gas", "netheat"),
                            function=_netheat,
                            sampling_type="local",
                            units="auto"
                        )

                    elif "H" in self.getAllFields() and "Lambda" in self.getAllFields():
                        # Net heating
                        def _netheat(field, data):
                            return (
                                np.array(data["amrvac", "H"]) - np.array(data["amrvac", "Lambda"])
                            )

                        self.ds.add_field(
                            name=("gas", "netheat"),
                            function=_netheat,
                            sampling_type="local",
                            units="auto"
                        )

                    else:
                        eh.Error().notImplemented()
    
    # Initialise class variables
    def initialiseVariables(self):
        # Check if user assigned the bounds of the system
        lower_bounds = np.array([self.dict_dft["x1min"], self.dict_dft["x2min"], self.dict_dft["x3min"]])
        upper_bounds = np.array([self.dict_dft["x1max"], self.dict_dft["x2max"], self.dict_dft["x3max"]])
        if (all(lower_bounds) != "min") or (all(upper_bounds) != "max"): 
            self.clipLocation(self.dict_arg['amr_level'], permanent=True)

    # Returns the maximum refinement level (in AMR standard, i.e. refinement_level = 1 is equal to no AMR)
    def getMaxAMRLevel(self):
        level   = 0
        dat_amr = self.ds.parameters["levmax"]
        usr_amr_level = self.dict_arg["amr_level"]

        if usr_amr_level != -1: level = usr_amr_level
        else: level = dat_amr

        return level

    # Prints the physical units
    def printUnits(self):
        print("Unit density        :{0:16.5e}".format(self.full_ad.ds.density_unit))
        print("Unit length         :{0:16.5e}".format(self.full_ad.ds.length_unit))
        print("Unit magnetic field :{0:16.5e}".format(self.full_ad.ds.magnetic_unit))
        print("Unit mass           :{0:16.5e}".format(self.full_ad.ds.mass_unit))
        print("Unit pressure       :{0:16.5e}".format(self.full_ad.ds.pressure_unit))
        print("Unit temperature    :{0:16.5e}".format(self.full_ad.ds.temperature_unit))
        print("Unit time           :{0:16.5e}".format(self.full_ad.ds.time_unit))
        print("Unit velocity       :{0:16.5e}".format(self.full_ad.ds.velocity_unit))

    # Print all the field units of the .dat file
    def printAllFieldUnits(self):
        for un in dir(self.full_ad.ds):
            if "_unit" in un: 
                print("{0:10s}".format(un))

    def getAllUnits(self):
        variables   = self.getAllFields()

        units       = []
        x1_str, x2_str, x3_str, dx1_str, dx2_str, dx3_str = self.getCoordinates()

        for i, variable in enumerate(variables):
            unit = None
            if variable == "rho":
                unit = str(self.full_ad.ds.density_unit.units)

            elif variable in ("b1", "b2", "b3"):
                unit = str(self.full_ad.ds.magnetic_unit.units)

            elif variable in ("m1", "m2", "m3"):
                unit = str(self.full_ad.ds.velocity_unit.units)

            elif variable == "e":
                unit = str(self.full_ad.ds.pressure_unit.units)

            elif variable in (x1_str, x2_str, x3_str):
                unit = str(self.full_ad.ds.length_unit.units)

            else:
                unit = "code"

            units.append(unit)
        return units


    def getUnitFactor(self, variable):
        factor = 1.e0

        if self.enable_units:
            if variable == "rho": factor = float(self.full_ad.ds.density_unit)
            elif variable in ("b1", "b2", "b3"): factor = float(self.full_ad.ds.magnetic_unit)
            elif variable in ("m1", "m2", "m3"): factor = float(self.full_ad.ds.velocity_unit) * float(self.full_ad.ds.density_unit)
            elif variable == "e": factor = float(self.full_ad.ds.pressure_unit)
        
        return factor

    def getUnit(self, variable):
        unit = ""
        if not self.enable_units: unit = r"$\mathrm{code} \ \mathrm{unit}$"
        else:
            if variable == "rho": unit = r"$\mathrm{g} \,cdot \, \mathrm{cm}^{-3})$"
            elif variable in ("b1", "b2", "b3"): unit = r"$\mathrm{G}$"
            elif variable in ("m1", "m2", "m3"): unit = r"$\mathrm{g} \,cdot \, \mathrm{cm}^{-2}) \,cdot \, \mathrm{s}^{-1})$"
            elif variable in ("v1", "v2", "v3"): unit = r"$\mathrm{cm} \,cdot \, \mathrm{s}^{-1})$"
            elif variable == "Te": unit = r"$\mathrm{MK}$"
            elif variable == "beta": unit = r""
            elif variable in "p": unit = r"$\mathrm{dyne} \,cdot \, \mathrm{cm^{-2}}$"
            elif variable == "time": unit = r"$\mathrm{s}$"
            else:
                print("Variable has no assigned unit. Setting unit to zero.")
                unit = ""
            
        return unit

    # Return all the fields
    def getAllFields(self):
        fields      = np.array(self.ds.field_list, dtype=str)
        variables   = fields[:,1]
        x1_str, x2_str, x3_str, dx1_str, dx2_str, dx3_str  = self.getCoordinates()

        # Add Coordinates
        variables   = np.insert(variables, 0, x3_str)
        variables   = np.insert(variables, 0, x2_str)
        variables   = np.insert(variables, 0, x1_str)
        return variables

    def get_mhd_energy(self):
        return "e" in self.getAllFields()

    # Get the current time of the data
    def getTime(self):
        time = float(self.ds.current_time) * float(self.ds.time_unit) 
        if not self.enable_units: time = self.ds.parameters["time"]
        return time
    
    # Transforms the yt object into a readable numpy object by creating a uniform mesh. 
    # Arguments are:
    # -- level_amrvac (int): level of the AMR as noted in the .par file
    # -- variables (str): variables to regrid. Add space between each variable for multiple 
    #    regrids. For example: variables = "x y z density Te"
    # Returns are:
    # -- regriddedData (dict): dictionary of the regridded variables
    def regridData(self, level_amrvac):
        print("Regridding data")
        regriddedData = None
        ds    = self.ds

        level = level_amrvac - 1

        dimensions = self.getDimensions()
        
        if self.dict_arg["dimension"] == 2.5:
            slc = ds.slice(2, 0.0, center = (ds.domain_left_edge+ds.domain_right_edge)/2.)
            regriddedData  = slc.to_frb(width = ds.domain_width[0], height = ds.domain_width[1], resolution = (ds.domain_dimensions*ds.refine_by**level)[0:2])
    

        elif self.dict_arg["dimension"] == 3:
            regriddedData  = ds.r[::2**level*dimensions[0]*1j, ::2**level* dimensions[1]*1j, ::2**level*dimensions[2]*1j]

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
        return self.ds.parameters["nleafs"]

    # Returns the dimensions of the grid
    def getDimensions(self):
        return np.array(self.ds.domain_dimensions, dtype=np.int64)

    # Returns the physical boundaries of the grid
    def getBoundariesGrid(self):
        lower_bounds    = np.zeros(3)
        upper_bounds    = np.zeros(3)

        lower_bounds[:]    = np.array(self.ds.domain_left_edge, dtype=float) 
        upper_bounds[:]    = np.array(self.ds.domain_right_edge, dtype=float)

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


        user_bounds_lower = np.array([self.dict_dft["x1min"], self.dict_dft["x2min"], self.dict_dft["x3min"]])
        user_bounds_upper = np.array([self.dict_dft["x1max"], self.dict_dft["x2max"], self.dict_dft["x3max"]])

        # Check if user bounds are compatible with grid bounds
        if user_bounds_lower[0] != "min":  lower_bounds[0] = max(float(user_bounds_lower[0]), lower_bounds[0])
        if user_bounds_lower[1] != "min":  lower_bounds[1] = max(float(user_bounds_lower[1]), lower_bounds[1])
        if user_bounds_lower[2] != "min":  lower_bounds[2] = max(float(user_bounds_lower[2]), lower_bounds[2])

        if user_bounds_upper[0] != "max":  upper_bounds[0] = min(float(user_bounds_upper[0]), upper_bounds[0]) 
        if user_bounds_upper[1] != "max":  upper_bounds[1] = min(float(user_bounds_upper[1]), upper_bounds[1]) 
        if user_bounds_upper[2] != "max":  upper_bounds[2] = min(float(user_bounds_upper[2]), upper_bounds[2]) 

        if any(lower_bounds > upper_bounds) or any(upper_bounds < lower_bounds): eh.Error().incompatibleBounds()


        #if self.getGeometry() == "cartesian":
        #    lower_bounds[:] *= float(self.ds.length_unit) 
        #    upper_bounds[:] *= float(self.ds.length_unit)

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

        max_amr_level = self.getMaxAMRLevel() - 1
        boundaries_block_dx1            = ((grid_max_x1 - grid_min_x1) / nx1) * block_nx1 * 2**(-max_amr_level)   
        boundaries_block_dx2            = ((grid_max_x2 - grid_min_x2) / nx2) * block_nx2 * 2**(-max_amr_level)
        boundaries_block_dx3            = ((grid_max_x3 - grid_min_x3) / nx3) * block_nx3 * 2**(-max_amr_level)

        boundaries_block_x1             = np.arange(grid_min_x1, grid_max_x1,boundaries_block_dx1) #* 2**(-max_amr_level)     
        boundaries_block_x2             = np.arange(grid_min_x2, grid_max_x2,boundaries_block_dx2) #* 2**(-max_amr_level)
        boundaries_block_x3             = np.arange(grid_min_x3, grid_max_x3,boundaries_block_dx3) #* 2**(-max_amr_level)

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

        dx1_lvlone                      = self.calcDifferentialsAtLevelOne()[0]
        refinementLevel_AMRVAC          = self.calcAMRLevelOfBlock(dx1, dx1_lvlone)
        refinementLevel                 = refinementLevel_AMRVAC - 1

        blockSize                       = standardBlockVolume * 2**refinementLevel
        return blockSize 


    # Calculates the cell dimensions at refinement level 1
    def calcDifferentialsAtLevelOne(self):
        dimensions_grid                         = self.getDimensions()
        boundaries_grid                         = self.getBoundariesGrid()

        size_grid                               = boundaries_grid[:,1] - boundaries_grid[:,0]
        return np.array(size_grid / dimensions_grid)

    def calcSmallestDifferential(self):
        dx_lvl1 = self.calcDifferentialsAtLevelOne()
        max_amr = self.getMaxAMRLevel()

        return  dx_lvl1 * 2**(-(max_amr - 1))

    # Finds the refinement level based on cell dimensions.
    # Note that no refinement means level 1 (AMRVAC standard)
    # Arguments are:
    # -- differential (float): the dx/dy/dz of a block
    # -- differenial_lvlone (float): the dx/dy/dz when refinement level is equal to one
    # Returns:
    # -- integer of the refinement level  (AMRVAC standard)
    def calcAMRLevelOfBlock(self, differential, differenial_lvlone):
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

    
    # Points data to the corresponding converter depending on the data structure
    def pointToCellData(self, ad):
        # Unstructured grid
        if self.dict_arg["amr_level"] == -1:
            return self.unstructuredGridToCellData(ad)

        # Uniform grid
        else:
            return self.uniformGridToCellData(ad)


    # Convert amrvac point data into cell data for an unstructured grid. (Note that amrvac saves cell centres)
    # Returns a tuple [corners, cell_references] where 
    # -- corners (array): (8 * N x 3)-array with coordinates of every cell corner
    # -- cell_references (array): (N x 8)-array with references within the 'corners' variable
    def unstructuredGridToCellData(self, grid):
        x1_str, x2_str, x3_str, dx1_str, dx2_str, dx3_str = self.getCoordinates()

        N_points = grid[x1_str].size

        N_cellcorners           = 8 * N_points
        corners                 = np.zeros((N_cellcorners, 3)) 
        cell_references         = np.zeros((N_points, 9), dtype=np.int64)
        cell_references[:, 0]   = 8

        offset  = np.arange(0, 8, 1, dtype=int) * N_points
        x1      = np.array(grid[x1_str], dtype=float)
        x2      = np.array(grid[x2_str], dtype=float)
        x3      = np.array(grid[x3_str], dtype=float)            
        dx      = np.array(grid[dx1_str], dtype=float)
        dy      = np.array(grid[dx2_str], dtype=float)
        dz      = np.array(grid[dx3_str], dtype=float)

        # Calculate cell corners
        corners[offset[0] : offset[0] + N_points]  = np.stack((x1 - dx/2., x2 - dy/2., x3 - dz/2.), axis=1)
        corners[offset[1] : offset[1] + N_points]  = np.stack((x1 + dx/2., x2 - dy/2., x3 - dz/2.), axis=1)  
        corners[offset[2] : offset[2] + N_points]  = np.stack((x1 + dx/2., x2 + dy/2., x3 - dz/2.), axis=1)  
        corners[offset[3] : offset[3] + N_points]  = np.stack((x1 - dx/2., x2 + dy/2., x3 - dz/2.), axis=1)  
        corners[offset[4] : offset[4] + N_points]  = np.stack((x1 - dx/2., x2 - dy/2., x3 + dz/2.), axis=1)  
        corners[offset[5] : offset[5] + N_points]  = np.stack((x1 + dx/2., x2 - dy/2., x3 + dz/2.), axis=1)  
        corners[offset[6] : offset[6] + N_points]  = np.stack((x1 + dx/2., x2 + dy/2., x3 + dz/2.), axis=1)  
        corners[offset[7] : offset[7] + N_points]  = np.stack((x1 - dx/2., x2 + dy/2., x3 + dz/2.), axis=1) 

        # Write cell references in the array
        cell_references[:,1] = np.arange(0*N_points,   N_points, 1)  
        cell_references[:,2] = np.arange(1*N_points, 2*N_points, 1)  
        cell_references[:,3] = np.arange(2*N_points, 3*N_points, 1) 
        cell_references[:,4] = np.arange(3*N_points, 4*N_points, 1)  
        cell_references[:,5] = np.arange(4*N_points, 5*N_points, 1)  
        cell_references[:,6] = np.arange(5*N_points, 6*N_points, 1)  
        cell_references[:,7] = np.arange(6*N_points, 7*N_points, 1)  
        cell_references[:,8] = np.arange(7*N_points, 8*N_points, 1) 

        return [corners, cell_references]

    # Transforms the (regridded) data into cell data
    def uniformGridToCellData(self, grid):
        x1_str, x2_str, x3_str, dx1_str, dx2_str, dx3_str = self.getCoordinates()

        if self.dict_arg["amr_level"] != -1:
            N_points = grid[x1_str].size

            N_cellcorners           = 8 * N_points
            corners                 = np.zeros((N_cellcorners, 3)) 
            cell_references         = np.zeros((N_points, 9), dtype=np.int64)
            cell_references[:, 0]   = 8

            offset  = np.arange(0, 8, 1, dtype=int) * N_points
            x1      = np.array(grid[x1_str], dtype=float)
            x2      = np.array(grid[x2_str], dtype=float)
            x3      = np.array(grid[x3_str], dtype=float)            
            dx, dy, dz              = self.calcSmallestDifferential()

            # Calculate cell corners
            corners[offset[0] : offset[0] + N_points]  = np.stack((x1 - dx/2., x2 - dy/2., x3 - dz/2.), axis=1)
            corners[offset[1] : offset[1] + N_points]  = np.stack((x1 + dx/2., x2 - dy/2., x3 - dz/2.), axis=1)  
            corners[offset[2] : offset[2] + N_points]  = np.stack((x1 + dx/2., x2 + dy/2., x3 - dz/2.), axis=1)  
            corners[offset[3] : offset[3] + N_points]  = np.stack((x1 - dx/2., x2 + dy/2., x3 - dz/2.), axis=1)  
            corners[offset[4] : offset[4] + N_points]  = np.stack((x1 - dx/2., x2 - dy/2., x3 + dz/2.), axis=1)  
            corners[offset[5] : offset[5] + N_points]  = np.stack((x1 + dx/2., x2 - dy/2., x3 + dz/2.), axis=1)  
            corners[offset[6] : offset[6] + N_points]  = np.stack((x1 + dx/2., x2 + dy/2., x3 + dz/2.), axis=1)  
            corners[offset[7] : offset[7] + N_points]  = np.stack((x1 - dx/2., x2 + dy/2., x3 + dz/2.), axis=1) 

            # Write cell references in the array
            cell_references[:,1] = np.arange(0*N_points,   N_points, 1)  
            cell_references[:,2] = np.arange(1*N_points, 2*N_points, 1)  
            cell_references[:,3] = np.arange(2*N_points, 3*N_points, 1) 
            cell_references[:,4] = np.arange(3*N_points, 4*N_points, 1)  
            cell_references[:,5] = np.arange(4*N_points, 5*N_points, 1)  
            cell_references[:,6] = np.arange(5*N_points, 6*N_points, 1)  
            cell_references[:,7] = np.arange(6*N_points, 7*N_points, 1)  
            cell_references[:,8] = np.arange(7*N_points, 8*N_points, 1) 

            return [corners, cell_references]
        else:
            eh.Error().NoUniformGrid()

    # Clip data based on the location
    def clipLocation(self, amr_level, ad = None, permanent = False):
        unit_length         = float(self.ds.length_unit)
        boundaries          = self.getBoundariesCuttedGrid()
        x1min, x2min, x3min    = boundaries[:, 0] 
        x1max, x2max, x3max    = boundaries[:, 1] 
        dimension = self.dict_arg["dimension"]

        cut_ad = self.full_ad
        if ad is not None: cut_ad = ad

        x1_str, x2_str, x3_str, dx1_str, dx2_str, dx3_str = self.getCoordinates()

        # Unstructured Grid
        if amr_level == -1:
            cut_ad = cut_ad.cut_region(['(obj["{0:s}"] > {1:f})'.format(x1_str, float(x1min)*unit_length)])
            cut_ad = cut_ad.cut_region(['(obj["{0:s}"] > {1:f})'.format(x2_str, float(x2min)*unit_length)])
            if dimension == 3: cut_ad = cut_ad.cut_region(['(obj["{0:s}"] > {1:f})'.format(x3_str, float(x3min)*unit_length)])

            cut_ad = cut_ad.cut_region(['(obj["{0:s}"] < {1:f})'.format(x1_str, float(x1max)*unit_length)])
            cut_ad = cut_ad.cut_region(['(obj["{0:s}"] < {1:f})'.format(x2_str, float(x2max)*unit_length)])
            if dimension == 3: cut_ad = cut_ad.cut_region(['(obj["{0:s}"] < {1:f})'.format(x3_str, float(x3max)*unit_length)])

        # Uniform Grid
        else:
            mask    = np.ones(shape=np.shape(cut_ad[x1_str]), dtype=bool)
            
            mask_tmp_x  = cut_ad[x1_str] > float(x1min)*unit_length
            mask        = mask & mask_tmp_x
            mask_tmp_y  = cut_ad[x2_str] > float(x2min)*unit_length
            mask        = mask & mask_tmp_y
            if dimension == 3: 
                mask_tmp_z  = cut_ad[x3_str] > float(x3min)*unit_length
                mask        = mask & mask_tmp_z

            mask_tmp_x    = cut_ad[x1_str] < float(x1max)*unit_length
            mask        = mask & mask_tmp_x
            mask_tmp_y    = cut_ad[x2_str] < float(x2max)*unit_length
            mask        = mask & mask_tmp_y
            if dimension == 3: 
                mask_tmp_z    = cut_ad[x3_str] < float(x3max)*unit_length
                mask        = mask & mask_tmp_z

            cut_ad = self.clipUniformGrid(cut_ad, mask)

        self.cut_ad = cut_ad

        return cut_ad


    # Cut the uniform data using a mask
    def clipUniformGrid(self, ad, mask):
        field_list      = self.getNecessaryVariables()
        coordinates     = self.getCoordinates()
        x1              = coordinates[0]
        x2              = coordinates[1]
        x3              = coordinates[2]

        field_list.add(x1)
        field_list.add(x2)
        if self.dict_arg["dimension"] == 3: field_list.add(x3)
        
        field_list = list(field_list)

        # Mask 
        if len(np.shape(mask)) > 1:
            if self.dict_arg["dimension"] > 2.:
                index_x2min_array = np.argwhere(mask[:,0] == True)
                index_x2max_array = None
                index_x1min_array = np.argwhere(mask[0] == True)
                index_x1max_array = None

                index_x1min =  0
                index_x1max = -1
                index_x2min =  0
                index_x2max = -1
                if len(index_x2min_array) > 0: 
                    index_x2min = index_x2min_array[0][0]
                    index_x2max_array = np.argwhere(mask[:,0][index_x2min: ] == False)

                if len(index_x2max_array) > 0: index_x2max = index_x2max_array[0][0]
                if len(index_x1min_array) > 0: 
                    index_x1min = index_x1min_array[0][0]
                    index_x1max_array = np.argwhere(mask[0][index_x1min: ] == False)
                if len(index_x1max_array) > 0: index_x1max = index_x1max_array[0][0]

                for field in field_list:
                    ad[field] = ad[field][index_x2min:index_x2max, index_x1min:index_x2max] 

            else:
                eh.Error().notImplemented()

        else:
            for field in field_list:
                ad[field] = ad[field][mask] 

        return ad


    # Clip data based on the scalar value
    def clipScalar(self, ad, variable, vlim1, vlim2, amr_level, tolerance = 1.e-3):
        minval = float(ad[variable].min()) * (1 - tolerance)
        maxval = float(ad[variable].max()) * (1 + tolerance)

        if vlim1 != "min": minval = vlim1
        if vlim2 != "max": maxval = vlim2

        cut_ad    = None
        # Unstructured Grid
        if amr_level == -1:
            cut_ad = ad.cut_region([
                '(obj["{0:s}"] >= {1:e}) & \
                 (obj["{0:s}"] <= {2:e})'.format(variable, minval, maxval)
            ])
        
        else:
            mask    = (ad[variable] > minval) & (ad[variable] < maxval) & (ad[variable] != 0.)
            cut_ad  = self.clipUniformGrid(ad, mask)

        return cut_ad

    # Calculates the boundary for a thin slice in the ad file. This has the advantage that
    # pyvista will only receive a thin slice rather than the entire ad file
    # Arguments are
    # -- index (int): index of the slice in the defaultSettings.json file
    #
    # Returns:
    # -- slice_bounds (array): (2x3) array with first row the min bound and second row the max bound
    #
    # Notes:
    # -- Currently, only slices parallel to the coordinate planes are allowed
    # -- We only need a fraction of the ad file, hence we clip the ad by location
    def calcSliceBounds(self, index):
        unit_length  = float(self.ds.length_unit)
        slice_origin = self.dict_dft["slice_origin"][index]
        slice_normal = self.dict_dft["slice_coordinate_plane"][index]

        # Normalise
        slice_normal_nml = slice_normal / np.max(slice_normal)

        # Check if the slice is parallel to a coordinate plane
        if np.sum(slice_normal_nml) != 1.: eh.Error().SliceNotParallelToCoordinatePlane(slice_normal)

        # Cut the slice in the appropriate direction
        direction_index     = np.argmax(slice_normal_nml != 0.)

        dx                  = self.calcDifferentialsAtLevelOne()[direction_index] / unit_length

        slice_cut_min       = slice_origin[direction_index] - dx
        slice_cut_max       = slice_origin[direction_index] + dx

        # Create boundary array
        slice_min_x = self.dict_dft["x1min"]
        slice_max_x = self.dict_dft["x2max"]
        slice_min_y = self.dict_dft["x3min"]
        slice_max_y = self.dict_dft["x1max"]
        slice_min_z = self.dict_dft["x2min"]
        slice_max_z = self.dict_dft["x3max"]

        slice_bounds_min = [slice_min_x, slice_min_y, slice_min_z]
        slice_bounds_max = [slice_max_x, slice_max_y, slice_max_z]

        slice_bounds_min[direction_index] = slice_cut_min
        slice_bounds_max[direction_index] = slice_cut_max

        return [slice_bounds_min, slice_bounds_max]


    # Returns an array providing the slice array
    # Arguments:
    # -- plane (str)   : 'x', 'y' or 'z'
    # -- c0 (float)    : the constant coordinate of the plane in code units
    # -- uniform (bool): whether the array should be made uniform or not
    def getSliceArray(self, plane, c0, uniform=False, tolerance=0.01):
        slice_data  = None

        # We create an offset to stay in the bounds of the grid
        dx       = np.min(self.calcSmallestDifferential()) / float(self.ds.length_unit)
        c0_new   = np.sign(c0) * (np.abs(c0) - tolerance * dx)

        if uniform:
            level       = self.getMaxAMRLevel() - 1
            nx, ny, nz  = self.getDimensions()

            if plane.lower() == 'x':    slice_data = self.ds.r[c0_new, ::2**level*ny*1j, ::2**level*nz*1j]
            elif plane.lower() == 'y':  slice_data = self.ds.r[::2**level*nx*1j, c0_new, ::2**level*nz*1j]
            else:                       slice_data = self.ds.r[::2**level*nx*1j, ::2**level*ny*1j, c0_new]
        
        else:
            if plane.lower() == 'x':    slice_data = self.ds.r[c0_new, :, :]
            elif plane.lower() == 'y':  slice_data = self.ds.r[:, c0_new, :]
            else:                       slice_data = self.ds.r[:, :, c0_new]

        return slice_data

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
        x1_str, x2_str, x3_str, dx1_str, dx2_str, dx3_str = self.getCoordinates()

        N                       = ad[x1_str].size
        coordinates_array       = np.zeros((3, N)) 
        coordinates_array[0, :] = np.array(ad[x1_str])
        coordinates_array[1, :] = np.array(ad[x2_str])
        coordinates_array[2, :] = np.array(ad[x3_str])

        # This variable is not an array but a list, see 'Notes' of associated function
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
        block_indices_x1        = []
        block_indices_x2        = []
        block_indices_x3        = []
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
                if n_indices != 0: 
                    block_indices_x1 += list(indices)

            if i < i2_max:
                indices             = np.where(sign_x[1] <= 0)[0]
                n_indices           = len(indices)
                if n_indices != 0: 
                    block_indices_x2 += list(indices)

            if i < i3_max:
                indices             = np.where(sign_x[2] <= 0)[0]
                n_indices           = len(indices)
                if n_indices != 0: 
                    block_indices_x3 += list(indices)

        block_indices = set()
        block_indices.update(block_indices_x1)
        block_indices.update(block_indices_x2)
        block_indices.update(block_indices_x3)
        block_indices = np.array(list(block_indices))
        block_indices = np.sort(block_indices)
        return block_indices

