import getopt, textwrap, sys
import texthandling as th
import errorhandling as eh
import filehandling as fh
import numpy as np

class Order:

    # Initialise 
    def __init__(self, dict_dft):
        # Setup
        self.dimension                  = -1
        self.log                        = False
        
        # Visualisation
        self.visualise                  = False
        self.plot_volume                = False
        self.plot_streamlines           = False
        self.plot_slice                 = False
        self.plot_vector                = False
        self.screenshot                 = None
        self.path                       = None
        self.volume_scalar              = None
        self.streamlines_scalar         = None
        self.terminal_execution         = False
        self.plot_streamlines_pyvista   = False
        self.index                      = -1
        self.amr_level                  = -1
        self.np                         = 1
        self.ruler                      = False
        self.slice_scalar               = None
        self.dict_dft                   = dict_dft
        self.filter_streamlines         = False
        self.sclim                      = None          # streamline colour limits
        self.vclim                      = None          # volume colour limits
        self.slclim                     = None          # Slice colour limits
        # volume limits for clipping. Since a None object would not work here 
        # (see func dp.pointToCell()), give it a standard value.
        self.vlim                       = ["min", "max"]  
        self.visrays                    = None    
        self.vector_scalar              = None
        self.frc_origin                 = False
        self.alter_def_stgs             = False
        
        # Quantification
        self.quantify                   = False
        self.data_type                  = None
        self.quantitative_scalar        = None
        self.ray                        = None
        self.ray_start                  = None
        self.ray_end                    = None
        self.write_mode                 = None
        self.calcsl                     = False

        # Synthesise
        self.synthesise                 = False
        self.wavelengths                = None
        self.ires                       = False

        # Animation
        self.animate_start_number       = False
        # Miscellaneous
        self.dat_loaded                 = True

        argv = sys.argv[1:]

        # If ran from the terminal
        if self.executedFromTerminal(argv): self.readCommand(argv)

        # If ran from the IDE (for debugging)
        else: 
            # Debugging Visualisation
            dimension           = 3
            plot_volume         = True
            plot_streamlines    = True
            vsc                 = "Te"
            ssc                 ="Te"
            path                = r"/run/media/diond/MyBook/amrvac/tests/levitation_condensation_3D/final_better_refinement/data/lvl5"
            #path                = r"~/Downloads/"
            index               = "0"
            slclim               = "0.5:1 0.5:1.5"
            vlim                = "0.8:0.9"
            vclim               = "0.:1.8"
            np                  = 1
            ss                  = "ky_blob_2"
            slice_scalar        = "v"
            amr_level           = 4
            visrays             = "ycenter"
            vector_scalar       = "v"

            # Debugging quantisation
            dt  = 'dt'
            qsc = 'energy'
            ray = "ycenter"
            rs  = "[1., 1., 1.]"
            re  = "[1., 1., 2.]"
            wm  = 'a'

            # Synthesise
            wavelengths = "193"

            argv = ["python ", "-v", "-p", path, "-d", dimension, "--vsc", vsc, "--vlim", vlim, "--index", index]
            print(argv)
            self.readCommand(argv[1:])

        self.checkInput()

    # Checks if the program is ran from the terminal
    def executedFromTerminal(self, argv):
        if len(argv) != 0:  self.terminal_execution = True
        else:               self.terminal_execution = False

        return self.terminal_execution

    # Checks if the script has been run from the terminal
    def checkInput(self):
        user_path = fh.Path(self.path)

        # Basics
        if self.dimension not in [2, 2.5, 3]: eh.Error().dimensionNotProvided()

        if (not self.quantify) and (not self.visualise) and (not self.synthesise): eh.Error().chooseMode()

        if (not self.dat_loaded) and (self.quantify or self.visrays or self.plot_volume or self.plot_slice or self.synthesise):
            eh.Error().datNotLoaded()


        if user_path.is_file: eh.Error().pathNotDirectory()

        if self.validIndex(): self.reformatIndex()

        if self.visualise:
            if self.screenshot is not None: 
                for screenshot in self.screenshot:
                    self.checkString("ss", screenshot)

            if self.sclim is not None: self.sclim = self.reformatRanges(self.sclim, float, "sclim")

            if self.vclim is not None: self.vclim = self.reformatRanges(self.vclim, float, "vclim")

            if self.slclim is not None: self.slclim = self.reformatRanges(self.slclim, float, "vclim")

            if self.vlim != ["min", "max"]: self.vlim = self.reformatRanges(self.vlim, float, "vlim")

            if (self.amr_level != -1) and (self.amr_level < 1): eh.Error().AMRLevelNotInt()

            if (self.vector_scalar is not None):
                if (self.vector_scalar.lower() not in ["", "v", "b", "btot", "s"]): eh.Error().wrongVectorScalar()

        if self.quantify:

            if self.calcsl:
                eh.Error().notImplemented()
                
            if self.quantitative_scalar is None and self.ray is None:
                eh.Error().qscOrRay()

            # Additional quantities
            if self.quantitative_scalar is not None:
                if self.data_type is None:
                    eh.Error().noArgument("--dt")

                dt_set_dft  = {"sl", "dt"}
                dt_set_user = set(self.data_type)
                if len(dt_set_user) == 0:
                    eh.Error().noArgument("--dt")

                if len(dt_set_user.union(dt_set_dft)) > 2:
                    eh.Error().unknownDataType()

                variables_list = self.quantitative_scalar
                if (len(self.data_type) > 1) and (len(self.data_type) != len(self.quantitative_scalar)):
                    eh.Error().mismatchArguments("--qsc", "--dt")
        
                if self.write_mode is not None:
                    write_modes = set(("a", "w"))
                    write_modes_user = set(self.write_mode)
                    if len(write_modes.union(write_modes_user)) > 2: eh.Error().unknownWriteMode()

            # Rays
            if (self.ray is not None) or (self.visrays is not None):
                path_object = fh.Path(self.path)

                # Check if ray has valid characters and count newly defined rays
                n_unknown_rays            = 0
                json_file_ray_format    = fh.json_file_ray_format
                for ray in self.ray:
                    self.checkString("--ray", ray)

                    ray_json    = json_file_ray_format.format(ray)
                    if not path_object.JSONFileExists(ray_json):
                        n_unknown_rays += 1

                # If ray does not exist, rs and re must be provided
                if n_unknown_rays != 0:
                    if self.ray_start is None or self.ray_end is None:
                        eh.Error().rayCoordinatesUnknown(n_unknown_rays, 0, 0)

                    # Reformat string into lists for rs and re
                    ray_start   = []
                    ray_end     = []
                    for list_string in self.ray_start:
                        list_python = self.reformatList(list_string, "--rs")
                        ray_start.append(list_python)

                    for list_string in self.ray_end:
                        list_python = self.reformatList(list_string, "--re")
                        ray_end.append(list_python)

                    self.ray_start  = ray_start
                    self.ray_end    = ray_end
                    if (len(self.ray_start) != n_unknown_rays) or (len(self.ray_end) != n_unknown_rays):
                        eh.Error().rayCoordinatesUnknown(n_unknown_rays, len(self.ray_start), len(self.ray_end))

        if self.synthesise:
            for wl in self.wavelengths:
                    if wl not in (94, 131, 171, 193, 211, 304, 335): 
                        eh.Error().incorrectWavelength()

        # Multiple file processing
        if all(self.index != -1):
            if (self.plot_volume or self.plot_slice or (self.data_type == "dt")) and not self.indexExists(self.index[0], "dat"): eh.Error().indexNotFound(self.index[0])

            if (self.plot_volume or self.plot_slice or (self.data_type == "dt")) and not self.indexExists(self.index[1], "dat"): eh.Error().indexNotFound(self.index[1])

            if (self.plot_streamlines or (self.data_type == "sl")) and not self.indexTextExists(self.index[0]):
                eh.Error().noTxtFiles(self.index[0])

            if (self.plot_streamlines or (self.data_type == "sl")) and  not self.indexTextExists(self.index[1]): 
                eh.Error().noTxtFiles(self.index[1])

        # Can only process all files if screenshot is enabled
        if (all(self.index == -1) or (self.index[0] < self.index[1])) and (self.screenshot is None) and self.visualise: 
            eh.Error().allFilesNoScreenshot()

        # If index == -1, then index 0 has to be present
        if (all(self.index == -1)) and (not self.indexExists(0, 'dat')) and (not self.indexExists(0, "txt")): eh.Error().processAllFilesNoZero()

    # Reads the command line from the terminal
    def readCommand(self, argv):
        try:
            opts, args = getopt.getopt(argv, "hp:l:qvsd:", 
                                       ["help", "path=", "d=", "amr_level=", "ss=", "sl", 
                                        "vl", "vsc=", "ssc=", "index=", "sclim=", "log",
                                        "vlim=", "vclim=", "slclim=", "np=", "slice","slice_scalar=",
                                        "dt=", "qsc=", "ray=", "rs=", "re=", "wm=", "ruler",
                                        "filter_streamlines", "visrays=", "no_dat", "vector_scalar=",
                                        "calcsl", "frc", "asn", "wl=", "ires", "ads"])

        except getopt.GetoptError as err:
            print()
            # print help information and exit:
            print("Error: ", err)  # will print something like "option -a not recognized"
            self.usage()
            sys.exit(2)

        for o, a in opts:
            if o in ("-h", "--help"):
                self.usage()
                sys.exit()

            elif o == "-d":
                self.dimension              = float(a)

            elif o == "--log":
                self.log                    = True

            elif o in ("-p", "--path"):
                self.path                   = a
                if a == "": eh.Error().argumentIsEmptyString("--path")
            
            # Visualisation
            elif o == '-v': 
                self.visualise              = True

            elif o == "--ss":
                self.screenshot             = str(a).split()
                if a == "": eh.Error().argumentIsEmptyString("--ss")
            
            elif o == "--sl":
                self.plot_streamlines       = True
            
            elif o == "--vl":
                self.plot_volume            = True
            
            elif o == "--vsc":
                self.plot_volume            = True
                self.volume_scalar          = a
            
            elif o == "--ssc":
                self.plot_streamlines       = True
                self.streamlines_scalar     = a
            
            elif o == "--np":
                try:
                    self.np                 = int(a)
                except:
                    eh.Error().ArgumentNotInt("np")
            
            elif o == "--index":
                self.index                  = str(a)
            
            elif o == "--sclim":
                self.sclim                  = str(a)
            
            elif o == "--vclim":
                self.vclim                  = str(a)

            elif o == "--slclim":
                self.slclim                 = np.array(str(a).split(), dtype=str)
            
            elif o == "--vlim":
                self.vlim                   = str(a)

            elif o == "--filter_streamlines":
                self.filter_streamlines     = True
            
            elif o in ("-l", "--amr_level"):
                try:
                    self.amr_level          = int(a)
                except:
                    eh.Error().ArgumentNotInt("--amr_level / -l")
            
            elif o == "--slice":
                self.plot_slice             = True
            
            elif o == "--slice_scalar":
                self.plot_slice             = True
                self.slice_scalar           = np.array(a.split(), dtype=str)

            elif o == "--frc":
                self.frc_origin             = True

            elif o == "--ads":
                self.alter_def_stgs         = True
            
            # Quantification
            elif o == '-q': 
                self.quantify               = True

            elif o == "--qsc":
                self.quantitative_scalar    = str(a).split()

            elif o == "--dt":
                self.data_type              = str(a).split()

            elif o == "--ray":
                self.ray                    = str(a).split()
            
            elif o == "--rs":
                self.ray_start              = str(a).split()

            elif o == "--re":
                self.ray_end                = str(a).split()

            elif o == "--wm":
                self.write_mode             = str(a)

            elif o == "--ruler":
                self.ruler                  = True

            elif o == "--visrays":
                self.visrays                = str(a).split()

            elif o == "--no_dat":
                self.dat_loaded             = False

            elif o == "--vector_scalar":
                self.vector_scalar          = str(a)
                self.plot_vector            = True

            elif o == "--calcsl":
                self.calcsl                 = True


            # Synthesise
            elif o == "-s":
                self.synthesise             = True

            elif o == "--wl":
                self.wavelengths = np.array(a.split(), dtype=int)

            elif o == "--ires":
                self.ires = True



            # Animation
            elif o == "--asn":
                self.animate_start_number  = True

            else:
                assert False, "unhandled option"

        if (self.path == ""): 
            eh.Error().errorPathNotSupplied()

    def usage(self):
        self.usage_visualisation()
        self.usage_quantification()
        print()
        
        # Notes
        prefix = "Note: "
        note1  = "The command line for visualisation and quantification can be merged into one line."

        th.Text(note1, prefix=prefix)

    # Prints message to explain the usage
    def usage_visualisation(self):
        print()
        print("The following command line is assumed for visualisation:")
        print()
        print("python3 main.py -v -d <int> --np <int> -p <path> --ss <string> --sl --vl --vsc <variable> --ssc <variable> --index <int1>:<int2> --sclim <float1>:<float2> -l <int>")
        print()

        prefix0     = "                           -p / --path: "
        prefix1     = "                                    -v: "
        prefix22    = "                                    -d: "
        prefix2     = "     (optional)       -l / --amr-level: "
        prefix3     = "     (optional)                   --np: "
        prefix4     = "     (optional)                   --ss: "
        prefix5     = "     (optional)                   --sl: "
        prefix6     = "     (optional)                   --vl: "
        prefix7     = "     (optional)                  --vsc: "
        prefix8     = "     (optional)                  --ssc: "
        prefix9     = "     (optional)                 --vlim: "
        prefix10    = "     (optional)                --vclim: "
        prefix11    = "     (optional)                --sclim: "
        prefix12    = "     (optional)               --slclim: "
        prefix13    = "     (optional)                --index: "
        prefix14    = "     (optional)                --slice: "
        prefix15    = "     (optional)         --slice_scalar: "
        prefix16    = "     (optional)            --amr_level: "
        prefix17    = "     (optional)                --ruler: "
        prefix18    = "     (optional)   --filter_streamlines: "
        prefix19    = "     (optional)              --visrays: "
        prefix20    = "     (optional)               --no_dat: "
        prefix21    = "     (optional)        --vector_scalar: "
        prefix23    = "     (optional)                  --log: "

        message0    = "path of the directory."
        message1    = "flag to enable the visualisation the data"
        message22   = "dimension of the data. Number should be either 2, 2.5 or 3"
        message2    = "AMR level for regridding the volume data & plot. Default value is 1."
        message3    = "number of processes/cores to use for parallelisation."
        message4    = "if given, it disables the interactive window and captures a screenshot of the data. Press p in the interactive window to save camera settings.\n"
        message5    = "if given, it enables the plotting of the streamlines."
        message6    = "if given, it enables the plotting of the volume."
        message7    = "if given, the volume plot is coloured according to the provided scalar. Default is set to 'rho'."
        message8    = "if given, the streamlines are coloured according to the provided scalar."
        message9    = "if given, the volume is plotted within the provided range of the scalar. Format is the same as for sclim."
        message10   = "if given, the colours of the volume plot are limited to the provided range. Format is the same as for sclim."
        message11   = "if given, the colours of the streamlines are limited to the provided range. Format is the same as for sclim."
        message12   = "if given, the colours of the slice plot are limited to the provided range. Format is the same as for sclim."
        message13   = "if given, files with the corresponding indices between <int1>  and <int2> are processed. If only one file needs to be processed, only provide one integer, e.g. --index <int1>.\n If this flag is not enabled, all files within the directory starting with index 0 to N will be processed. Only works if the screenshot flag is enabled."
        message14   = "if given, slice plot will be enabled."
        message15   = "if given, the slice is coloured according to the provided scalar. Ranges of the slice plot are determined by vlim or vclim."
        message16   = "transform data into a uniform grid with provided level. Requires an integer strictly greater than zero."
        message17   = "flag to activate a ruler tool in the interactive window. Left-mouse click to measure distances between two points."
        message18   = "if given, streamlines will be filtered according to the function filter() in the streamlines.py file."
        message19   = "visualises the provided rays. Multiple rays can be provided in the following for: --visrays 'ray1 ray2'. Note that the rays should first be defined before it can be visualised."
        message20   = "if provided, dat files are not loaded in order to visualise streamlines. Note that this will disable visualisation features that a require a dat file."
        message21   = "if provided, a (projected) vector plot will be made in the slice plane (defined in the defaultSettings.json). Note that in the current version this is only applicable a horizontal plot."
        message23   = "scale the data logarithmically. Currently, works only in 2D"

        th.Text( message0, prefix= prefix0)
        th.Text( message1, prefix= prefix1)
        th.Text(message22, prefix=prefix22)
        th.Text( message2, prefix= prefix2)
        th.Text( message3, prefix= prefix3)
        th.Text( message4, prefix= prefix4)
        th.Text( message5, prefix= prefix5)
        th.Text( message6, prefix= prefix6)
        th.Text( message7, prefix= prefix7)
        th.Text( message8, prefix= prefix8)
        th.Text( message9, prefix= prefix9)
        th.Text(message10, prefix=prefix10)
        th.Text(message11, prefix=prefix11)
        th.Text(message12, prefix=prefix12)
        th.Text(message13, prefix=prefix13)
        th.Text(message14, prefix=prefix14)
        th.Text(message15, prefix=prefix15)
        th.Text(message16, prefix=prefix16)
        th.Text(message17, prefix=prefix17)
        th.Text(message18, prefix=prefix18)
        th.Text(message19, prefix=prefix19)
        th.Text(message20, prefix=prefix20)
        th.Text(message21, prefix=prefix21)
        th.Text(message23, prefix=prefix23)

        print()

    def usage_quantification(self):
        print()
        print("The following command line is assumed for quantification:")
        print()
        print("python3 main.py -q -p <path> --ray '<str1>' --rs '[<float1>,<float2>,<float3>]' --re '[<float1>,<float2>,<float3>]' --qsc '<variable1> <variable2>' --dt <str1> --index <int1>:<int2>")
        print()

        prefix0     = "                           -p / --path: "
        prefix1     = "                                    -q: "
        prefix2     = "                                 --ray: "
        prefix3     = "                                  --rs: "
        prefix4     = "                                  --re: "
        prefix5     = "                                 --qsc: "
        prefix6     = "                                  --dt: "
        prefix7     = "     (optional)                --index: "
        prefix8     = "     (optional)                   --wm: "
        prefix9     = "     (optional)               --calcsl: "

        message0    = "path of the directory."
        message1    = "flag to enable the quantification the data"
        message2    = "name of the ray to use. If the ray is new, --rs and --re should be supplemented as well."
        message3    = "start coordinates of the new ray(s). Multiple new rays should be provided with multiple lists with spaces between each list. Note the lack of spaces within a list."
        message4    = "end coordinatese of the new ray(s). See --rs for formatting."
        message5    = "user-defined scalars to quantify, e.g. mass. Multiple scalars can be examined by adding one entire string under apostrorphes and adding spaces between each scalar."
        message6    = "the data type to use. It takes on the values 'sl' (streamline) or 'dt' (dat). If multiple scalars and a single data type are provided, data type applies to all scalars. If multiple data types need to be processed, then mulitple data types need to be provided in the same way as '--qsc' and '--tt'."
        message7    = "if given, files with the corresponding indices between <int1>  and <int2> are processed. If only one file needs to be processed, only provide one integer, e.g. --index <int1>.\n If this flag is not enabled, all files within the directory will be processed."
        message8    = "write mode for the scalars. It can only take the values 'a' (append) or 'w' (write). If given, it will override the default settings and apply to all scalars."
        message9    = "calculates the magnetic field lines in python using yt. Make sure that the function 'getSeedPoints()' in streamlines.py returns an (N x 3)-array object."

        th.Text(message0, prefix=prefix0)
        th.Text(message1, prefix=prefix1)
        th.Text(message2, prefix=prefix2)
        th.Text(message3, prefix=prefix3)
        th.Text(message4, prefix=prefix4)
        th.Text(message5, prefix=prefix5)
        th.Text(message6, prefix=prefix6)
        th.Text(message7, prefix=prefix7)
        th.Text(message8, prefix=prefix8)

    # Turns the user arguments into a dictionary
    def getUserArguments(self):
        dictionary = {}

        # Visualisation
        dictionary["dimension"]                 = self.dimension
        dictionary["log"]                       = self.log
        dictionary["visualise"]                 = self.visualise
        dictionary["plot_volume"]               = self.plot_volume  
        dictionary["plot_streamlines"]          = self.plot_streamlines
        dictionary["plot_vector"]               = self.plot_vector
        dictionary["screenshot"]                = self.screenshot
        dictionary["path"]                      = self.path
        dictionary["volume_scalar"]             = self.volume_scalar
        dictionary["streamlines_scalar"]        = self.streamlines_scalar
        dictionary["plot_streamlines_pyvista"]  = self.plot_streamlines_pyvista
        dictionary["index"]                     = self.index
        dictionary["sclim"]                     = self.sclim
        dictionary["slclim"]                    = self.slclim
        dictionary["vlim"]                      = self.vlim
        dictionary["vclim"]                     = self.vclim
        dictionary["amr_level"]                 = self.amr_level
        dictionary["np"]                        = self.np
        dictionary["plot_slice"]                = self.plot_slice
        dictionary["slice_scalar"]              = self.slice_scalar
        dictionary['ruler']                     = self.ruler
        dictionary["filter_streamlines"]        = self.filter_streamlines
        dictionary["visrays"]                   = self.visrays
        dictionary["vector_scalar"]             = self.vector_scalar
        dictionary["frc_origin"]                = self.frc_origin
        dictionary["animate_start_number"]      = self.animate_start_number
        dictionary["alter_def_stgs"]            = self.alter_def_stgs

        # Quantification
        dictionary["quantify"]                  = self.quantify
        dictionary["data_type"]                 = self.data_type
        dictionary["quantitative_scalar"]       = self.quantitative_scalar
        dictionary["ray"]                       = self.ray
        dictionary["ray_start"]                 = self.ray_start
        dictionary["ray_end"]                   = self.ray_end
        dictionary["write_mode"]                = self.write_mode
        dictionary["calcsl"]                    = self.calcsl

        # Synthesise 
        dictionary["synthesise"]                = self.synthesise
        dictionary["wavelengths"]               = self.wavelengths
        dictionary["ires"]                      = self.ires

        # Miscellaneous
        dictionary["dat_loaded"]                = self.dat_loaded
        return dictionary
        
    def validIndex(self):
        correctIndex = False

        if self.index == -1: 
            correctIndex = True

        else:
            # If only the integer is provided
            try:
                index = int(self.index)
                if (index >= 0) or (index == -1): correctIndex = True
                else: eh.Error().negativeIndex()

            except:
                # If range is provided
                try: 
                    int1, int2  = self.reformatRanges(self.index, int, "index")

                    if (int1 >= 0) and (int2 >= int1): correctIndex = True
                    elif (int2 < int1): eh.Error().int2Small()
                    else: eh.Error().incorrectIndex()

                except:
                    eh.Error().incorrectIndex()

        return correctIndex

    def reformatIndex(self):
        try:
            int1        = int(self.index)
            self.index  = np.array([int1, int1])

        except:
            self.index  = self.reformatRanges(self.index, int, "index")

    def reformatList(self, list_string, argument):
        list_python     = None

        try:
            list_python = eval(list_string)

        except: 
            eh.Error().wrongFormatList(argument)

        return list_python

    # Splits the provided ranges into two distinct int or float
    # Arguments are
    # -- string: the user input 
    # -- type:  integer or float
    # -- argument: the variable for which we reformat, e.g. sclim. Only used for providing an elaborate error.
    # Returns:
    # -- ranges (array): A 1x2 array with the user ranges
    def reformatRanges(self, ranges_input, type, argument):
        ranges = np.zeros(2, dtype=type)
        if argument == "index" or argument == "vlim":
            try:
                colonIndex  = ranges_input.find(":")

                if type == int:
                    ranges[0]   = int(ranges_input[0 : colonIndex])
                    ranges[1]   = int(ranges_input[colonIndex + 1:])

                elif type == float:
                    ranges[0]   = float(ranges_input[0 : colonIndex])
                    ranges[1]   = float(ranges_input[colonIndex + 1:])
                    
                else:
                    eh.Error().typeNotKnown(type)
            
            except:
                eh.Error().floatRangesWrong(argument)

        else:
            ranges = np.zeros(shape=(len(ranges_input), 2), dtype=type)
            for index, rangeString in enumerate(ranges_input):
                try:
                    colonIndex  = rangeString.find(":")

                    if type == int:
                        ranges[index, 0]   = int(rangeString[0 : colonIndex])
                        ranges[index, 1]   = int(rangeString[colonIndex + 1:])

                    elif type == float:
                        ranges[index, 0]   = float(rangeString[0 : colonIndex])
                        ranges[index, 1]   = float(rangeString[colonIndex + 1:])
                        
                    else:
                        eh.Error().typeNotKnown(type)
                
                except:
                    eh.Error().floatRangesWrong(argument)

        return ranges

    def checkString(self, option, string):
        prohibited_characters = "' '/\{},;:.%"

        for character in prohibited_characters:
            if character in string:
                eh.Error().prohibitedCharactersInString(option, string, prohibited_characters)

    def indexExists(self, index, fileType):
        file        = fh.Path(self.path)
        return file.indexExists(index, fileType)

    def indexTextExists(self, index):
        exists = False
        file        = fh.Path(self.path)
        fileList    = file.getFileFromIndex(index)
        txtList     = file.getTxtFiles(fileList)

        if len(txtList) > 0: exists = True

        return exists
