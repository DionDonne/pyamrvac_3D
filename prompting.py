import getopt, textwrap, sys
import texthandling as th
import errorhandling as eh
import filehandling as fh
import numpy as np

class Order:

    # Initialise 
    def __init__(self):
        self.plot_volume                = False
        self.plot_streamlines           = False
        self.screenshot                 = None
        self.path                       = ""
        self.volume_scalar              = "density"
        self.streamlines_scalar          = ""
        self.terminal_execution         = False
        self.plot_streamlines_pyvista   = False
        self.index                      = -1
        self.amr_level                  = 1
        self.np                         = 1
        self.slice                      = False

        # streamline colour limits
        self.sclim                      = None          
        # volume colour limits
        self.vclim                      = None          
        # volume limits for clipping. Since a None object would not work here 
        # (see func dp.pointToCell()), give it a standard value.
        self.vlim                       = ["min", "max"]      

        argv = sys.argv[1:]
        
        # If ran from the terminal
        if self.executedFromTerminal(argv): self.readCommand(argv)

        # If ran from the IDE (for debugging)
        else: 
            # Debugging
            plot_volume=False
            plot_streamlines=True
            screenshot=False
            volume_scalar="density"
            streamlines_scalar="density"
            path = r"/volume2/scratch/diond/amrvac/tests/levitation_condensation_3D/data/default_lowres/"
            #path = r"/Users/diond/numerical/amrvac/tests/levitation_condensation_3D/data/default_lowres"
            index = "266"
            sclim = "0.4:3."
            vlim = "1.e-13:2.e-11"
            vclim = "1.e-15:1.e-14"
            np   = 1

            argv = ["python ", "-p", path, "--index", index, "--vsc", volume_scalar, "--vlim", vlim,
                    "--vclim", vclim, "--ssc", streamlines_scalar, "--slice"]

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

        if user_path.is_file: eh.Error().pathNotDirectory()

        if self.validIndex(): self.reformatIndex()

        if self.screenshot is not None: self.checkString("ss", self.screenshot)

        if self.sclim is not None: self.sclim = self.reformatRanges(self.sclim, float, "sclim")

        if self.vclim is not None: self.vclim = self.reformatRanges(self.vclim, float, "vclim")

        if self.vlim != ["min", "max"]: self.vlim = self.reformatRanges(self.vlim, float, "vlim")

        if self.amr_level < 1: eh.Error().AMRLevelNotInt()

        if all(self.index != -1):
            if self.plot_volume and not self.indexExists(self.index[0], "dat"): eh.Error().indexNotFound(self.index[0])

            if self.plot_volume and not self.indexExists(self.index[1], "dat"): eh.Error().indexNotFound(self.index[1])

            if self.plot_streamlines and not self.indexTextExists(self.index[0]):
                eh.Error().noTxtFiles(self.index[0])

            if self.plot_streamlines and  not self.indexTextExists(self.index[1]): 
                eh.Error().noTxtFiles(self.index[1])

        # Can only process all files if screenshot is enabled
        if (all(self.index == -1) or (self.index[0] < self.index[1])) and (self.screenshot is None): 
            eh.Error().allFilesNoScreenshot()


    # Reads the command line from the terminal
    def readCommand(self, argv):
        try:
            opts, args = getopt.getopt(argv, "hp:l:", ["help", "path=", "amr_level=", "ss=", "sl", 
                                                       "vl", "vsc=", "ssc=", "index=", "sclim=",
                                                       "vlim=", "vclim=", "np=", "slice"])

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
            elif o in ("-p", "--path"):
                self.path               = a
                if a == "": eh.Error().argumentIsEmptyString("--path")
            elif o == "--ss":
                self.screenshot         = str(a)
                if a == "": eh.Error().argumentIsEmptyString("--ss")
            elif o == "--sl":
                self.plot_streamlines   = True
            elif o == "--vl":
                self.plot_volume        = True
            elif o == "--vsc":
                self.plot_volume        = True
                self.volume_scalar      = a
            elif o == "--ssc":
                self.plot_streamlines   = True
                self.streamlines_scalar  = a
                print(a)
            elif o == "--np":
                try:
                    self.np             = int(a)
                except:
                    eh.Error().ArgumentNotInt("np")
            elif o == "--index":
                self.index              = str(a)
            elif o == "--sclim":
                self.sclim              = str(a)
            elif o == "--vclim":
                self.vclim              = str(a)
            elif o == "--vlim":
                self.vlim               = str(a)
            elif o in ("-l", "--amr_level"):
                try:
                    self.amr_level      = int(a)
                except:
                    eh.Error().ArgumentNotInt("--amr_level / -l")
            elif o == "--slice":
                self.slice              = True
            else:
                assert False, "unhandled option"

        if (self.path == ""): 
            eh.Error().errorPathNotSupplied()

    # Prints message to explain the usage
    def usage(self):
        print()
        print("The following command line is assumed:")
        print()
        print("python3 --np <int> -p <path> --ss <string> --sl --vl --vsc <variable> --ssc <variable> --index <int1>:<int2> --sclim <float1>:<float2> -l <int>")
        print()

        prefix0     = "                           -p / --path: "
        prefix1     = "     (optional)       -l / --amr-level: "
        prefix2     = "     (optional)                   --np: "
        prefix3     = "     (optional)                   --ss: "
        prefix4     = "     (optional)                   --sl: "
        prefix5     = "     (optional)                   --vl: "
        prefix6     = "     (optional)                  --vsc: "
        prefix7     = "     (optional)                  --ssc: "
        prefix8     = "     (optional)                 --vlim: "
        prefix9     = "     (optional)                --vclim: "
        prefix10    = "     (optional)                --sclim: "
        prefix11    = "     (optional)                --index: "
        prefix12    = "     (optional)                --slice: "


        message0    = "path of the directory."
        message1    = "AMR level for regridding the volume data & plot. Default value is 1."
        message2    = "number of processes/cores to use for parallelisation."
        message3    = "if given, it disables the interactive window and captures a screenshot of the data. Press p in the interactive window to save camera settings.\n"
        message4    = "if given, it enables the plotting of the streamlines."
        message5    = "if given, it enables the plotting of the volume."
        message6    = "if given, the volume plot is coloured according to the provided scalar. Default is set to 'density'."
        message7    = "if given, the streamlines are coloured according to the provided scalar. Format is the same as for sclim."
        message8    = "if given, the volume is plotted within the provided range of the scalar. Format is the same as for sclim."
        message9    = "if given, the colours of the volume plot are limited to the provided range."
        message10   = "if given, the colours of the streamlines are limited to the provided range."
        message11   = "if given, files with the corresponding indices between <int1>  and <int2> are processed. If only one file needs to be processed, only provide one integer, e.g. --index <int1>.\n If this flag is not enabled, all files within the directory will be processed. Only works if the screenshot flag is enabled."
        message12   = "if given, slice plot will be enabled."

        th.Text(message0, prefix=prefix0)
        th.Text(message1, prefix=prefix1)
        th.Text(message2, prefix=prefix2)
        th.Text(message3, prefix=prefix3)
        th.Text(message4, prefix=prefix4)
        th.Text(message5, prefix=prefix5)
        th.Text(message6, prefix=prefix6)
        th.Text(message7, prefix=prefix7)
        th.Text(message8, prefix=prefix8)
        th.Text(message9, prefix=prefix9)
        th.Text(message10, prefix=prefix10)
        th.Text(message11, prefix=prefix11)
        th.Text(message12, prefix=prefix12)
        print()

    # Turns the user arguments into a dictionary
    def getUserArguments(self):
        dictionary = {}

        dictionary["plot_volume"]               = self.plot_volume  
        dictionary["plot_streamlines"]          = self.plot_streamlines
        dictionary["screenshot"]                = self.screenshot
        dictionary["path"]                      = self.path
        dictionary["volume_scalar"]             = self.volume_scalar
        dictionary["streamlines_scalar"]         = self.streamlines_scalar
        dictionary["plot_streamlines_pyvista"]  = self.plot_streamlines_pyvista
        dictionary["index"]                     = self.index
        dictionary["sclim"]                     = self.sclim
        dictionary["vlim"]                      = self.vlim
        dictionary["vclim"]                     = self.vclim
        dictionary["amr_level"]                 = self.amr_level
        dictionary["np"]                        = self.np
        dictionary["slice"]                     = self.slice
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


    # Splits the provided ranges into two distinct int or float
    # Arguments are
    # -- string: the user input 
    # -- type:  integer or float
    # -- argument: the variable for which we reformat, e.g. sclim. Only used for providing an elaborate error.
    # Returns:
    # -- ranges (array): A 1x2 array with the user ranges
    def reformatRanges(self, string, type, argument):
        ranges = np.array([0., 0.], dtype=type)
        try:
            colonIndex  = string.find(":")

            if type == int:
                ranges[0]   = int(string[0 : colonIndex])
                ranges[1]   = int(string[colonIndex + 1:])

            elif type == float:
                ranges[0]   = float(string[0 : colonIndex])
                ranges[1]   = float(string[colonIndex + 1:])
                
            else:
                eh.Error().typeNotKnown(type)

            return ranges
        
        except:
            eh.Error().floatRangesWrong(argument)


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