import sys
import texthandling as th

class Error:
    def dimensionNotProvided(self):
        th.Text("Error: Dimension -d is not provided. Number should be either 2 or 3.")
        sys.exit()
    
    def pathNotDirectory(self):
        th.Text("Error: supplied path must be a directory.")
        sys.exit()

    def chooseMode(self):
        th.Text("Error: Not specified whether the data should be quantified (-q), visualised (-v) or synthesised (-s).")
        sys.exit()

    def errorPathNotSupplied(self):
        th.Text("Error: the argument -p must be supplied.")
        sys.exit()
    
    def errorNonExistantPath(self):
        th.Text("Error: path does not exist")
        sys.exit()

    def errorNotHandled(self):
        th.Text("Error: error is not handled and indicates a bug.")
        sys.exit()

    def errorVariableNotInDatFile(self, variable):
        th.Text("Error: variable {0:s} is not in the .dat file".format(variable))
        sys.exit()

    def errorFileNotDat(self):
        th.Text("Error: only .dat files are allowed.")
        sys.exit()

    def errorFileNotTxt(self):
        th.Text("Error: only .txt files are allowed.")
        sys.exit()
    
    def negativeIndex(self):
        th.Text("Error: index must be greater than or equal to zero.")
        sys.exit()

    def incorrectIndex(self):
        th.Text("Error: index format is not recognised. Should be the following:")
        th.Text("--index <int1>:<int2>", prefix="   ")
        sys.exit()

    def int2Small(self):
        th.Text("Error: <int2> must be larger than or equal to <int1>")
        sys.exit()

    def indexNotFound(self, index):
        th.Text("Error: file with index {0:04d} is not found".format(index))
        sys.exit()

    def noTxtFiles(self, index):
        th.Text("Error: text file with index {0:04d} does not exist. Streamlines cannot be plotted. Streamlines can be calculated as well by adding the flag --calcsl. Make sure that the function getSeedPoints() in streamlines.py returns an array object. Note that --calcsl belongs to the quantify commands -q. See help message.".format(index))
        sys.exit()

    def allFilesNoScreenshot(self):
        th.Text("Error: multiple files can only be processed if screenshot is enabled.")
        sys.exit()

    def floatRangesWrong(self, argument):
        th.Text("Error: the float ranges for the argument %s are invalid."%format(argument))
        sys.exit()

    def typeNotKnown(self, type):
        th.Text("Error: type %s is not known.")
        sys.exit()

    def vlimOutOfBounds(self, minval, maxval):
        th.Text("Error: The user defined bounds 'vlim' exceed the bounds of the scalar.  \
                The scalar ranges from {0:.5e} to {1:.5e}".format(minval, maxval))
        sys.exit()

    def ArgumentNotInt(self, argument):
        th.Text("Error: Argument of {0:s} is not a positive integer greater than zero.".format(argument))
        sys.exit()

    def SliceNoPoints(self, seed):
        perturbedSeed = [seed[0] + 0.001, seed[1] + 0.001, seed[2] + 0.001]
        th.Text("Error: No points are present in the slice plot. This can be resolved by " + 
                "displacing the seedpoints by a small amount, i.e. " + 
                "[{0:.1f}, {1:.1f}, {2:.1f}] to [{3:.3f}, {4:.3f}, {5:.3f}]. ".format(*seed, *perturbedSeed))
        print()
        th.Text("This can also be done automatically by assigning the following variable " +
                "in the defaultSettings.json file:")
        th.Text("  'slice_offset' : 'True'")
        sys.exit()

    def prohibitedCharactersInString(self, option, string, prohibited_characters):
        message1 = "Error: The option {0:s} has been provided with an invalid string '{1:s}'.".format(option, string)
        message2 = "Following characters are invalid: {0:s}".format(prohibited_characters)
        th.Text(message1)
        th.Text(message2)
        sys.exit()

    def argumentIsEmptyString(self, option):
        th.Text("Error: Argument of {0:s} may not be an empty string.".format(option))
        sys.exit()

    def sliceOriginNotInDomain(self):
        th.Text("Error: The origin of the slice plot is not within the bounds of the (cut) grid.")
        sys.exit()

    def SliceNotParallelToCoordinatePlane(self, slice_normal):
        th.Text("Error: Slice with normal [{0:.1f}, {1:.1f}, {2:.1f}] is not parallel to a coordinate plane.".format(*slice_normal))
        sys.exit()

    def ScalarSliceAndVolumeNotSame(self):
        th.Text("Error: Volume- and slice scalar should be the same.")
        sys.exit()

    def wrongDataType(self):
        th.Text("Error: --dt can only take on the values 'sl' or 'dt'.")
        sys.exit()

    def unknownTimeType(self):
        th.Text("Error: --tt has received unknown types. It can only take the values 'e' and/or 's'.")
        sys.exit()

    def unknownDataType(self):
        th.Text("Error: --dt has received unknown types. It can only take the values 'sl' and/or 'dt'.")
        sys.exit()

    def noArgument(self, argument):
        th.Text("Error: {0:s} has no argument.".format(argument))
        sys.exit()

    def mismatchArguments(self, argument1, argument2):
        th.Text("Error: Number of arguments for {0:s} and {1:s} are not the same.".format(argument1, argument2))
        sys.exit()
        
    def wrongDimension(self):
        th.Text("Error: -d / --dim can only be equal to 1 or 2.")
        sys.exit()

    def notImplemented(self):
        th.Text("Error: The asked quantity has not (yet) been implemented.")
        sys.exit()

    def unknownError(self):
        th.Text('Error: An error is present but no message can be retrieves. Use the debugger to find the bug.')
        sys.exit()

    def noUniformGrid(self):
        th.Text("Error: No uniform grid is present. Hence, can't convert a uniform grid to cell data.")
        sys.exit()

    def qscOrRay(self):
        th.Text("Error: No ray nor quantitative scalar nor --calcsl is provided. Provide at least one.")
        sys.exit()

    def rayCoordinatesUnknown(self, unknown_rays, n_rs, n_re):
        th.Text("Error: There are {0:d} unknown ray(s); yet, {1:d} start-coordinate(s) (--rs) and {2:d} end-coordinate(s) (--re) are specified.".format(unknown_rays, n_rs, n_re))
        sys.exit()
        
    def wrongFormatList(self, argument):
        th.Text("Error: Wrong list format is provided for {0:s}. The format should be [<float1>,<float2>,<float3>,...]. Note the lack of spaces between the elements.")
        sys.exit()

    def processAllFilesNoZero(self):
        th.Text("Error: Cannot process all files if file with index 0000 is not present. This can be resolved by specificying a custom range via '--index <int1>:<int2>'. Activate the command line with '-h' for the help message.")
        sys.exit()

    def unknownWriteMode(self):
        th.Text("Error: Unknown write mode. The flag --wm can only take the values 'a' or 'w'.")
        sys.exit()

    def datNotLoaded(self):
        th.Text("Error: Cannot quantity or plot volume/slice if dat file is not loaded.")
        sys.exit()

    def wrongVectorScalar(self):
        th.Text("Error: Vector scalar can only take the values 'v', 'b', 's' and 'btot' (latter for B0 field splitting).")
        sys.exit()

    def incompatibleBounds(self):
        th.Text("Error: User lower bounds are set to higher values than the grid upper bounds or vice versa in the default settings.")
        sys.exit()

    def incorrectWavelength(self):
        th.Text('Error: Incorrect wavelength. Choose one of the following: 94, 131, 171, 193, 211, 304, 335')
        sys.exit()

    def customVariableOnlyInUniformGrid(self, variable):
        th.Text('Error: The requested variable "{0:s}" can only be provided in a uniform grid. Provide --amr_level to activate uniform grid. See --help message'.format(variable))
        sys.exit()