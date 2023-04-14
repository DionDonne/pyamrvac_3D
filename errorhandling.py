import sys
import texthandling as th

class Error:
    def pathNotDirectory(self):
        th.Text("Error: supplied path must be a directory.")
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
        th.Text("Error: file dat{0:04d}.dat is not found".format(index))
        sys.exit()

    def noTxtFiles(self, index):
        th.Text("Error: text file with index {0:04d} does not exist. Streamlines cannot be plotted.".format(index))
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