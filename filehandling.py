import os
import numpy as np
import json
import errorhandling as eh

class Path:
    # Arguments are:
    # -- path (str): path of the file or directory
    # -- index (int): index of the file if directory is provided
    def __init__(self, path):
        self.is_directory   = False
        self.is_file        = False
        self.path_exists    = False
        self.file_list      = []
        self.dat_list       = []
        self.txt_list       = []

        self.path           = path
        self.absPath        = os.path.expanduser(self.path)
        self.fileType() 
        self.pathExists()

        if not self.path_exists: eh.Error().errorNonExistantPath()

    # Checks whether the path leads to a folder of file
    def fileType(self):
        is_directory        = os.path.isdir(self.absPath)
        is_file             = os.path.isfile(self.absPath) 

        self.is_directory   = is_directory
        self.is_file        = is_file

    # Checks if the path exists
    def pathExists(self):
        self.path_exists    = (self.is_directory or self.is_file) 
            
    # Find the necessary file(s) from the path
    def findFiles(self):
        fileList        = []

        if self.is_directory:
            candidates      = self.extractFiles(self.absPath)
            fileList        = fileList + candidates

        elif self.is_file:
            fileList.append(self.absPath)

        if len(fileList) > 1: fileList.sort()

        return np.array(fileList)

    # Extracts the suitable file(s) from the provided path
    def extractFiles(self, root):
        candidates  = []
        fileList    = os.listdir(root)

        for file in fileList:
            #print(os.path.basename(file))
            filePath = os.path.join(root, file)
            passed  = self.checkFile(filePath)

            if passed:
                candidates.append(filePath)

        return candidates

    def getDatFiles(self):
        fileList = self.findFiles()
        datFiles = [x for x in fileList if self.isDatFile(x)]
        return datFiles

    def getTxtFiles(self, array=None):
        txtFiles = None 

        if array is None:
            fileList = self.findFiles()
            txtFiles = [x for x in fileList if self.isTxtFile(x)]

        else:
            txtFiles = [x for x in array if self.isTxtFile(x)]
            
        return txtFiles

    # Check if file is eligible for data processing
    def checkFile(self, file):
        check1 = 0
        check2 = 0
        check3 = 0

        # First test
        if os.path.isfile(file):
            check1 = 1

        # Second test (metadata)
        if os.path.basename(file)[0] != '.':
            check2 = 1

        # Third test
        if ('.dat' in file) or (".txt" in file):
            check3 = 1

        return bool(check1 * check2 * check3)

    # Check if the file is .dat
    def isDatFile(self, path=""):
        is_dat_file = False
        checkPath = ""

        if path != "": checkPath = path
        else: checkPath = self.path
             
        if ".dat" == os.path.splitext(checkPath)[1]: is_dat_file = True

        return is_dat_file

     # Check if the file is .dat
    def isTxtFile(self, path=""):
        is_txt_file = False
        checkPath = ""

        if path != "": checkPath = path
        else: checkPath = self.path

        if ".txt"  == os.path.splitext(checkPath)[1]: is_txt_file = True
        return is_txt_file
        
    # Get the filename without the extension
    def getFileNameNoExt(self, index):
        return "data{0:04d}".format(index)

    # Get appropriate files from index
    def getFileFromIndex(self, index):
        datFiles = self.getDatFiles()
        txtFiles = self.getTxtFiles()

        indexString         = "{0:04d}".format(index)
        appropriateFiles    = []
        appropriateFiles    = appropriateFiles + [x for x in datFiles if indexString in x]
        appropriateFiles    = appropriateFiles + [x for x in txtFiles if indexString in x]

        return np.array(appropriateFiles)

    # Creates a png directory if it doesn't exist already
    def createPNGDir(self, path):
        path        = os.path.expanduser(path)
        pngDirPath  = os.path.join(path, "png")

        if not os.path.isdir(pngDirPath):
            os.mkdir(pngDirPath)

        return pngDirPath

     # Output JSON file
    def outputJSON(self, cameraMatrix, outputDir, camera_settings_name):
        fileName       = camera_settings_name + ".json"
        outputDir      = os.path.expanduser(outputDir)
        outputDirJSON  = os.path.join(outputDir, "json")
        outputFileJSON = os.path.join(outputDirJSON, fileName)

        print("Saving camera settings in following path: ", outputFileJSON)

        if os.path.isfile(outputFileJSON): os.remove(outputFileJSON)
        if not os.path.isdir(outputDirJSON): os.mkdir(outputDirJSON)

        json_object = json.dumps(cameraMatrix, indent=4)
        with open(outputFileJSON, "w") as outfile: outfile.write(json_object)

    def indexExists(self, index, fileType):
        exists      = False
        fileList    = self.getFileFromIndex(index)

        if len(fileList) > 0: 
            for x in fileList: 
                if fileType == "dat": 
                    if self.isDatFile(x): 
                        exists=True
                        break
                    
                elif fileType == "txt":
                    if self.isTxtFile(x): 
                        exists=True
                        break

        return exists
    
    def indexTxtExists(self, index):
        txtExists       = False

        # Check if index exists
        indexExists         =  self.indexExists(index, "txt")

        if indexExists:
            indexFiles        = self.getFileFromIndex(index)
            for file in indexFiles:
                if ".txt" in file: 
                    txtExists = True
                    break

        return txtExists