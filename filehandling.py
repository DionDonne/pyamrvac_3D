import os
import numpy as np
import json
import errorhandling as eh
import texthandling as th

json_file_ray_format = 'ray_{0:s}'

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
            
        txtFiles.sort()
        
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

    # Creates a png, pdf or txt directory with a subdirectory if it doesn't exist already
    def createDir(self, path, filetype, sub_directory, dimension):
        path            = os.path.expanduser(path)

        dir_path = ""
        file_extension = ""
        if filetype.lower() == "png": 
            file_extension = "png"

        elif filetype.lower() == "pdf":
            file_extension = "pdf"

        elif filetype.lower() == 'txt':
            file_extension = "txt"


        dir_path = os.path.join(path, "{0:s}/{1:d}D".format(file_extension, dimension))
        sub_dir_path    = os.path.join(dir_path, sub_directory)

        if not os.path.isdir(dir_path):
            os.makedirs(dir_path)

        if not os.path.isdir(sub_dir_path):
            os.makedirs(sub_dir_path)

        return sub_dir_path

     # Output JSON file
    def writeJSONFile(self, dictionary, file_name, name_format=None):
        output_dir          = os.getcwd()
        output_dir          = os.path.expanduser(output_dir)
 
        json_file           = file_name
        if name_format is not None: json_file = name_format.format(file_name)
        json_file           = json_file + ".json"

        output_dir_JSON     = os.path.join(output_dir, "json")
        output_file_JSON    = os.path.join(output_dir_JSON, json_file)

        if os.path.isfile(output_file_JSON): os.remove(output_file_JSON)
        if not os.path.isdir(output_dir_JSON): os.mkdir(output_dir_JSON)

        json_object = json.dumps(dictionary, indent=4)
        with open(output_file_JSON, "w") as outfile: outfile.write(json_object)

    # Check if JSON file exists
    def JSONFileExists(self, file_name, name_format=None):
        if file_name is None: return False

        else:
            output_dir      = os.getcwd()
            json_file       = file_name
            if name_format is not None: json_file = name_format.format(file_name)
            json_file      += ".json"

            inputDirJSON  = os.path.join(output_dir, "json")
            inputFileJSON = os.path.join(inputDirJSON, json_file)
            inputFileJSON = os.path.expanduser(inputFileJSON)
            return os.path.isfile(inputFileJSON)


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