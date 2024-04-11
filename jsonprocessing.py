import os 
import json
import errorhandling as eh

class JSON:
    def __init__(self, file_path):
        file            = open(file_path, "r")
        self.json       = json.load(file)
        self.json_dict  = None

        self.json_to_dict()

    def json_to_dict(self):
        json_file = self.json

        for keys, values in json_file.items():
            if values == "True":    json_file[keys] = True
            elif values == "False": json_file[keys] = False
            elif values == "None":  json_file[keys] = None
            else: pass

        self.json_dict = json_file