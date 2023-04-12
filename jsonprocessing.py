import os 
import json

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

        self.json_dict = json_file