import os
import json
import numpy            as np
import pyvista          as pv
import datprocessing    as dp
import filehandling     as fh
import texthandling     as th
import streamlines      as sl
import errorhandling    as eh

class ThreeD:
    # Arguments are:
    # -- dat (object): Dat object
    # -- pathObject (object): path object of the directory 
    # -- dict_arg (object): dictionary with user commands
    # -- dict_dft (object): dictionary with default settings 
    # -- index (int): index to specify whether multiple files need to be processed
    def __init__(self, pathObject, dat, dict_arguments, default_settings, index=-1):
        self.mesh_sl        = None
        self.mesh_vl        = None
        self.dat            = dat
        self.pathObject     = pathObject
        self.dict_arg       = dict_arguments
        self.dict_dft       = default_settings
        self.data_dict_sl   = None
        self.index          = -1
        self.slices          = None

        # If multiple files are processed, index is provided as a class variable
        if all(dict_arguments["index"] == -1) or (dict_arguments["index"][0] < dict_arguments["index"][1]):
            self.index = index
        
        # If only one file has to be processed, it is in the dictionary
        else: self.index = dict_arguments["index"][0]

        self.createMesh()


    # Create mesh for either the streamlines or the volume
    def createMesh(self):
        print("Creating the mesh.")
        if self.dict_arg["plot_volume"]:    
            cut_ad = self.dat.clipScalar(self.dat.ad, self.dict_arg["volume_scalar"], 
                                         *self.dict_arg["vlim"])
            self.createUnstructuredMesh(cut_ad)

        if self.dict_arg["plot_streamlines"]: self.createPolyDataMesh()

        if self.dict_arg["slice"]: self.createSlice()


    # Create a poly data mesh for streamlines based on their txt files
    def createPolyDataMesh(self, return_mesh=False):
        slData                          = sl.Streamlines(self.pathObject, self.index)
        vertices, lines, data_dict_sl   = slData.retrieveStreamLines()
        
        # Let user add custom variables
        slData.addCustomVariables(data_dict_sl)

        mesh_sl      = pv.PolyData(vertices, lines=lines)
        data_dict_sl = data_dict_sl

        if return_mesh: return [mesh_sl, data_dict_sl]
        else: 
            self.mesh_sl        = mesh_sl
            self.data_dict_sl   = data_dict_sl

    # Create an unstrucured mesh for volume based on the dat file
    def createUnstructuredMesh(self, ad, return_mesh=False):
        # Define pyvista mesh object
        corners, cell_references = self.dat.pointToCellData(ad)

        if len(corners) == 0: self.mesh_vl = None
        else:
            if self.dat.enable_units: corners = corners / float(self.dat.ds.length_unit)
            celltypes           = np.empty(len(cell_references), dtype=np.uint8)
            celltypes[:]        = pv.CellType.HEXAHEDRON
            mesh                = pv.UnstructuredGrid(cell_references, celltypes, corners)
            

            volume_scalar       = self.dict_arg["volume_scalar"]
            mesh[volume_scalar] = np.array(ad[volume_scalar])

            if return_mesh: return mesh
            else: self.mesh_vl  = mesh

    # Create a uniform mesh for volume based on the dat file
    def createUniformMesh(self, level_amrvac=1, return_mesh=False):
        variable                    = self.dict_arg["volume_scalar"]
        regriddedData               = self.dat.regridData(level_amrvac, variable)
        dx, dy, dz                  = self.dat.calcDifferenialsAtLevelOne() * 2**((level_amrvac - 1))

        mesh                        = pv.UniformGrid()
        mesh.spacing                = (dx, dy, dz)
        mesh.origin                 = self.dat.getBoundariesGrid()[:,0]
        mesh.dimensions             = regriddedData[variable].shape
        mesh.point_data[variable]   = regriddedData[variable].flatten()

        if return_mesh: return mesh
        else: self.mesh_vl          = mesh

    # Create slice object(s) of the data from default settings
    def createSlice(self, return_mesh=False):
        print("Creating slices.")
        slices = []
        mesh = self.createUnstructuredMesh(self.dat.ad, return_mesh=True)
        
        for i in range(self.dict_dft["n_slices"]):
            plane       = self.dict_dft["slice_coordinate_plane"][i]
            coordinates = np.array(self.dict_dft["slice_origin"][i])

            if self.dict_dft["slice_offset"]: coordinates += 0.001
            
            slice = mesh.slice(normal=plane, origin=coordinates)
            slices.append(slice)

        if return_mesh: return slices
        else: self.slices = slices

    # Add scalar fields to mesh
    # Arguments are:
    # -- variable (str): the name of the scalar field
    # -- data (array): the scalar field itself. Note that its dimension must be (1 x N) and must  
    #                  follow the same order as the cells in the variable "cell_references"
    def addScalarToMesh(self, variable, data):
        self.mesh[variable] = np.array(data)

    def addMagneticVectorToVolumeMesh(self):
        ad              = self.dat.ad

        bvectors        = np.empty((self.mesh_vl.n_cells, 3))
        bvectors[:, 0]  = np.array(ad["b1"]) 
        bvectors[:, 1]  = np.array(ad["b2"])
        bvectors[:, 2]  = np.array(ad["b3"]) 

        self.mesh_vl["bvec"]  = bvectors

    def addVelocityVectorToVolumeMesh(self):
        ad              = self.dat.ad

        vvectors        = np.empty((self.mesh_vl.n_cells, 3))
        vvectors[:, 0]  = np.array(ad["v1"]) 
        vvectors[:, 1]  = np.array(ad["v2"])
        vvectors[:, 2]  = np.array(ad["v3"]) 

        self.mesh_vl["vvec"]  = vvectors

    # Add vector field to mesh
    # Arguments are:
    # -- vec1 (str): the name of the vector field x-component
    # -- vec2 (str): the name of the vector field y-component
    # -- vec3 (str): the name of the vector field z-component
    def addVectorToVolumeMesh(self, vec1, vec2, vec3):
        ad              = self.dat.ad

        vvectors        = np.empty((self.mesh_vl.n_cells, 3))
        vvectors[:, 0]  = np.array(ad[vec1]) 
        vvectors[:, 1]  = np.array(ad[vec2])
        vvectors[:, 2]  = np.array(ad[vec3]) 

        self.mesh_vl["vec"]  = vvectors

    # Visualise the data
    def createVisualisation(self, outputDir):
        print("Creating the visualisation.")
        streamlines_scalar     = self.dict_arg["streamlines_scalar"]
        volume_scalar          = self.dict_arg["volume_scalar"] 
        screenshot             = self.dict_arg["screenshot"]

        fileName            = self.pathObject.getFileNameNoExt(self.index)

        # off_screen to save screenshots without opening plotter.show()
        plotter         = None
        window_width    = self.dict_dft["window_width"]
        window_height   = self.dict_dft["window_height"]
        if (screenshot is None) or not self.cameraSettingsExist(outputDir, screenshot):
            plotter = pv.Plotter(off_screen=False, window_size=[window_width, window_height])
        else:
            plotter = pv.Plotter(off_screen=True, window_size=[window_width, window_height]) 


        # Create slices if present
        if self.dict_arg["slice"]:
            try:
                # Since slice and volume render the same object, they share the same settings.
                # Because the slice- and volume colorbars share the same title, the slice colorbar
                # will be overwritten as the volume plot will be called last
                slice_bar_dict = dict(title="Volume: " + volume_scalar, 
                                    interactive=self.dict_dft["colorbar_volume_interactive"], 
                                    vertical=self.dict_dft["colorbar_vertical"],
                                    title_font_size=self.dict_dft["colorbar_title_font_size"],
                                    label_font_size=self.dict_dft["colorbar_title_font_size"],
                                    outline=self.dict_dft["colorbar_outline"], 
                                    fmt=self.dict_dft["colorbar_volume_label_format"], 
                                    width=self.dict_dft["colorbar_width"],
                                    height=self.dict_dft["colorbar_height"],
                                    position_x=self.dict_dft["colorbar_volume_x"],
                                    position_y=self.dict_dft["colorbar_volume_y"],
                                    n_labels=self.dict_dft["colorbar_n_labels"])
                
                for slice in self.slices:
                    clim = None
                    if self.dict_arg["vclim"] is not None: clim = self.dict_arg["vclim"]
                    elif self.dict_arg["vlim"] != ["min", "max"]: clim = self.dict_arg["vlim"]

                    plotter.add_mesh(slice, 
                                     clim=clim,
                                     cmap=self.dict_dft["cmap_volume"],
                                     scalar_bar_args=slice_bar_dict,
                                     show_scalar_bar=True,
                                     lighting=self.dict_dft["lighting_slice"])

                    if self.dict_dft["wireframe_slice"]: 
                        plotter.add_mesh(slice,
                            style="wireframe")

            except ValueError:
                eh.Error().SliceNoPoints(self.dict_dft["slice_origin"][0])

            except:
                eh.Error().errorNotHandled()

        # Plot the volume 
        if (self.dict_arg["plot_volume"]) and (self.mesh_vl is not None):
            volume_bar_dict = dict(title="Volume: " + volume_scalar, 
                                    interactive=self.dict_dft["colorbar_volume_interactive"], 
                                    vertical=self.dict_dft["colorbar_vertical"],
                                    title_font_size=self.dict_dft["colorbar_title_font_size"],
                                    label_font_size=self.dict_dft["colorbar_title_font_size"],
                                    outline=self.dict_dft["colorbar_outline"], 
                                    fmt=self.dict_dft["colorbar_volume_label_format"], 
                                    width=self.dict_dft["colorbar_width"],
                                    height=self.dict_dft["colorbar_height"],
                                    position_x=self.dict_dft["colorbar_volume_x"],
                                    position_y=self.dict_dft["colorbar_volume_y"],
                                    n_labels=self.dict_dft["colorbar_n_labels"])

            plotter.add_mesh(
                self.mesh_vl,
                clim=self.dict_arg["vclim"],
                scalars=volume_scalar,
                cmap=self.dict_dft["cmap_volume"],
                opacity=self.dict_dft["opacity_volume"],
                scalar_bar_args = volume_bar_dict,
                show_scalar_bar=self.dict_dft["colorbar_volume"],
                lighting=self.dict_dft["lighting_volume"])

            if self.dict_dft["wireframe_vl"]:
                plotter.add_mesh(self.mesh_vl,
                style="wireframe")

        # Plot the streamlines saved in a txt file
        if (self.dict_arg["plot_streamlines"]) and (self.mesh_sl is not None):
            streamlines_bar_dict = None

            if streamlines_scalar != "": 
                self.mesh_sl[streamlines_scalar] = self.data_dict_sl[streamlines_scalar]

                streamlines_bar_dict = dict(title="Streamlines: " + streamlines_scalar, 
                                        interactive=self.dict_dft["colorbar_streamlines_interactive"], 
                                        vertical=self.dict_dft["colorbar_vertical"],
                                        title_font_size=self.dict_dft["colorbar_title_font_size"],
                                        label_font_size=self.dict_dft["colorbar_title_font_size"],
                                        outline=self.dict_dft["colorbar_outline"], 
                                        fmt=self.dict_dft["colorbar_streamlines_label_format"], 
                                        width=self.dict_dft["colorbar_width"],
                                        height=self.dict_dft["colorbar_height"],
                                        position_x=self.dict_dft["colorbar_streamlines_x"],
                                        position_y=self.dict_dft["colorbar_streamlines_y"],
                                        n_labels=self.dict_dft["colorbar_n_labels"])

            else: streamlines_scalar = None

            tubes = self.mesh_sl.tube(radius=self.dict_dft["tube_radius"])
            plotter.add_mesh(tubes,
                                clim=self.dict_arg["sclim"],
                                scalars=streamlines_scalar,
                                cmap=self.dict_dft["cmap_streamlines"],
                                scalar_bar_args = streamlines_bar_dict,
                                opacity=self.dict_dft["opacity_streamlines"],
                                show_scalar_bar=self.dict_dft["colorbar_streamlines"],
                                lighting=self.dict_dft["lighting_streamlines"])

        bounds = self.dat.getBoundariesCuttedGrid()
        if self.dat.enable_units: bounds = bounds / float(self.dat.ds.length_unit)

        if self.dict_dft["show_grid"]:
            plotter.show_bounds(bounds=bounds.flatten(), font_size=20, 
                                xlabel="x [Mm]", ylabel="y [Mm]", zlabel="z [Mm]", font_family="times")
                                
        plotter.set_background('black')
        self.save_camera_settings(plotter, outputDir, screenshot)
        

        if (screenshot is not None) and not self.cameraSettingsExist(outputDir, screenshot):
            th.Text("No camera settings detected to make a screenshot. Press p in the plot window to save camera settings.")
            plotter.show()

        elif (screenshot is not None): 
            self.readCameraMatrix(plotter, outputDir, screenshot)

            pngPath         = self.pathObject.createPNGDir(outputDir)
            outputFilePath  = os.path.join(pngPath, fileName + ".png")
            plotter.screenshot(outputFilePath, window_size=[window_width, window_height])
            plotter.close()

        else: plotter.show()

    # Press p to save camera settings
    def save_camera_settings(self, plotter, outputDir, camera_settings_name):
        def my_cpos_callback():
            cameraMatrix    = {"position"  : plotter.camera.position,
                            "focus"     : plotter.camera.focal_point,
                            "direction" : plotter.camera.up}
            self.pathObject.outputJSON(cameraMatrix, outputDir, camera_settings_name)

        plotter.add_key_event("p", my_cpos_callback)

    # Read camera settings from JSON file
    def readCameraMatrix(self, plotter, output_dir, camera_settings_name):
        json_file_name  = camera_settings_name + ".json"
        output_dir      = os.path.expanduser(output_dir)
        inputDirJSON    = os.path.join(output_dir, "json")
        inputFileJSON   = os.path.join(inputDirJSON, json_file_name)

        with open(inputFileJSON, 'r') as openfile:

            # Reading from json file
            cameraMatrix = json.load(openfile)

            position    = np.asarray(cameraMatrix["position"], dtype=float)
            focus       = np.asarray(cameraMatrix["focus"],dtype=float)
            direction   = np.asarray(cameraMatrix["direction"],dtype=float)

            plotter.camera_position = [position, focus, direction]
     

    # Checks if camera settings exist
    def cameraSettingsExist(self, output_dir, camera_settings_name):
        if camera_settings_name is None: return False
        else:
            json_file     = camera_settings_name + ".json" 
            inputDirJSON  = os.path.join(output_dir, "json")
            inputFileJSON = os.path.join(inputDirJSON, json_file)
            inputFileJSON = os.path.expanduser(inputFileJSON)
            return os.path.isfile(inputFileJSON)    

    # Calculates the streamlines through pyvista. Not recommended for heavy data
    def calcStreamlinesPyVista(self, plotter):
        streamlines_scalar  = self.dict_arg["streamlines_scalar"] 

        vec_bar_dict = dict(title=streamlines_scalar, 
                                        interactive=True, 
                                        vertical=True,
                                        title_font_size=60,
                                        label_font_size=50,
                                        outline=False, 
                                        fmt='%5.1e', 
                                        width=0.5,
                                        height=3.)


        # First streamline
        stream1, src = self.mesh.streamlines(
            vectors=streamlines_scalar, 
            return_source=True, 
            terminal_speed=1.e-12, 
            n_points=250, 
            source_radius=100.,
            source_center=np.array([0., 5., 0.]),
            max_time=1.e1,
            progress_bar=True)

        plotter.add_mesh(
            stream1.tube(radius=0.1), 
            #clim=[0., 4.],
            scalars=streamlines_scalar, 
            cmap=self.dict_dft["cmap_streamlines"],
            lighting=False,
            scalar_bar_args = vec_bar_dict)
            #p.remove_scalar_bar("bvec")        
