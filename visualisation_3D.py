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
    def __init__(self, pathObject, dat, dict_arguments, default_settings, index=-1, quant=None):
        self.mesh_sl        = None
        self.mesh_vl        = None
        self.mesh_vector    = None
        self.dat            = dat
        self.pathObject     = pathObject
        self.dict_arg       = dict_arguments
        self.dict_dft       = default_settings
        self.data_dict_sl   = None
        self.index          = -1
        self.slices         = None
        self.quant          = quant

        # If multiple files are processed, index is provided as a class variable
        if all(dict_arguments["index"] == -1) or (dict_arguments["index"][0] < dict_arguments["index"][1]):
            self.index = index
        
        # If only one file has to be processed, it is in the dictionary
        else: self.index = dict_arguments["index"][0]

        self.createMesh()


    # Create mesh for either the streamlines or the volume
    def createMesh(self):
        if self.dict_arg["plot_volume"]:  
            print('Creating the volume mesh.')  
            cut_ad = self.dat.clipScalar(self.dat.cut_ad, self.dict_arg["volume_scalar"], 
                                         *self.dict_arg["vlim"], self.dict_arg["amr_level"])
            self.createUnstructuredMesh(cut_ad, "volume")

        if self.dict_arg["plot_streamlines"]: 
            print("Creating the streamline mesh.")
            self.createPolyDataMesh()

        if self.dict_arg["plot_slice"]: 
            print("Creating the slices.")
            self.createSlice()

        if self.dict_arg["plot_vector"]:
            print("Creating the vectors.")
            self.createVector()

    # Create a poly data mesh for streamlines based on their txt files
    def createPolyDataMesh(self, overwrite_mesh=True):
        slData                          = sl.Streamlines(self.pathObject, self.index, self.dict_dft)
        vertices, lines, data_dict_sl   = slData.retrieveStreamLines()
        mesh_sl                         = None

        # Let user add custom variables
        slData.addCustomVariables(data_dict_sl)

        # Warn about certain seedpoints being deselected
        x_range = self.dict_dft["x_range_seeds"]
        y_range = self.dict_dft["y_range_seeds"]
        z_range = self.dict_dft["z_range_seeds"]
        if x_range is not None: 
            print("Only seeds within the x-range [{0:.1f}, {1:.1f}] will be selected. To disable, set x_range_seeds in the defaultSettings.json to 'None'".format(*x_range))
            x_min, x_max = x_range
        if y_range is not None: 
            print("Only seeds within the y-range [{0:.1f}, {1:.1f}] will be selected. To disable, set y_range_seeds in the defaultSettings.json to 'None'".format(*y_range))
            y_min, y_max = y_range
        if z_range is not None: 
            print("Only seeds within the z-range [{0:.1f}, {1:.1f}] will be selected. To disable, set z_range_seeds in the defaultSettings.json to 'None'".format(*z_range))
            z_min, z_max = z_range

        if self.dict_arg["filter_streamlines"]:
            vertices, lines, data_dict_sl = slData.filter(vertices, lines, data_dict_sl)
            if len(vertices) == 0: print('Zero streamlines are left after filtering. No streamlines are thus plotted.')

        if len(vertices) == 0:
            mesh_sl     = None
            
        else:

            mesh_sl      = pv.PolyData(vertices, lines=lines)

            if overwrite_mesh: 
                self.mesh_sl        = mesh_sl
                self.data_dict_sl   = data_dict_sl

        return [mesh_sl, data_dict_sl]

    # Create an unstrucured mesh for volume based on the dat file
    # Arguments are
    # -- ad (object): the ad data of the dat file
    # -- rendering_type (str): whether 'volume' or 'slice' is processed
    # -- overwrite_mesh (bool): save the mesh as a class object 
    def createUnstructuredMesh(self, ad, rendering_type, overwrite_mesh=True):
        # Define pyvista mesh object
        corners, cell_references = self.dat.pointToCellData(ad)

        if len(corners) == 0: self.mesh_vl = None
        else:
            if self.dat.enable_units: 
                if self.dat.getGeometry() == 'cartesian':   corners = corners / float(self.dat.ds.length_unit)
                elif self.dat.getGeometry() == 'spherical': 

                    # Transform to Cartesian coordinates
                    x = corners[:, 0] * np.sin(corners[:, 1]) * np.cos(corners[:, 2]) / float(self.dat.ds.length_unit)
                    y = corners[:, 0] * np.sin(corners[:, 1]) * np.sin(corners[:, 2]) / float(self.dat.ds.length_unit)
                    z = corners[:, 0] * np.cos(corners[:, 1])  / float(self.dat.ds.length_unit)

                    corners[:, 0] = x
                    corners[:, 1] = y
                    corners[:, 2] = z

            celltypes           = np.empty(len(cell_references), dtype=np.uint8)
            celltypes[:]        = pv.CellType.HEXAHEDRON
            mesh                = pv.UnstructuredGrid(cell_references, celltypes, corners)
            
            scalars             = set()
            if rendering_type == "volume": 
                scalars.add(self.dict_arg["volume_scalar"])
            elif rendering_type == "slice": 
                scalars.add(self.dict_arg["slice_scalar"])

            # Extra variables should be added for vector
            if self.dict_arg["plot_vector"]: 
                vector_scalar_format = self.dict_arg["vector_scalar"] + "{0:d}"
                scalars.add(vector_scalar_format.format(1))
                scalars.add(vector_scalar_format.format(3))

            for scalar in scalars:
                mesh[scalar] = np.array(ad[scalar]) 

            if overwrite_mesh: 
                if rendering_type == "volume": self.mesh_vl  = mesh

            return mesh

    # Create a uniform mesh for volume based on the dat file
    def createUniformMesh(self, level_amrvac=1, overwrite_mesh=True):
        variable                    = self.dict_arg["volume_scalar"]
        regriddedData               = self.dat.regridData(level_amrvac, variable)
        dx, dy, dz                  = self.dat.calcDifferentialsAtLevelOne() * 2**(-(level_amrvac - 1))

        mesh                        = pv.UniformGrid()
        mesh.spacing                = (dx, dy, dz)
        mesh.origin                 = self.dat.getBoundariesGrid()[:,0]
        mesh.dimensions             = regriddedData[variable].shape
        mesh.point_data[variable]   = regriddedData[variable].flatten()

        if overwrite_mesh: self.mesh_vl = mesh

        return mesh

    # Create slice object(s) of the data from default settings
    # Arguments are
    # -- rendering_type (str): whether 'slice' or 'vector' is processed
    def createSlice(self):
        if not self.sliceOriginInDomain(): eh.Error().sliceOriginNotInDomain()

        slices = []

        if self.dat.getGeometry() == 'cartesian':
            for i in range(self.dict_dft["n_slices"]):
                slice_bounds    = self.dat.calcSliceBounds(i)
                cut_ad          = self.dat.clipLocation(*slice_bounds, self.dict_arg["amr_level"])
                mesh            = self.createUnstructuredMesh(cut_ad, "slice", overwrite_mesh=False) 
                plane           = np.array(self.dict_dft["slice_coordinate_plane"][i]) 
                coordinates     = np.array(self.dict_dft["slice_origin"][i])

                if self.dict_dft["slice_offset"]: coordinates += 0.001
                
                slice = mesh.slice(normal=plane, origin=coordinates)
                slices.append(slice)

        elif self.dat.getGeometry() == 'spherical':
            for i in range(self.dict_dft["n_slices"]):
                mesh            = self.createUnstructuredMesh(self.dat.full_ad, "slice", overwrite_mesh=False) 
                plane           = np.array(self.dict_dft["slice_coordinate_plane"][i]) 
                coordinates     = np.array(self.dict_dft["slice_origin"][i])

                if self.dict_dft["slice_offset"]: coordinates += 0.001
                
                slice = mesh.slice(normal=plane, origin=coordinates)
                slices.append(slice)

        self.slices = slices


    # Currently, only vectors in a slice are allowed
    def createVector(self):
        if self.slices is None: self.createSlice()

        vectors = []

        for slice_obj in self.slices:
            vector_scalar_format = self.dict_arg["vector_scalar"] + "{0:d}"
            vector1              = slice_obj[vector_scalar_format.format(1)]
            vector2              = np.zeros_like(vector1)
            vector3              = slice_obj[vector_scalar_format.format(3)]

            vector_in_slice      = np.vstack(
                                     (
                                             vector1,
                                             vector2,
                                             vector3
                                     )
                                  ).T

            slice_obj["vectors"] = vector_in_slice
            slice_obj["norm"]    = np.sqrt(vector1**2 + vector2**2 + vector3**2)
            slice_obj.set_active_vectors("vectors")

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
    def createVisualisation(self, outputDir, screenshot=None):
        streamlines_scalar     = self.dict_arg["streamlines_scalar"]
        volume_scalar          = self.dict_arg["volume_scalar"] 

        fileName            = self.pathObject.getFileNameNoExt(self.index)

        # off_screen to save screenshots without opening plotter.show()
        plotter = None
        if (screenshot is None) or (not self.pathObject.JSONFileExists(screenshot)):
            window_width    = self.dict_dft["window_width_interactive"]
            window_height   = self.dict_dft["window_height_interactive"]
            plotter = pv.Plotter(off_screen = False, window_size=[window_width, window_height])
        else:
            window_width    = self.dict_dft["window_width_screenshot"]
            window_height   = self.dict_dft["window_height_screenshot"]
            plotter = pv.Plotter(off_screen = True,  window_size=[window_width, window_height])

        # Plot vectors
        if self.dict_arg["plot_vector"]:
            for slice in self.slices:
                factor = float(self.dict_dft["factor_vector"]/ np.max(self.dat.cut_ad[self.dict_arg["vector_scalar"]]))
                arrows            = slice.glyph( orient="vectors",
                                                scale="norm", 
                                                factor=factor,#self.dict_dft["factor_vector"],
                                                tolerance=self.dict_dft["tolerance_vector"])
                plotter.add_mesh(arrows,
                                    color=self.dict_dft["color_vector"],
                                    lighting=self.dict_dft["lighting_vector"])

        # Create slices if present
        if self.dict_arg["plot_slice"]:
            try:
                title = "Slice"
                show_slice_bar = self.dict_dft["colorbar_slice"]

                slice_bar_dict = dict(title="{0:s}: {1:s}".format(title, self.dict_arg["slice_scalar"]), 
                                    interactive=self.dict_dft["colorbar_volume_interactive"], 
                                    vertical=self.dict_dft["colorbar_vertical"],
                                    font_family=self.dict_dft["colorbar_font"],
                                    color=self.dict_dft["colorbar_color"],
                                    title_font_size=self.dict_dft["colorbar_title_font_size"],
                                    label_font_size=self.dict_dft["colorbar_label_font_size"],
                                    outline=self.dict_dft["colorbar_outline"], 
                                    fmt=self.dict_dft["colorbar_slice_label_format"], 
                                    width=self.dict_dft["colorbar_width"],
                                    height=self.dict_dft["colorbar_height"],
                                    position_x=self.dict_dft["colorbar_slice_x"],
                                    position_y=self.dict_dft["colorbar_slice_y"],
                                    n_labels=self.dict_dft["colorbar_slice_n_labels"])
                
                for slice in self.slices:
                    clim = None
                    if self.dict_arg["slclim"] is not None: clim = self.dict_arg["slclim"]

                    plotter.add_mesh(slice, 
                                     scalars=self.dict_arg["slice_scalar"],
                                     clim=clim,
                                     cmap=self.dict_dft["cmap_slice"],
                                     scalar_bar_args=slice_bar_dict,
                                     show_scalar_bar=show_slice_bar,
                                     opacity=self.dict_dft["opacity_slice"],
                                     lighting=self.dict_dft["lighting_slice"])

                    if self.dict_dft["wireframe_slice"]: 
                        plotter.add_mesh(slice,
                            style="wireframe",
                            show_scalar_bar=False,
                            color=self.dict_dft["wireframe_color"])

            except ValueError:

                    eh.Error().SliceNoPoints(self.dict_dft["slice_origin"][0])

            except:
                eh.Error().errorNotHandled()

        # Plot the volume 
        if (self.dict_arg["plot_volume"]) and (self.mesh_vl is not None):

            show_scalar_bar = self.dict_dft["colorbar_volume"]
            
            volume_bar_dict = dict(title="Volume: " + volume_scalar, 
                                    interactive=self.dict_dft["colorbar_volume_interactive"], 
                                    vertical=self.dict_dft["colorbar_vertical"],
                                    color=self.dict_dft["colorbar_color"],
                                    title_font_size=self.dict_dft["colorbar_title_font_size"],
                                    label_font_size=self.dict_dft["colorbar_label_font_size"],
                                    outline=self.dict_dft["colorbar_outline"], 
                                    font_family=self.dict_dft["colorbar_font"],
                                    fmt=self.dict_dft["colorbar_volume_label_format"], 
                                    width=self.dict_dft["colorbar_width"],
                                    height=self.dict_dft["colorbar_height"],
                                    position_x=self.dict_dft["colorbar_volume_x"],
                                    position_y=self.dict_dft["colorbar_volume_y"],
                                    n_labels=self.dict_dft["colorbar_volume_n_labels"])

            plotter.add_mesh(
                self.mesh_vl,
                clim=self.dict_arg["vclim"],
                scalars=volume_scalar,
                cmap=self.dict_dft["cmap_volume"],
                opacity=self.dict_dft["opacity_volume"],
                scalar_bar_args = volume_bar_dict,
                show_scalar_bar=show_scalar_bar,
                lighting=self.dict_dft["lighting_volume"])

            if self.dict_dft["wireframe_vl"]:
                plotter.add_mesh(self.mesh_vl,
                style="wireframe",
                show_scalar_bar=False,
                color=self.dict_dft["wireframe_color"])

        # Plot the streamlines saved in a txt file
        if (self.dict_arg["plot_streamlines"]) and (self.mesh_sl is not None):
            streamlines_bar_dict = None

            if streamlines_scalar != "": 
                self.mesh_sl[streamlines_scalar] = self.data_dict_sl[streamlines_scalar]

                streamlines_bar_dict = dict(title="Streamlines: " + streamlines_scalar, 
                                        interactive=self.dict_dft["colorbar_streamlines_interactive"], 
                                        vertical=self.dict_dft["colorbar_vertical"],
                                        color=self.dict_dft["colorbar_color"],
                                        title_font_size=self.dict_dft["colorbar_title_font_size"],
                                        label_font_size=self.dict_dft["colorbar_label_font_size"],
                                        outline=self.dict_dft["colorbar_outline"], 
                                        font_family=self.dict_dft["colorbar_font"],
                                        fmt=self.dict_dft["colorbar_streamlines_label_format"], 
                                        width=self.dict_dft["colorbar_width"],
                                        height=self.dict_dft["colorbar_height"],
                                        position_x=self.dict_dft["colorbar_streamlines_x"],
                                        position_y=self.dict_dft["colorbar_streamlines_y"],
                                        n_labels=self.dict_dft["colorbar_streamlines_n_labels"])

            else: streamlines_scalar = None

            tubes_clipped = self.mesh_sl.tube(radius=self.dict_dft["tube_radius"])

            # Clip according to bounds of user
            user_bounds    = self.getConfinedBoundaries().flatten()
            tubes_clipped  = tubes_clipped.clip_box(user_bounds, invert=False)


            if tubes_clipped.n_cells != 0:
                plotter.add_mesh(tubes_clipped,
                                    clim=self.dict_arg["sclim"],
                                    scalars=streamlines_scalar,
                                    cmap=self.dict_dft["cmap_streamlines"],
                                    scalar_bar_args = streamlines_bar_dict,
                                    opacity=self.dict_dft["opacity_streamlines"],
                                    show_scalar_bar=self.dict_dft["colorbar_streamlines"],
                                    lighting=self.dict_dft["lighting_streamlines"])

            else:
                print("No streamlines are present within the provided bounds.")

        # Plot the rays 
        if self.dict_arg["visrays"] is not None:
            for ray_name in self.dict_arg["visrays"]:
                r0, r1     = self.quant.retrieveRayEndPoints(ray_name)
                length     = np.sqrt(np.sum((r1 - r0)**2))
                arrow_mesh = pv.Arrow(start=r0,
                                      direction=r1 - r0,
                                      tip_length=0.6 / length,
                                      tip_radius=0.3 / length,
                                      shaft_radius=0.2 / length,
                                      scale=length)
                plotter.add_mesh(arrow_mesh)

        if self.dict_dft["show_grid"]:
                plotter.show_bounds(font_size=50, axes_ranges=[-20.0, 20., 0, 35, -100, 100], 
                                    xtitle="x [Mm]", ytitle="y [Mm]", ztitle="z [Mm]", font_family=self.dict_dft["colorbar_font"], color=self.dict_dft["textbox_color"])
            

        if self.dict_arg["dat_loaded"]:
            bounds = self.dat.getBoundariesCuttedGrid()
            if self.dat.enable_units: bounds = bounds / float(self.dat.ds.length_unit)

            if self.dict_dft["show_grid"]:
                plotter.show_bounds(bounds=bounds.flatten(), font_size=50, axes_ranges=[-20.0, 20., 0, 35, -100, 100], 
                                    xtitle="x [Mm]", ytitle="y [Mm]", ztitle="z [Mm]", font_family=self.dict_dft["colorbar_font"], color=self.dict_dft["textbox_color"])
                                    
            if self.dict_dft["show_time"]:
                dft_format      = self.dict_dft["textbox_format"]
                factor          = eval(self.dict_dft["time_factor"])
                time            = self.dat.getTime()
                time_nml        = time / factor
                text            = dft_format.format(time_nml)

                plotter.add_text(text,  
                                position=self.dict_dft['textbox_position'],
                                font=self.dict_dft["textbox_font"],
                                font_size=self.dict_dft["textbox_font_size"],
                                color=self.dict_dft['textbox_color'])

        else:
            print("Since no data file has been loaded, the time & bounds cannot be displayed.")

        plotter.set_background(self.dict_dft["background_colour"])


        self.save_camera_settings(plotter, screenshot)
        
        # Left-mouse click for distance measurement
        if self.dict_arg["ruler"]:
            def distance(a, b, distance):
                plotter.add_text(f'Distance: {distance:.2f}', name='dist', color=self.dict_dft['textbox_color'])
            plotter.add_measurement_widget(distance, color=self.dict_dft['textbox_color'])

        if screenshot is None: plotter.show()

        else:
            if not self.pathObject.JSONFileExists(screenshot):
                th.Text("No camera settings detected to make a screenshot. Press p in the plot window to save camera settings.")
                plotter.show()

            else: 
                self.readCameraMatrix(plotter, screenshot)
                pngPath         = self.pathObject.createDir(outputDir, "png", screenshot, 3)
                outputFilePath  = os.path.join(pngPath, fileName + ".png")
                plotter.screenshot(outputFilePath, window_size=[window_width, window_height])


                if self.dict_dft["pdf"]:
                    pdfPath         = self.pathObject.createDir(outputDir, "pdf", screenshot, 3)
                    outputFilePath  = os.path.join(pdfPath, fileName + ".pdf")
                    plotter.save_graphic(outputFilePath)
                    
                plotter.close()

    # Press p to save camera settings
    def save_camera_settings(self, plotter, camera_settings_name):
        def my_cpos_callback():
            cameraMatrix    = {"position"  : plotter.camera.position,
                            "focus"     : plotter.camera.focal_point,
                            "direction" : plotter.camera.up}
            self.pathObject.writeJSONFile(cameraMatrix, camera_settings_name)

        plotter.add_key_event("p", my_cpos_callback)

    # Read camera settings from JSON file
    def readCameraMatrix(self, plotter, camera_settings_name):
        output_dir      = os.getcwd()
        output_dir      = os.path.expanduser(output_dir)

        json_file_name  = camera_settings_name + ".json"
        inputDirJSON    = os.path.join(output_dir, "json")
        inputFileJSON   = os.path.join(inputDirJSON, json_file_name)

        if self.pathObject.JSONFileExists(camera_settings_name):
            with open(inputFileJSON, 'r') as openfile:

                # Reading from json file
                cameraMatrix = json.load(openfile)

                position    = np.asarray(cameraMatrix["position"], dtype=float)
                focus       = np.asarray(cameraMatrix["focus"],dtype=float)
                direction   = np.asarray(cameraMatrix["direction"],dtype=float)

                plotter.camera_position = [position, focus, direction]
        
        else: print("Camera settings not detected. Using default camera settings.")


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

    def sliceOriginInDomain(self):
        inDomain        = True
        seeds           = self.dict_dft["slice_origin"]
        n_slices        = self.dict_dft["n_slices"]
        xmin            = self.dict_dft["xmin"]
        xmax            = self.dict_dft["xmax"]
        ymin            = self.dict_dft["ymin"]
        ymax            = self.dict_dft["ymax"]
        zmin            = self.dict_dft["zmin"]
        zmax            = self.dict_dft["zmax"]
        bounds_dft_str  = np.array([xmin, xmax, ymin, ymax, zmin, zmax], dtype=str)
        bounds_dft_flt  = np.zeros_like(bounds_dft_str, dtype=float)

        bounds_grid     = self.dat.getBoundariesCuttedGrid() 
        
        if self.dat.getGeometry() == "cartesian":
            bounds_grid[:]  /=  float(self.dat.ds.length_unit)  

        elif self.dat.getGeometry() == "spherical":
            r_max            = bounds_grid[0, 1]          

            bounds_grid[0, :]       = [-r_max, r_max]
            bounds_grid[1, :]       = [-r_max, r_max]
            bounds_grid[2, :]       = [-r_max, r_max]

        for k in range(3):
            bounds_min = bounds_dft_str[2*k]
            bounds_max = bounds_dft_str[2*k + 1] 

            if bounds_min == "min": bounds_dft_flt[2*k]     = float(bounds_grid[k, 0])
            else: bounds_dft_flt[2*k] = float(bounds_min)

            if bounds_max == "max": bounds_dft_flt[2*k + 1] = float(bounds_grid[k, 1])
            else: bounds_dft_flt[2*k + 1] = float(bounds_max)
        
        for i in range(n_slices):
            seed_i = seeds[i]

            for j in range(3):
                bounds_min = bounds_dft_flt[2*j]
                bounds_max = bounds_dft_flt[2*j + 1]

                if seed_i[j] <= bounds_min: 
                    inDomain = False
                    break

                if seed_i[j] >= bounds_max:
                    inDomain = False
                    break

        return inDomain

    # Returns the physical boundaries of the cutted grid
    def getConfinedBoundaries(self):
        user_bounds_lower = np.array([self.dict_dft["xmin"], self.dict_dft["ymin"], self.dict_dft["zmin"]])
        user_bounds_upper = np.array([self.dict_dft["xmax"], self.dict_dft["ymax"], self.dict_dft["zmax"]])
        lower_bounds      = np.array(self.mesh_sl.bounds[0::2])
        upper_bounds      = np.array(self.mesh_sl.bounds[1::2])
        boundaries        = np.zeros((3, 2))

        if user_bounds_lower[0] != "min": 
            lower_bounds[0] = float(user_bounds_lower[0]) 
        if user_bounds_lower[1] != "min": 
            lower_bounds[1] = float(user_bounds_lower[1]) 
        if user_bounds_lower[2] != "min": 
            lower_bounds[2] = float(user_bounds_lower[2]) 

        if user_bounds_upper[0] != "max": 
            upper_bounds[0] = float(user_bounds_upper[0]) 
        if user_bounds_upper[1] != "max": 
            upper_bounds[1] = float(user_bounds_upper[1]) 
        if user_bounds_upper[2] != "max": 
            upper_bounds[2] = float(user_bounds_upper[2]) 

        boundaries[:, 0] = lower_bounds
        boundaries[:, 1] = upper_bounds

        return boundaries