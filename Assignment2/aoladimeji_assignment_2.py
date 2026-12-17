
######################################################################
# Edit the following function definition, replacing the words
# 'name' with your name and 'hawkid' with your hawkid.
#
# Note: Your hawkid is the login name you use to access ICON, and not
# your firsname-lastname@uiowa.edu email address.
#
# def hawkid():
#     return(["Caglar", "ckoylu"])
######################################################################

def hawkid():
    return(["Akinwale Oladimeji", "aoladimeji"])


######################################################################
# Problem 1 (10 Points)
#
# This function reads all the feature classes in a workspace
# (folder or geodatabase) and prints the name of each feature
# class and its geometry type.
######################################################################

def printFeatureClassNames(workspace):
    try:
        import arcpy

        # Check if the workspace exists
        if not arcpy.Exists(workspace):
            print("Error: Workspace does not exist.")
            return

        arcpy.env.workspace = workspace

        # List available feature classes
        feature_classes = arcpy.ListFeatureClasses()

        # Check if the workspace contains any feature classes
        if not feature_classes:
            print("No feature classes found in the workspace.")
            return

        # Print each feature class and its shape type
        for fc in feature_classes:
            shape = arcpy.Describe(fc).shapeType.lower()

            if shape == "polyline":
                shape = "line"

            print(f"{fc} is a {shape} feature class")

    except Exception as e:
        print("Error:", e)


######################################################################
# Problem 2 (20 Points)
#
# This function reads all the attribute names in a feature class
# or shapefile and prints each attribute name and its type
# only if it is a numerical type.
######################################################################

def printNumericalFieldNames(inputFc, workspace):
    try:
        import arcpy
        import os

        # Find the feature class
        fc = os.path.join(workspace, inputFc)

        if not arcpy.Exists(workspace):
            print("Error: Workspace does not exist.")
            return

        if not arcpy.Exists(fc):
            print("Error: Feature class does not exist.")
            return

        # Identify numerical fields
        numerical_types = ["SmallInteger", "Integer", "BigInteger",
                           "Single", "Double"]

        found = False

        # Print numerical field names and types
        for field in arcpy.ListFields(fc):
            if field.type in numerical_types:
                print(f"{field.name} is a {field.type} field")
                found = True

        # Report when no numerical fields are found
        if not found:
            print("No numerical fields found in the feature class.")

    except Exception as e:
        print("Error:", e)


######################################################################
# Problem 3 (30 Points)
#
# Given a geodatabase, shape type and output geodatabase,
# this function creates a new geodatabase and copies only
# the feature classes with the specified shape type.
######################################################################

def exportFeatureClassesByShapeType(input_geodatabase, shapeType,
                                    output_geodatabase):
    try:
        import arcpy
        import os

        # Check the input geodatabase
        if not arcpy.Exists(input_geodatabase):
            print("Error: Input geodatabase does not exist.")
            return

        # Check the shape type
        shape = shapeType.lower()

        if shape not in ["point", "line", "polygon"]:
            print("Error: Invalid shape type.")
            return

        if shape == "line":
            shape = "polyline"

        if arcpy.Exists(output_geodatabase):
            print("Error: Output geodatabase already exists.")
            return

        # Create the output geodatabase
        folder = os.path.dirname(output_geodatabase)
        name = os.path.basename(output_geodatabase)
        arcpy.management.CreateFileGDB(folder, name)

        arcpy.env.workspace = input_geodatabase

        # Copy feature classes with the matching shape
        for fc in arcpy.ListFeatureClasses():
            fc_path = os.path.join(input_geodatabase, fc)

            if arcpy.Describe(fc_path).shapeType.lower() == shape:
                output_fc = os.path.join(output_geodatabase, fc)
                arcpy.management.CopyFeatures(fc_path, output_fc)
                print("Exported:", fc)

    except Exception as e:
        print("Error:", e)


######################################################################
# Problem 4 (40 Points)
#
# Given an input feature class or shapefile and a table,
# join the table to the feature class using one-to-one
# and export the result to a new feature class.
# Print the number of matched and unmatched records.
######################################################################

def exportAttributeJoin(inputFc, idFieldInputFc, inputTable,
                        idFieldTable, workspace):
    import arcpy
    import os

    layer = "join_layer"

    try:
        # Set the input paths
        fc = os.path.join(workspace, inputFc)
        table = os.path.join(workspace, inputTable)

        # Create the correct output name for shapefiles
        # and geodatabase feature classes
        if inputFc.lower().endswith(".shp"):
            basename = os.path.splitext(os.path.basename(inputFc))[0]
            output = os.path.join(workspace, basename + "_joined.shp")
        else:
            output = os.path.join(workspace, inputFc + "_joined")

        # Check that the data and fields exist
        if not arcpy.Exists(fc) or not arcpy.Exists(table):
            print("Error: Input data does not exist.")
            return

        if not arcpy.ListFields(fc, idFieldInputFc):
            print("Error: Feature class join field not found.")
            return

        if not arcpy.ListFields(table, idFieldTable):
            print("Error: Table join field not found.")
            return

        if arcpy.Exists(output):
            print("Error: Output already exists.")
            return

        # Read table IDs
        ids = []
        with arcpy.da.SearchCursor(table, [idFieldTable]) as rows:
            for row in rows:
                if row[0] is not None:
                    ids.append(row[0])

        # Make sure table IDs are unique
        if len(ids) != len(set(ids)):
            print("Error: Duplicate IDs found in the table.")
            return

        # Count matched and unmatched records
        matched = 0
        unmatched = 0

        with arcpy.da.SearchCursor(fc, [idFieldInputFc]) as rows:
            for row in rows:
                if row[0] in ids:
                    matched += 1
                else:
                    unmatched += 1

        # Remove an existing temporary layer before creation
        if arcpy.Exists(layer):
            arcpy.management.Delete(layer)

        # Join the table and export the result
        arcpy.management.MakeFeatureLayer(fc, layer)

        arcpy.management.AddJoin(
            layer, idFieldInputFc, table, idFieldTable,
            "KEEP_ALL", join_operation="JOIN_ONE_TO_FIRST"
        )

        arcpy.conversion.ExportFeatures(layer, output)

        print("Matched records:", matched)
        print("Unmatched records:", unmatched)

    except Exception as e:
        print("Error:", e)

    finally:
        # Remove the temporary layer after processing
        if arcpy.Exists(layer):
            arcpy.management.Delete(layer)


######################################################################
# MAKE NO CHANGES BEYOND THIS POINT.
######################################################################

if __name__ == '__main__' and hawkid()[1] == "hawkid":
    print('### Error: YOU MUST provide your hawkid in the hawkid() function.')
