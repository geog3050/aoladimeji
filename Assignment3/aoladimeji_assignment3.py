"""Assignment 3: Spatial Overlays and Areal Interpolation.
Complete three functions using ArcPy and pathlib.Path. Prepare and project
copies before analysis; preserve inputs and avoid hardcoded paths or values.
Check input paths, geometry types, fields, coordinate systems, and output names.
Use try/except handling to catch and report errors.
Find and download census boundaries, a census/ACS numeric attribute, and roads (or another dataset with line geometry).
"""


def hawkid():
    return ["Akinwale Oladimeji", "aoladimeji"]

# Problem 1 (20 points)
def prepare_data(input_fc, output_geodatabase, out_coordinate_system,
                 join_table=None, join_field=None, value_field=None):
    try:
        import arcpy
        import csv
        from pathlib import Path

        # Set the paths
        input_fc = Path(input_fc)
        gdb = Path(output_geodatabase)
        output_fc = gdb / input_fc.stem

        # Check the input file
        if not arcpy.Exists(str(input_fc)):
            print("Input file does not exist.")
            return None

        # Check the coordinate systems
        input_sr = arcpy.Describe(str(input_fc)).spatialReference
        output_sr = arcpy.SpatialReference(out_coordinate_system)

        if input_sr.name == "Unknown":
            print("Input coordinate system is unknown.")
            return None

        if output_sr.type != "Projected" or output_sr.linearUnitName != "Meter":
            print("Output coordinate system must use meters.")
            return None

        # Check the optional CSV information
        if join_table is not None or join_field is not None or value_field is not None:
            if join_table is None or join_field is None or value_field is None:
                print("All three CSV arguments are required.")
                return None

            if not Path(join_table).is_file():
                print("CSV file does not exist.")
                return None

            if arcpy.Describe(str(input_fc)).shapeType != "Polygon":
                print("CSV join requires polygons.")
                return None

            # Check the required CSV fields
            with open(join_table, newline="", encoding="utf-8-sig") as file:
                reader = csv.DictReader(file)
                csv_fields = reader.fieldnames

            if not csv_fields or join_field not in csv_fields or value_field not in csv_fields:
                print("Required CSV field does not exist.")
                return None

            # Check the polygon join field
            polygon_fields = [field.name for field in arcpy.ListFields(str(input_fc))]

            if join_field not in polygon_fields:
                print("Join field does not exist in the polygons.")
                return None

        # Create the geodatabase
        if not arcpy.Exists(str(gdb)):
            arcpy.management.CreateFileGDB(str(gdb.parent), gdb.name)

        # Check if output exists
        if arcpy.Exists(str(output_fc)):
            print("Output already exists.")
            return None

        # Check if the attribute table exists
        if join_table is not None:
            table = gdb / (input_fc.stem + "_attributes")

            if arcpy.Exists(str(table)):
                print("Attribute table already exists.")
                return None

        # Project the shapefile
        arcpy.management.Project(str(input_fc), str(output_fc), output_sr)

        # Join the CSV data if provided
        if join_table is not None:

            arcpy.management.CreateTable(str(gdb), table.name)
            arcpy.management.AddField(str(table), join_field, "TEXT", field_length=50)
            arcpy.management.AddField(str(table), value_field, "DOUBLE")

            # Copy the two CSV columns into the table
            with open(join_table, newline="", encoding="utf-8-sig") as file:
                reader = csv.DictReader(file)

                with arcpy.da.InsertCursor(str(table), [join_field, value_field]) as cursor:
                    for row in reader:
                        cursor.insertRow([row[join_field], float(row[value_field])])

            # Join the population values to the polygons
            arcpy.management.JoinField(
                str(output_fc), join_field,
                str(table), join_field, [value_field]
            )

        return str(output_fc)

    except Exception as e:
        print("Error:", e)
        return None


# Problem 2 (40 points)
def estimatePopulationInZone(source_polygons, population_field, study_zone,
                             output_fc):
    try:
        import arcpy
        from pathlib import Path

        # Check the input files
        if not arcpy.Exists(str(source_polygons)) or not arcpy.Exists(str(study_zone)):
            print("Input data does not exist.")
            return None

        # Check the geometry types
        if arcpy.Describe(str(source_polygons)).shapeType != "Polygon":
            print("Source data must be polygons.")
            return None

        if arcpy.Describe(str(study_zone)).shapeType != "Polygon":
            print("Study zone must be polygons.")
            return None

        # Check the population field
        fields = [f for f in arcpy.ListFields(str(source_polygons))
                  if f.name == population_field]

        if not fields or fields[0].type not in ("Integer", "SmallInteger", "Double", "Single", "BigInteger"):
            print("Population field must be numeric.")
            return None

        # Check the coordinate systems
        sr1 = arcpy.Describe(str(source_polygons)).spatialReference
        sr2 = arcpy.Describe(str(study_zone)).spatialReference

        if sr1.type != "Projected" or sr2.type != "Projected":
            print("Both inputs must be projected.")
            return None

        if sr1.factoryCode != sr2.factoryCode or sr1.linearUnitName != "Meter":
            print("Both inputs must use the same coordinate system in meters.")
            return None

        # Check the output
        output_fc = str(Path(output_fc))

        if arcpy.Exists(output_fc):
            print("Output already exists.")
            return None

        # Make temporary copies
        source_copy = "memory/source_copy"
        combined_zone = "memory/combined_zone"

        arcpy.management.CopyFeatures(str(source_polygons), source_copy)

        # Calculate the original polygon area
        arcpy.management.AddField(source_copy, "SRC_KM2", "DOUBLE")
        arcpy.management.CalculateGeometryAttributes(
            source_copy, [["SRC_KM2", "AREA"]],
            area_unit="SQUARE_KILOMETERS"
        )

        # Combine the study zone and intersect
        arcpy.management.Dissolve(str(study_zone), combined_zone)
        arcpy.analysis.Intersect([source_copy, combined_zone], output_fc)

        # Calculate overlapping area
        arcpy.management.AddField(output_fc, "PART_KM2", "DOUBLE")
        arcpy.management.CalculateGeometryAttributes(
            output_fc, [["PART_KM2", "AREA"]],
            area_unit="SQUARE_KILOMETERS"
        )

        # Calculate estimated population
        arcpy.management.AddField(output_fc, "EST_POP", "DOUBLE")

        expression = f"0 if !SRC_KM2! == 0 or !{population_field}! is None else !{population_field}! * !PART_KM2! / !SRC_KM2!"

        arcpy.management.CalculateField(
            output_fc, "EST_POP", expression, "PYTHON3"
        )

        # Add up the estimated population
        total = 0

        with arcpy.da.SearchCursor(output_fc, ["EST_POP"]) as cursor:
            for row in cursor:
                total += row[0]

        # Delete temporary data
        arcpy.management.Delete(source_copy)
        arcpy.management.Delete(combined_zone)

        return total

    except Exception as e:
        print("Error:", e)
        return None


# Problem 3 (40 points)
def summarizeLineLength(lines, polygons, polygon_id_field, output_fc):
    try:
        import arcpy
        from pathlib import Path

        # Check the input files
        if not arcpy.Exists(str(lines)) or not arcpy.Exists(str(polygons)):
            print("Input data does not exist.")
            return None

        # Check the geometry types
        if arcpy.Describe(str(lines)).shapeType != "Polyline":
            print("Lines input must contain lines.")
            return None

        if arcpy.Describe(str(polygons)).shapeType != "Polygon":
            print("Polygons input must contain polygons.")
            return None

                # Check the polygon ID field
        fields = [field.name for field in arcpy.ListFields(str(polygons))]

        if polygon_id_field not in fields:
            print("Polygon ID field does not exist.")
            return None

        # Check that polygon IDs are unique
        polygon_ids = []

        with arcpy.da.SearchCursor(str(polygons), [polygon_id_field]) as cursor:
            for row in cursor:
                polygon_ids.append(row[0])

        if len(polygon_ids) != len(set(polygon_ids)):
            print("Polygon IDs must be unique.")
            return None

        # Check the coordinate systems
        sr1 = arcpy.Describe(str(lines)).spatialReference
        sr2 = arcpy.Describe(str(polygons)).spatialReference

        if sr1.type != "Projected" or sr2.type != "Projected":
            print("Both inputs must be projected.")
            return None

        if sr1.factoryCode != sr2.factoryCode or sr1.linearUnitName != "Meter":
            print("Both inputs must use the same coordinate system in meters.")
            return None

        # Check the output
        output_fc = str(Path(output_fc))

        if arcpy.Exists(output_fc):
            print("Output already exists.")
            return None

        # Copy polygons to keep all of them
        arcpy.management.CopyFeatures(str(polygons), output_fc)

        # Intersect lines and polygons
        intersect_fc = "memory/intersect_lines"
        summary_table = "memory/line_summary"

        arcpy.analysis.Intersect([str(lines), str(polygons)], intersect_fc, "ALL", None, "LINE")

        # Calculate line lengths
        arcpy.management.AddField(intersect_fc, "SEG_KM", "DOUBLE")
        arcpy.management.CalculateGeometryAttributes(
            intersect_fc, [["SEG_KM", "LENGTH"]],
            length_unit="KILOMETERS"
        )

        # Summarize lengths for each polygon
        arcpy.analysis.Statistics(
            intersect_fc,
            summary_table,
            [["SEG_KM", "SUM"]],
            polygon_id_field
        )

        # Join the summarized lengths
        arcpy.management.JoinField(
            output_fc,
            polygon_id_field,
            summary_table,
            polygon_id_field,
            ["SUM_SEG_KM"]
        )

        # Create the final length field
        arcpy.management.AddField(output_fc, "LINE_KM", "DOUBLE")

        # Copy the totals and replace missing values with zero
        arcpy.management.CalculateField(
            output_fc,
            "LINE_KM",
            "0 if !SUM_SEG_KM! is None else !SUM_SEG_KM!",
            "PYTHON3"
        )

        # Remove the temporary summary field
        arcpy.management.DeleteField(output_fc, "SUM_SEG_KM")

        # Delete temporary data
        arcpy.management.Delete(intersect_fc)
        arcpy.management.Delete(summary_table)

        return output_fc

    except Exception as e:
        print("Error:", e)
        return None


######################################################################
# MAKE NO CHANGES BEYOND THIS POINT.
######################################################################
if __name__ == "__main__" and hawkid()[1] == "hawkid":
    print("### Error: YOU MUST provide your HawkID in the hawkid() function.")
