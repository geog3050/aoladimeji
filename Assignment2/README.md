# Assignment 2: Geospatial Data Processing with ArcPy

## Overview

This assignment demonstrates the use of Python and ArcPy for feature class inspection, numerical field identification, geodatabase management, and attribute joins.

## Revisions

The following revisions were made in response to Dr Caglar Koylu's feedback:

| Problem | Issue Identified | Revision Made |
|---|---|---|
| Problem 1 | No response when the workspace contains no feature classes. | Added a check and an informative message for empty workspaces. |
| Problem 2 | No response when a feature class contains no numerical fields. | Added a check and an informative message when no numerical fields are found. |
| Problem 3 | No corrections required. | Retained the original implementation. |
| Problem 4 | Existing temporary layers were not cleared before creating a new layer. | Added a check to delete existing temporary layers before creating the join layer. |
| Problem 4 | Incorrect output naming caused shapefile export failure. | Corrected the output naming convention to generate valid filenames ending in `_joined.shp`. |

## Testing and Validation

The revised functions were tested using the ArcGIS Pro Python environment. Testing confirmed that:

- Empty workspaces are handled appropriately.
- Feature classes without numerical fields return an informative message.
- Joined shapefiles are successfully exported.
- Temporary join layers are properly removed after execution.

## Python Script

[View the revised Assignment 2 Python script](aoladimeji_assignment_2.py)