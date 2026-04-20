# Data Documentation

## Overview
This data is converted from geospatial files for drone forest monitoring analysis.

## Coordinate System
- **EPSG:32649** (WGS 84 / UTM zone 49N)
- Unit: meters

---

## Data Files

### 1. takeoff_points.csv
**Description:** Candidate takeoff/landing points for drones

| Field     | Type    | Description           |
| --------- | ------- | --------------------- |
| id        | Integer | Sequence ID           |
| x         | Float   | X coordinate (meters) |
| y         | Float   | Y coordinate (meters) |
| elevation | Float   | Elevation (meters)    |
| region_id | Integer | Region ID             |

**Records:** 19,004

---

### 2. forest_patches.csv
**Description:** Forest patch polygons (task areas)

| Field      | Type    | Description                    |
| ---------- | ------- | ------------------------------ |
| id         | Integer | Patch ID                       |
| center_x   | Float   | Centroid X coordinate (meters) |
| center_y   | Float   | Centroid Y coordinate (meters) |
| area       | Float   | Area (square meters)           |
| num_points | Integer | Boundary vertex count          |

**Records:** 46

---

### 3. road_network.csv
**Description:** Road network lines

| Field      | Type    | Description                 |
| ---------- | ------- | --------------------------- |
| id         | Integer | Road ID                     |
| num_points | Integer | Number of coordinate points |
| start_x    | Float   | Start point X (meters)      |
| start_y    | Float   | Start point Y (meters)      |
| end_x      | Float   | End point X (meters)        |
| end_y      | Float   | End point Y (meters)        |

**Records:** 4,697

---

### 4. road_network_points.csv
**Description:** Detailed road coordinate points

| Field     | Type    | Description                         |
| --------- | ------- | ----------------------------------- |
| road_id   | Integer | Road ID (links to road_network.csv) |
| point_seq | Integer | Point sequence number               |
| x         | Float   | X coordinate (meters)               |
| y         | Float   | Y coordinate (meters)               |

**Records:** 55,189

---

## Source Files
- takeoff_points.geojson
- Task_Area_Project.shp
- road_network_line.shp

## Generated
- Date: 2026-04-16
- Tool: Geopandas
