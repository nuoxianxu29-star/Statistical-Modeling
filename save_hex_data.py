"""
保存六边形划分结果为 shapefile
"""
import numpy as np
from shapely.geometry import LineString, Point, Polygon as ShapelyPolygon
from shapely.ops import unary_union, nearest_points
import geopandas as gpd
import math


WORKING_CRS = "EPSG:32649"

print("加载数据...")

forest_gdf = gpd.read_file('yuaanshi_data/Task_Area_Project.shp')
if forest_gdf.crs is None:
    forest_gdf = forest_gdf.set_crs('EPSG:32649')
forest_gdf = forest_gdf.to_crs('EPSG:32649')

road_gdf = gpd.read_file('yuaanshi_data/road_network_line.shp')
if road_gdf.crs is None:
    road_gdf = road_gdf.set_crs('EPSG:32649')
road_gdf = road_gdf.to_crs('EPSG:32649')

R_prime = 500

def isCoveringField(center, field_geom, R=R_prime):
    cx, cy = center
    hex_points = []
    for k in range(6):
        angle = math.radians(60 * k + 30)
        px = cx + R * math.cos(angle)
        py = cy + R * math.sin(angle)
        hex_points.append((px, py))
    hex_poly = ShapelyPolygon(hex_points)
    return hex_poly.intersects(field_geom)

fields_geom = unary_union(forest_gdf.geometry.tolist())
x_min, y_min, x_max, y_max = fields_geom.bounds

N_x = math.ceil((x_max - x_min) / (math.sqrt(3) * R_prime)) + 2
N_y = math.ceil((y_max - y_min) / (1.5 * R_prime)) + 2

grid_centers = []
for i in range(N_x):
    for j in range(N_y):
        offset_x = i * math.sqrt(3) * R_prime
        offset_y = j * 1.5 * R_prime
        if j % 2 == 1:
            offset_x += (math.sqrt(3) / 2) * R_prime
        grid_centers.append((x_min + offset_x, y_min + offset_y))

valid_centers = [c for c in grid_centers if isCoveringField(c, fields_geom)]
best_centers = valid_centers

road_union = unary_union(road_gdf.geometry.tolist())

anchors = []
for center in best_centers:
    hex_center = Point(center[0], center[1])
    nearest = nearest_points(hex_center, road_union)
    anchor = nearest[1]
    anchors.append((anchor.x, anchor.y))

print(f"网格数: {len(best_centers)}, 锚点数: {len(anchors)}")

hex_gdf = gpd.GeoDataFrame(geometry=[
    ShapelyPolygon([
        (center[0] + R_prime * math.cos(math.radians(60 * k + 30)),
         center[1] + R_prime * math.sin(math.radians(60 * k + 30)))
        for k in range(6)
    ])
    for center in best_centers
], crs=WORKING_CRS)

anchor_gdf = gpd.GeoDataFrame(geometry=[Point(a) for a in anchors], crs=WORKING_CRS)

line_gdf = gpd.GeoDataFrame(geometry=[
    LineString([best_centers[i], anchors[i]])
    for i in range(len(best_centers))
], crs=WORKING_CRS)

import os
os.makedirs('output', exist_ok=True)

hex_gdf.to_file('output/hex_grids.shp')
anchor_gdf.to_file('output/hex_anchors.shp')
line_gdf.to_file('output/hex_lines.shp')

print("数据已保存到 output/ 目录")
print("  - hex_grids.shp (六边形)")
print("  - hex_anchors.shp (锚点)")
print("  - hex_lines.shp (连接线)")
