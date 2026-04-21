"""
生成六边形划分可视化 - 使用 PDF 后端
"""
import numpy as np
from shapely.geometry import LineString, Point, Polygon as ShapelyPolygon
from shapely.ops import unary_union, nearest_points
import geopandas as gpd
import math
import matplotlib
matplotlib.use('pdf')
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import os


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

print("绘制图形...")

fig, ax = plt.subplots(1, 1, figsize=(14, 12))

forest_gdf.boundary.plot(ax=ax, color='green', linewidth=1)
road_gdf.plot(ax=ax, color='gray', linewidth=1, alpha=0.6)
hex_gdf.boundary.plot(ax=ax, color='blue', linewidth=1, alpha=0.5)
anchor_gdf.plot(ax=ax, color='red', markersize=80, marker='^')
line_gdf.plot(ax=ax, color='red', linewidth=0.8, alpha=0.4, linestyle='--')

ax.set_xlabel('Easting (m)', fontsize=12)
ax.set_ylabel('Northing (m)', fontsize=12)
ax.set_title('Hexagonal Grid Partitioning Result', fontsize=14, fontweight='bold')
ax.set_aspect('equal')
ax.grid(True, alpha=0.3, linestyle='--')

info_text = f'Hexagon Radius: {R_prime}m\nGrid Count: {len(best_centers)}\nAnchors: {len(anchors)}'
ax.text(0.02, 0.02, info_text, transform=ax.transAxes, fontsize=10,
       verticalalignment='bottom',
       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.tight_layout()

os.makedirs('images', exist_ok=True)

output_path = 'images/hex_grid_result.pdf'
fig.savefig(output_path)
plt.close()

print(f"PDF已保存: {output_path}")
print(f"文件大小: {os.path.getsize(output_path)} bytes")
