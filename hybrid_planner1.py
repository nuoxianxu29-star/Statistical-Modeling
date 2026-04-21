"""
六边形网格固定边长500m
"""
from shapely.geometry import LineString, Point, Polygon as ShapelyPolygon
from shapely.ops import unary_union, nearest_points
from shapely.affinity import rotate
import geopandas as gpd
import math
import os

UAV_BATTERY = 7749000
HORIZ_SPEED = 6
HORIZ_POWER = 15250
CLIMB_SPEED = 2.0
CLIMB_POWER = 25160
DESCENT_SPEED = 2.0
DESCENT_POWER = 19825
MAX_FLIGHT_RADIUS = 2000
R_PRIME = 500

WORKING_CRS = "EPSG:32649"


def calculate_energy(path_length, cruise_altitude=100):
    climb_energy = cruise_altitude * CLIMB_POWER / CLIMB_SPEED
    cruise_energy = path_length * HORIZ_POWER / HORIZ_SPEED
    descent_energy = cruise_altitude * DESCENT_POWER / DESCENT_SPEED
    return climb_energy + cruise_energy + descent_energy


def generate_snake_path(geom, angle, swath_width):
    try:
        rotated_geom = rotate(geom, -angle, origin='centroid')
        rotated_minx, rotated_miny, rotated_maxx, rotated_maxy = rotated_geom.bounds
        num_lines = int(math.ceil((rotated_maxy - rotated_miny) / swath_width)) + 1
        lines = []
        for i in range(num_lines):
            y = rotated_miny + i * swath_width
            line = LineString([(rotated_minx, y), (rotated_maxx, y)])
            clipped = line.intersection(rotated_geom)
            if not clipped.is_empty:
                lines.append(clipped)
        
        if not lines:
            return geom.area / swath_width if swath_width > 0 else 0
        
        path_points = []
        for idx, line in enumerate(lines):
            if line.geom_type == 'MultiLineString':
                for l in line.geoms:
                    path_points.extend(list(l.coords))
            else:
                if idx % 2 == 0:
                    path_points.extend(list(line.coords))
                else:
                    path_points.extend(list(line.coords)[::-1])
        
        if len(path_points) < 2:
            return geom.area / swath_width if swath_width > 0 else 0
        
        path = LineString(path_points)
        return path.length
    except:
        return 1000


def create_hexagon(center, R):
    hex_points = []
    for k in range(6):
        angle = math.radians(60 * k + 30)
        px = center[0] + R * math.cos(angle)
        py = center[1] + R * math.sin(angle)
        hex_points.append((px, py))
    return ShapelyPolygon(hex_points)


print("加载数据...")

forest_gdf = gpd.read_file('yuaanshi_data/Task_Area_Project.shp')
if forest_gdf.crs is None:
    forest_gdf = forest_gdf.set_crs('EPSG:32649')
forest_gdf = forest_gdf.to_crs('EPSG:32649')

road_gdf = gpd.read_file('yuaanshi_data/road_network_line.shp')
if road_gdf.crs is None:
    road_gdf = road_gdf.set_crs('EPSG:32649')
road_gdf = road_gdf.to_crs('EPSG:32649')

road_union = unary_union(road_gdf.geometry.tolist())
fields_geom = unary_union(forest_gdf.geometry.tolist())

print(f"林斑数量: {len(forest_gdf)}")

x_min, y_min, x_max, y_max = fields_geom.bounds
print(f"区域范围: x=[{x_min:.0f}, {x_max:.0f}], y=[{y_min:.0f}, {y_max:.0f}]")

print("\n[1] 生成六边形网格 (R=500m)...")

h_spacing = math.sqrt(3) * R_PRIME
v_spacing = 1.5 * R_PRIME

N_x = int(math.ceil((x_max - x_min) / h_spacing)) + 2
N_y = int(math.ceil((y_max - y_min) / v_spacing)) + 2
print(f"网格数量: {N_x} x {N_y}")

grid_centers = []
for row in range(N_y):
    for col in range(N_x):
        x = col * h_spacing + x_min - h_spacing
        y = row * v_spacing + y_min - v_spacing
        if row % 2 == 1:
            x += h_spacing / 2
        if x_min <= x <= x_max and y_min <= y <= y_max:
            grid_centers.append((x, y))

print(f"有效六边形数量: {len(grid_centers)}")

print("\n[2] 检查每个六边形...")

all_hex = []
all_feasible = []
all_anchor = []
all_energy = []
all_roundtrip = []

for idx, center in enumerate(grid_centers):
    hex_poly = create_hexagon(center, R_PRIME)
    
    hex_intersection = hex_poly.intersection(fields_geom)
    if hex_intersection.is_empty or hex_intersection.area < 100:
        continue
    
    path_length = generate_snake_path(hex_intersection, 180, 50)
    
    centroid = hex_intersection.centroid
    nearest = nearest_points(centroid, road_union)
    anchor = nearest[1]
    anchor_dist = centroid.distance(anchor)
    
    one_way = anchor_dist + R_PRIME
    round_trip = 2 * one_way
    
    working_energy = calculate_energy(path_length, 100)
    travel_energy = round_trip * HORIZ_POWER / HORIZ_SPEED
    total_energy = working_energy + travel_energy
    
    feasible = (total_energy <= UAV_BATTERY)
    
    all_hex.append(hex_poly)
    all_feasible.append(feasible)
    all_anchor.append(anchor)
    all_energy.append(total_energy)
    all_roundtrip.append(round_trip)

print(f"有林斑覆盖的六边形: {len(all_hex)}")

can_fly = sum(1 for f in all_feasible if f)
cannot_fly = len(all_feasible) - can_fly
print(f"可行: {can_fly}, 不可行: {cannot_fly}")

print("\n[3] 保存结果...")

hex_gdf = gpd.GeoDataFrame({
    'geometry': all_hex,
    'feasible': all_feasible,
    'energy': all_energy,
    'roundtrip': all_roundtrip
}, crs=WORKING_CRS)

hex_gdf.to_file('output/hexagons.shp')
print("已保存: output/hexagons.shp")

anchor_gdf = gpd.GeoDataFrame({
    'geometry': all_anchor
}, crs=WORKING_CRS)
anchor_gdf.to_file('output/anchors.shp')
print("已保存: output/anchors.shp")

print("\n[4] 生成可视化...")

feasible_hex = [h for h, f in zip(all_hex, all_feasible) if f]
infeasible_hex = [h for h, f in zip(all_hex, all_feasible) if not f]

print(f"  可行(橙色): {len(feasible_hex)}")
print(f"  不可行(红色): {len(infeasible_hex)}")

m = forest_gdf.explore(color='green', style={'weight': 2, 'fillOpacity': 0.3}, name='林斑', tiles=None)

if infeasible_hex:
    gdf_infeasible = gpd.GeoDataFrame({'type': ['不可行']*len(infeasible_hex), 'geometry': infeasible_hex}, crs=WORKING_CRS)
    gdf_infeasible.explore(m=m, color='red', style={'weight': 1, 'fillOpacity': 0.6}, name='不可行')

if feasible_hex:
    gdf_feasible = gpd.GeoDataFrame({'type': ['可行']*len(feasible_hex), 'geometry': feasible_hex}, crs=WORKING_CRS)
    gdf_feasible.explore(m=m, color='orange', style={'weight': 1, 'fillOpacity': 0.6}, name='可行')

road_gdf.explore(m=m, color='black', style={'weight': 2}, name='道路')
gpd.GeoDataFrame(geometry=all_anchor, crs=WORKING_CRS).explore(m=m, color='blue', marker_kwds={'radius': 8}, name='锚点')

m.save('output/hex_grid.html')
print("已保存: output/hex_grid.html")

print(f"\n总结:")
print(f"  六边形边长: {R_PRIME}m")
print(f"  六边形数量: {len(all_hex)}")
print(f"  可行: {can_fly}")
print(f"  不可行: {cannot_fly}")
