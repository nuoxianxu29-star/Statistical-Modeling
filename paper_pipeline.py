"""
论文流程完整实现 - 带电池约束
1. 数据预处理与离散化
2. 基于K-means的粗划分
3. 基于遗传算法的航向角优化
4. 匹配最近起降点
5. 按电池续航划分飞行区块
"""

from shapely.geometry import Polygon, LineString, box
from shapely.affinity import rotate
from shapely.ops import unary_union
import math
import geopandas as gpd
import numpy as np
from sklearn.cluster import KMeans

print("=" * 80)
print("Step 1: 数据预处理与离散化 - 网格生成 (50m x 50m)")
print("=" * 80)

forest_gdf = gpd.read_file('yuaanshi_data/Task_Area_Project.shp')
if forest_gdf.crs is None:
    forest_gdf = forest_gdf.set_crs('EPSG:32649')
forest_gdf = forest_gdf.to_crs('EPSG:32649')

GRID_SIZE = 50

def create_grid(geom, grid_size=50):
    minx, miny, maxx, maxy = geom.bounds
    grids = []
    grid_id = 0
    
    x = minx
    while x < maxx:
        y = miny
        while y < maxy:
            grid_cell = box(x, y, x + grid_size, y + grid_size)
            intersection = grid_cell.intersection(geom)
            
            if not intersection.is_empty and intersection.area > 0:
                grids.append({
                    'grid_id': grid_id,
                    'geometry': intersection,
                    'area': intersection.area,
                    'centroid_x': intersection.centroid.x,
                    'centroid_y': intersection.centroid.y
                })
                grid_id += 1
            y += grid_size
        x += grid_size
    return grids

all_grids = []
for idx, row in forest_gdf.iterrows():
    geom = row['geometry']
    patch_id = idx + 1
    grids = create_grid(geom, GRID_SIZE)
    for g in grids:
        g['patch_id'] = patch_id
        all_grids.append(g)

print(f"Total grid cells: {len(all_grids)}")

grid_coords = np.array([[g['centroid_x'], g['centroid_y']] for g in all_grids])

print("\n" + "=" * 80)
print("Step 2: 基于K-means的粗划分")
print("=" * 80)

N_CLUSTERS = 3

kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(grid_coords)

for i in range(N_CLUSTERS):
    count = np.sum(cluster_labels == i)
    print(f"Cluster {i+1}: {count} grid cells")

cluster_centers = kmeans.cluster_centers_

for g, label in zip(all_grids, cluster_labels):
    g['cluster_id'] = label

print("\n" + "=" * 80)
print("Step 3: 航向角优化 (暴力搜索)")
print("=" * 80)

def snake_path(geom, angle, swath_width):
    rotated_geom = rotate(geom, -angle, origin='centroid')
    rotated_minx, rotated_miny, rotated_maxx, rotated_maxy = rotated_geom.bounds
    
    num_lines = int(math.ceil((rotated_maxy - rotated_miny) / swath_width)) + 1
    
    lines = []
    for i in range(num_lines):
        y = rotated_miny + i * swath_width
        line = LineString([(rotated_minx, y), (rotated_maxx, y)])
        clipped = line.intersection(rotated_geom)
        if not clipped.is_empty:
            if clipped.geom_type == 'LineString':
                lines.append(clipped)
            elif clipped.geom_type == 'MultiLineString':
                for part in clipped.geoms:
                    lines.append(part)
    
    if not lines:
        return 0, 0
    
    lines_sorted = sorted(lines, key=lambda l: l.bounds[1])
    
    path_points = []
    for i, line in enumerate(lines_sorted):
        if i % 2 == 0:
            path_points.extend(list(line.coords))
        else:
            path_points.extend(list(line.coords)[::-1])
    
    path = LineString(path_points)
    path_length = path.length
    num_turns = len(lines) - 1
    
    return path_length, num_turns

def get_cluster_geometry(cluster_id):
    cluster_grids = [g for g in all_grids if g['cluster_id'] == cluster_id]
    if not cluster_grids:
        return None
    geometries = [g['geometry'] for g in cluster_grids]
    return unary_union(geometries)

SWATH_WIDTH = 10
ANGLES = [0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180]

cluster_results = []
for cluster_id in range(N_CLUSTERS):
    cluster_geom = get_cluster_geometry(cluster_id)
    if cluster_geom is None:
        continue
    
    best_angle = 0
    best_length = float('inf')
    best_turns = 0
    
    for angle in ANGLES:
        length, turns = snake_path(cluster_geom, angle, SWATH_WIDTH)
        if length < best_length:
            best_length = length
            best_angle = angle
            best_turns = turns
    
    cluster_results.append({
        'cluster_id': cluster_id,
        'cluster_label': cluster_id + 1,
        'best_angle': best_angle,
        'path_length': best_length,
        'turns': best_turns,
        'centroid_x': cluster_centers[cluster_id][0],
        'centroid_y': cluster_centers[cluster_id][1]
    })
    
    print(f"Cluster {cluster_id+1}: Best Angle = {best_angle}°, Path = {best_length:.1f}m, Turns = {best_turns}")

print("\n" + "=" * 80)
print("Step 4: 匹配最近起降点")
print("=" * 80)

takeoff_gdf = gpd.read_file('yuaanshi_data/takeoff_points.geojson')
if takeoff_gdf.crs is None:
    takeoff_gdf = takeoff_gdf.set_crs('EPSG:4326')
takeoff_gdf = takeoff_gdf.to_crs('EPSG:32649')

takeoff_coords = np.array([[p.x, p.y] for p in takeoff_gdf.geometry])

for result in cluster_results:
    cx, cy = result['centroid_x'], result['centroid_y']
    distances = np.sqrt((takeoff_coords[:, 0] - cx)**2 + (takeoff_coords[:, 1] - cy)**2)
    nearest_idx = np.argmin(distances)
    result['nearest_takeoff_idx'] = nearest_idx
    result['nearest_takeoff_dist'] = distances[nearest_idx]
    result['nearest_takeoff_x'] = takeoff_coords[nearest_idx][0]
    result['nearest_takeoff_y'] = takeoff_coords[nearest_idx][1]
    
    print(f"Cluster {result['cluster_label']}: Nearest takeoff at ({takeoff_coords[nearest_idx][0]:.1f}, {takeoff_coords[nearest_idx][1]:.1f}), Dist = {distances[nearest_idx]:.1f}m")

print("\n" + "=" * 80)
print("Step 5: 按电池续航划分飞行区块 (单无人机)")
print("=" * 80)

MAX_FLIGHT_DISTANCE = 19872
FLIGHT_SPEED = 15
HOVER_TIME = 1
BATTERY_CHANGE_TIME = 300

print(f"\nConstraints:")
print(f"  Max Flight Distance: {MAX_FLIGHT_DISTANCE}m ({MAX_FLIGHT_DISTANCE/1000:.2f} km)")
print(f"  Flight Speed: {FLIGHT_SPEED} m/s")
print(f"  Hover Time: {HOVER_TIME} s/grid")
print(f"  Battery Change Time: {BATTERY_CHANGE_TIME} s")

def split_cluster_by_endurance(cluster_id, max_distance):
    cluster_grids = [g for g in all_grids if g['cluster_id'] == cluster_id]
    if not cluster_grids:
        return []
    
    coords = np.array([[g['centroid_x'], g['centroid_y']] for g in cluster_grids])
    
    sorted_indices = np.argsort(coords[:, 0])
    
    blocks = []
    current_block = []
    current_distance = 0
    
    for i, idx in enumerate(sorted_indices):
        g = cluster_grids[idx]
        
        if i == 0:
            current_distance = 0
        else:
            prev_idx = sorted_indices[i-1]
            dist = np.sqrt((coords[idx][0] - coords[prev_idx][0])**2 + 
                          (coords[idx][1] - coords[prev_idx][1])**2)
            current_distance += dist
        
        if current_distance > max_distance and len(current_block) > 0:
            blocks.append(current_block)
            current_block = [g]
            current_distance = 0
        else:
            current_block.append(g)
    
    if current_block:
        blocks.append(current_block)
    
    return blocks

all_blocks = []
block_id = 0

for result in cluster_results:
    cluster_id = result['cluster_id']
    cluster_label = result['cluster_label']
    
    print(f"\nCluster {cluster_label} (id={cluster_id}):")
    
    cluster_grids = [g for g in all_grids if g['cluster_id'] == cluster_id]
    print(f"  Grids in this cluster: {len(cluster_grids)}")
    
    blocks = split_cluster_by_endurance(cluster_id, MAX_FLIGHT_DISTANCE)
    print(f"  Flight blocks: {len(blocks)}")
    
    for i, block in enumerate(blocks):
        block_geom = unary_union([g['geometry'] for g in block])
        
        best_angle = 0
        best_length = float('inf')
        best_turns = 0
        
        for angle in ANGLES:
            length, turns = snake_path(block_geom, angle, SWATH_WIDTH)
            if length < best_length:
                best_length = length
                best_angle = angle
                best_turns = turns
        
        flight_time = best_length / FLIGHT_SPEED
        hover_time = len(block) * HOVER_TIME
        total_time = flight_time + hover_time + BATTERY_CHANGE_TIME
        
        all_blocks.append({
            'block_id': block_id + 1,
            'cluster_id': cluster_id,
            'cluster_label': cluster_label,
            'block_index': i + 1,
            'num_grids': len(block),
            'path_length': best_length,
            'turns': best_turns,
            'best_angle': best_angle,
            'flight_time_sec': flight_time,
            'flight_time_min': flight_time / 60,
            'total_time_min': total_time / 60,
            'geometry': block_geom
        })
        
        print(f"    Block {i+1}: {len(block)} grids, {best_length:.1f}m, {best_turns} turns, {flight_time/60:.1f}min flight, {total_time/60:.1f}min total")
        
        block_id += 1

print("\n" + "=" * 80)
print("Summary")
print("=" * 80)

total_blocks = len(all_blocks)
total_distance = sum(b['path_length'] for b in all_blocks)
total_turns = sum(b['turns'] for b in all_blocks)
total_grids = sum(b['num_grids'] for b in all_blocks)
total_flight_time = sum(b['flight_time_min'] for b in all_blocks)

print(f"\nTotal Flight Blocks: {total_blocks}")
print(f"Total Grids: {total_grids}")
print(f"Total Flight Distance: {total_distance:.1f}m ({total_distance/1000:.2f} km)")
print(f"Total Turns: {total_turns}")
print(f"Total Flight Time: {total_flight_time:.1f} min ({total_flight_time/60:.2f} hours)")

print("\n" + "=" * 80)
print("Block Details")
print("=" * 80)
print(f"{'Block':<8} {'Cluster':<10} {'Grids':<8} {'Path(m)':<12} {'Angle':<8} {'Flight(min)':<12} {'Total(min)':<12}")
print("-" * 80)
for b in all_blocks:
    print(f"{b['block_id']:<8} {b['cluster_label']:<10} {b['num_grids']:<8} {b['path_length']:<12.1f} {b['best_angle']}deg{'':<4} {b['flight_time_min']:<12.1f} {b['total_time_min']:<12.1f}")

with open('c:/Users/Lenovo/Desktop/统计建模/output/multi_block_results.txt', 'w', encoding='utf-8') as f:
    f.write("=" * 80 + "\n")
    f.write("Multi-Block Flight Planning Results\n")
    f.write("=" * 80 + "\n\n")
    
    f.write(f"Constraints:\n")
    f.write(f"  Max Flight Distance: {MAX_FLIGHT_DISTANCE}m ({MAX_FLIGHT_DISTANCE/1000:.2f} km)\n")
    f.write(f"  Flight Speed: {FLIGHT_SPEED} m/s\n")
    f.write(f"  Hover Time: {HOVER_TIME} s/grid\n")
    f.write(f"  Battery Change Time: {BATTERY_CHANGE_TIME} s\n\n")
    
    f.write(f"Total Flight Blocks: {total_blocks}\n")
    f.write(f"Total Grids: {total_grids}\n")
    f.write(f"Total Flight Distance: {total_distance:.1f}m ({total_distance/1000:.2f} km)\n")
    f.write(f"Total Turns: {total_turns}\n")
    f.write(f"Total Flight Time: {total_flight_time:.1f} min ({total_flight_time/60:.2f} hours)\n\n")
    
    f.write("Block Details:\n")
    f.write("-" * 80 + "\n")
    f.write(f"{'Block':<8} {'Cluster':<10} {'Grids':<8} {'Path(m)':<12} {'Angle':<8} {'Flight(min)':<12} {'Total(min)':<12}\n")
    f.write("-" * 80 + "\n")
    for b in all_blocks:
        f.write(f"{b['block_id']:<8} {b['cluster_label']:<10} {b['num_grids']:<8} {b['path_length']:<12.1f} {b['best_angle']}deg{'':<4} {b['flight_time_min']:<12.1f} {b['total_time_min']:<12.1f}\n")

print("\nResults saved to output/multi_block_results.txt")

block_gdf = gpd.GeoDataFrame([{
    'block_id': b['block_id'],
    'cluster_id': b['cluster_label'],
    'num_grids': b['num_grids'],
    'path_length': b['path_length'],
    'turns': b['turns'],
    'best_angle': b['best_angle'],
    'flight_min': b['flight_time_min'],
    'total_min': b['total_time_min'],
    'geometry': b['geometry']
} for b in all_blocks], crs='EPSG:32649')
block_gdf.to_file('output/flight_blocks.shp')

print("Flight blocks saved to output/flight_blocks.shp")
print("\nDone!")
