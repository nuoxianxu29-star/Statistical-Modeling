import geopandas as gpd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from shapely.geometry import Point, Polygon
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.dpi'] = 300
plt.style.use('seaborn-v0_8-whitegrid')

# ================= 1. Parameters =================
print("=" * 60)
print("Vehicle-Drone Cooperative Route Planning - Detailed Plan")
print("=" * 60)

TRUCK_SPEED_KMH = 30.0
TRUCK_MAX_HOURS = 8.0
DRONES_PER_TRUCK = 3

DRONE_SPEED_MS = 10.0
DRONE_MAX_TIME_MIN = 25.0
SWAP_TIME_MIN = 3.0
DOWNLOAD_TIME_MIN = 2.0
SWATH_WIDTH = 40.0
MAX_FLIGHT_DIST = DRONE_SPEED_MS * DRONE_MAX_TIME_MIN * 60

# ================= 2. Data Loading =================
print("\n[Step 1] Loading data...")

forest_gdf = gpd.read_file('yuaanshi_data/Task_Area_Project.shp')
takeoff_gdf = gpd.read_file('yuaanshi_data/takeoff_points.geojson')
road_gdf = gpd.read_file('yuaanshi_data/road_network_line.shp')

print(f"  Loaded: {len(forest_gdf)} forest patches, {len(takeoff_gdf)} takeoff points, {len(road_gdf)} road segments")

# Set CRS if not defined (assuming UTM Zone 49N)
if forest_gdf.crs is None:
    forest_gdf = forest_gdf.set_crs('EPSG:32649')
if takeoff_gdf.crs is None:
    takeoff_gdf = takeoff_gdf.set_crs('EPSG:32649')
if road_gdf.crs is None:
    road_gdf = road_gdf.set_crs('EPSG:32649')

# ========== 起降点压缩 (K-Means) ==========
print(f"  Original takeoff points: {len(takeoff_gdf)}")

TAKEOFF_KMEANS_K = 50
print(f"  Compressing takeoff points using K-Means (k={TAKEOFF_KMEANS_K})...")

takeoff_coords = np.array([(p.x, p.y) for p in takeoff_gdf.geometry])
kmeans_takeoff = KMeans(n_clusters=TAKEOFF_KMEANS_K, random_state=42, n_init=10)
takeoff_clusters = kmeans_takeoff.fit_predict(takeoff_coords)
takeoff_centers = kmeans_takeoff.cluster_centers_

compressed_takeoff = []
for i, center in enumerate(takeoff_centers):
    compressed_takeoff.append({
        'cluster_id': i,
        'x': center[0],
        'y': center[1]
    })
compressed_takeoff_df = pd.DataFrame(compressed_takeoff)
print(f"  Compressed to: {len(compressed_takeoff_df)} representative points")

compressed_takeoff_df.to_csv('compressed_takeoff_points.csv', index=False)
print(f"  Saved: compressed_takeoff_points.csv")

kml_takeoff = '''<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
<Folder>
  <name>Compressed Takeoff Points (50)</name>
'''
for idx, row in compressed_takeoff_df.iterrows():
    point = Point(row['x'], row['y'])
    point_wgs84 = gpd.GeoSeries([point], crs='EPSG:32649').to_crs('EPSG:4326')[0]
    kml_takeoff += f'''  <Placemark>
    <name>Point_{idx}</name>
    <Point>
      <coordinates>{point_wgs84.x:.6f},{point_wgs84.y:.6f},0</coordinates>
    </Point>
  </Placemark>
'''
kml_takeoff += '</Folder>\n</kml>'
with open('compressed_takeoff_points.kml', 'w', encoding='utf-8') as f:
    f.write(kml_takeoff)
print(f"  Saved: compressed_takeoff_points.kml")
# ==========================================

# Convert to WGS84 for KML export
forest_gdf_wgs84 = forest_gdf.to_crs('EPSG:4326')
takeoff_gdf_wgs84 = takeoff_gdf.to_crs('EPSG:4326')

forest_gdf['centroid'] = forest_gdf.geometry.centroid
forest_gdf['area'] = forest_gdf.geometry.area
forest_gdf['x'] = forest_gdf['centroid'].x
forest_gdf['y'] = forest_gdf['centroid'].y
forest_gdf['scan_time_min'] = (forest_gdf['area'] / SWATH_WIDTH / DRONE_SPEED_MS / 60) * 1.2

total_scan_time = forest_gdf['scan_time_min'].sum()
total_area = forest_gdf['area'].sum()
print(f"  Total forest: {total_area/10000:.2f} ha, {len(forest_gdf)} patches")
print(f"  Total scan time: {total_scan_time:.1f} min")

# ================= 3. Find Base Station =================
print("\n[Step 2] Finding optimal base station...")

forest_centroid = Point(forest_gdf['x'].mean(), forest_gdf['y'].mean())
compressed_takeoff_df['dist_to_center'] = np.sqrt(
    (compressed_takeoff_df['x'] - forest_centroid.x)**2 + 
    (compressed_takeoff_df['y'] - forest_centroid.y)**2
)
best_base = compressed_takeoff_df.loc[compressed_takeoff_df['dist_to_center'].idxmin()]
base_pos = np.array([best_base['x'], best_base['y']])
print(f"  Base: ({base_pos[0]:.0f}, {base_pos[1]:.0f})")

# ================= 4. Clustering =================
n_clusters = 3
print(f"\n[Step 3] Clustering (k={n_clusters})...")

coords = forest_gdf[['x', 'y']].values
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
forest_gdf['cluster_id'] = kmeans.fit_predict(coords)
cluster_centers = kmeans.cluster_centers_

# Select representative forest patch for each cluster (closest to cluster center)
print("\n[Step 3b] Selecting representative forest patch for each cluster...")
representative_patches = []
for cid in range(n_clusters):
    cluster_data = forest_gdf[forest_gdf['cluster_id'] == cid]
    cx, cy = cluster_centers[cid]
    
    cluster_data = cluster_data.copy()
    cluster_data['dist_to_center'] = np.sqrt((cluster_data['x'] - cx)**2 + (cluster_data['y'] - cy)**2)
    rep_patch = cluster_data.loc[cluster_data['dist_to_center'].idxmin()]
    representative_patches.append(rep_patch)
    print(f"  Cluster {cid+1}: Patch {rep_patch.name} (area={rep_patch['area']/10000:.2f} ha)")

print(f"  Selected {len(representative_patches)} representative patches for detailed study")

# Analyze cluster features
print("\n[Cluster Feature Analysis]")
print("=" * 60)
for cid in range(n_clusters):
    cluster_data = forest_gdf[forest_gdf['cluster_id'] == cid]
    
    total_area = cluster_data['area'].sum() / 10000
    avg_area = cluster_data['area'].mean() / 10000
    num_patches = len(cluster_data)
    avg_x = cluster_data['x'].mean()
    avg_y = cluster_data['y'].mean()
    
    compactness = (cluster_data['geometry'].length ** 2) / cluster_data['area']
    avg_compactness = compactness.mean()
    
    cx, cy = cluster_centers[cid]
    
    print(f"\n【Cluster {cid+1}】")
    print(f"  林斑数量: {num_patches}")
    print(f"  总面积: {total_area:.2f} ha")
    print(f"  平均面积: {avg_area:.2f} ha")
    print(f"  位置: ({avg_x:.0f}, {avg_y:.0f})")
    print(f"  紧凑度: {avg_compactness:.2f}")
    
    if avg_compactness < 15:
        feature = "形状较规则"
    elif avg_compactness < 20:
        feature = "形状较复杂"
    else:
        feature = "形状复杂"
    
    if total_area > 200:
        size_feature = "大面积区域"
    elif total_area > 100:
        size_feature = "中等面积"
    else:
        size_feature = "小面积区域"
    
    print(f"  特点: {size_feature}, {feature}")
print("=" * 60)

# Generate visualization for each representative patch
print("\n[Step 3c] Generating visualization for representative patches...")
for cid in range(n_clusters):
    rep_patch = representative_patches[cid]
    patch_geom = rep_patch['geometry']
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    
    minx, miny, maxx, maxy = patch_geom.bounds
    margin = 100
    ax.set_xlim(minx - margin, maxx + margin)
    ax.set_ylim(miny - margin, maxy + margin)
    
    x, y = patch_geom.exterior.xy
    ax.fill(x, y, alpha=0.4, color='#2C7BB6', edgecolor='black', linewidth=1.5)
    
    cx = rep_patch['x']
    cy = rep_patch['y']
    ax.scatter(cx, cy, c='#D7191C', s=150, marker='*', edgecolors='black', linewidths=0.5, zorder=5)
    
    ax.set_xlabel('Easting (m)', fontweight='bold')
    ax.set_ylabel('Northing (m)', fontweight='bold')
    ax.set_title(f'Cluster {cid+1} Representative Patch (ID: {rep_patch.name})\nArea: {rep_patch["area"]/10000:.2f} ha', fontweight='bold')
    ax.set_aspect('equal')
    
    x_range = maxx - minx
    tick_spacing = x_range / 5
    ax.set_xticks(np.arange(minx, maxx, tick_spacing))
    ax.set_yticks(np.arange(miny, maxy, tick_spacing))
    ax.tick_params(axis='both', labelsize=8)
    
    arrow_x = minx + (maxx - minx) * 0.08
    arrow_y = miny + (maxy - miny) * 0.08
    ax.annotate('N', xy=(arrow_x, arrow_y + (maxy-miny)*0.08), fontsize=12, fontweight='bold', ha='center')
    ax.annotate('', xy=(arrow_x, arrow_y + (maxy-miny)*0.06), xytext=(arrow_x, arrow_y),
                arrowprops=dict(arrowstyle='->', lw=1.5, color='black'))
    
    scale_length = (maxx - minx) * 0.15
    scale_x = minx + (maxx - minx) * 0.05
    scale_y = miny + (maxy - miny) * 0.05
    ax.plot([scale_x, scale_x + scale_length], [scale_y, scale_y], 'k-', lw=2)
    ax.plot([scale_x, scale_x], [scale_y - (maxy-miny)*0.01, scale_y + (maxy-miny)*0.01], 'k-', lw=2)
    ax.plot([scale_x + scale_length, scale_x + scale_length], [scale_y - (maxy-miny)*0.01, scale_y + (maxy-miny)*0.01], 'k-', lw=2)
    scale_text = f'{scale_length:.0f}m'
    ax.text(scale_x + scale_length/2, scale_y - (maxy-miny)*0.025, scale_text, ha='center', fontsize=8)
    
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(f'representative_patch_{cid+1}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: representative_patch_{cid+1}.png")

print(f"  Generated {len(representative_patches)} visualization files")

# Calculate truck positions for visualization (temporary, before main optimization)
cluster_truck_pos_viz = {}
for cid in range(n_clusters):
    rep_patch = representative_patches[cid]
    patch_geom = rep_patch['geometry']
    cx, cy = rep_patch['x'], rep_patch['y']
    
    search_box = patch_geom.buffer(2000)
    nearby_takeoff = takeoff_gdf[takeoff_gdf.geometry.intersects(search_box)]
    
    if len(nearby_takeoff) > 0:
        takeoff_coords = np.array([(p.x, p.y) for p in nearby_takeoff.geometry])
        kmeans_tmp = KMeans(n_clusters=min(10, len(nearby_takeoff)), random_state=42, n_init=10)
        kmeans_tmp.fit(takeoff_coords)
        centers = kmeans_tmp.cluster_centers_
        distances = np.sqrt((centers[:, 0] - cx)**2 + (centers[:, 1] - cy)**2)
        best_idx = np.argmin(distances)
        cluster_truck_pos_viz[cid] = centers[best_idx]
    else:
        cluster_truck_pos_viz[cid] = np.array([cx, cy])

# Generate detailed visualization with nearby takeoff points and roads
print("\n[Step 3d] Generating detailed visualization with nearby takeoff points and roads...")

from shapely.geometry import box

for cid in range(n_clusters):
    rep_patch = representative_patches[cid]
    patch_geom = rep_patch['geometry']
    
    minx, miny, maxx, maxy = patch_geom.bounds
    buffer_dist = 2000
    patch_buffer = patch_geom.buffer(buffer_dist)
    search_box = box(minx - buffer_dist, miny - buffer_dist, maxx + buffer_dist, maxy + buffer_dist)
    
    nearby_takeoff = takeoff_gdf[takeoff_gdf.geometry.intersects(search_box)]
    nearby_roads = road_gdf[road_gdf.geometry.intersects(search_box)]
    
    N_TAKEOFF_VIZ = 400
    if len(nearby_takeoff) > N_TAKEOFF_VIZ:
        takeoff_coords = np.array([(p.x, p.y) for p in nearby_takeoff.geometry])
        kmeans_nearby = KMeans(n_clusters=N_TAKEOFF_VIZ, random_state=42, n_init=10)
        kmeans_nearby.fit(takeoff_coords)
        selected_takeoffs = kmeans_nearby.cluster_centers_
    else:
        selected_takeoffs = np.array([(p.x, p.y) for p in nearby_takeoff.geometry])
    
    print(f"  Cluster {cid+1}: Found {len(nearby_takeoff)} takeoff points, {len(nearby_roads)} road segments, selected {len(selected_takeoffs)} for visualization")
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    
    margin = 500
    ax.set_xlim(minx - margin, maxx + margin)
    ax.set_ylim(miny - margin, maxy + margin)
    
    nearby_roads.plot(ax=ax, color='#7B7B7B', linewidth=2, alpha=0.6, label='Road Network')
    
    x, y = patch_geom.exterior.xy
    ax.fill(x, y, alpha=0.5, color='#2C7BB6', edgecolor='black', linewidth=2, label='Forest Patch')
    
    cx, cy = rep_patch['x'], rep_patch['y']
    ax.scatter(cx, cy, c='#D7191C', s=200, marker='*', edgecolors='black', linewidths=0.5, label='Forest Patch Centroid', zorder=6)
    
    truck_pos = cluster_truck_pos_viz[cid]
    ax.scatter(truck_pos[0], truck_pos[1], c='#Fdae61', s=200, marker='s', edgecolors='black', linewidths=1, label='Truck/Landing Point', zorder=7)
    
    ax.scatter(selected_takeoffs[:, 0], selected_takeoffs[:, 1], 
               c='#E31A1C', s=40, alpha=0.8, marker='^', edgecolors='black', linewidths=0.3, label=f'Takeoff Points ({len(selected_takeoffs)})')
    
    ax.set_xlabel('Easting (m)', fontweight='bold')
    ax.set_ylabel('Northing (m)', fontweight='bold')
    ax.set_title(f'Cluster {cid+1}: Representative Patch (ID: {rep_patch.name})\nArea: {rep_patch["area"]/10000:.2f} ha | {len(selected_takeoffs)} Takeoff Points', fontweight='bold')
    ax.legend(loc='upper left', framealpha=0.9, fontsize=9)
    ax.set_aspect('equal')
    
    x_range = maxx - minx
    tick_spacing = x_range / 5
    ax.set_xticks(np.arange(minx, maxx, tick_spacing))
    ax.set_yticks(np.arange(miny, maxy, tick_spacing))
    ax.tick_params(axis='both', labelsize=8)
    
    from matplotlib.patches import FancyArrowPatch
    arrow_x = minx + (maxx - minx) * 0.08
    arrow_y = miny + (maxy - miny) * 0.08
    ax.annotate('N', xy=(arrow_x, arrow_y + (maxy-miny)*0.08), fontsize=12, fontweight='bold', ha='center')
    ax.annotate('', xy=(arrow_x, arrow_y + (maxy-miny)*0.06), xytext=(arrow_x, arrow_y),
                arrowprops=dict(arrowstyle='->', lw=1.5, color='black'))
    
    scale_length = (maxx - minx) * 0.15
    scale_x = minx + (maxx - minx) * 0.05
    scale_y = miny + (maxy - miny) * 0.05
    ax.plot([scale_x, scale_x + scale_length], [scale_y, scale_y], 'k-', lw=2)
    ax.plot([scale_x, scale_x], [scale_y - (maxy-miny)*0.01, scale_y + (maxy-miny)*0.01], 'k-', lw=2)
    ax.plot([scale_x + scale_length, scale_x + scale_length], [scale_y - (maxy-miny)*0.01, scale_y + (maxy-miny)*0.01], 'k-', lw=2)
    scale_text = f'{scale_length:.0f}m'
    ax.text(scale_x + scale_length/2, scale_y - (maxy-miny)*0.025, scale_text, ha='center', fontsize=8)
    
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(f'detailed_patch_{cid+1}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: detailed_patch_{cid+1}.png")

print(f"  Generated {n_clusters} detailed visualization files")

# ================= 5. Calculate distances and check reachability =================
print("\n[Step 4] Checking reachability...")

# Calculate distance to base for initial analysis
forest_gdf['dist_to_base'] = np.sqrt(
    (forest_gdf['x'] - base_pos[0])**2 + 
    (forest_gdf['y'] - base_pos[1])**2
)

# ================= 6. Optimize truck positions for each cluster =================
print("\n[Step 5] Optimizing truck positions...")

cluster_truck_pos = {}
for cid in range(n_clusters):
    cluster_data = forest_gdf[forest_gdf['cluster_id'] == cid]
    
    cx = cluster_data['x'].mean()
    cy = cluster_data['y'].mean()
    cluster_center = Point(cx, cy)
    
    compressed_takeoff_df['dist_to_cluster'] = np.sqrt(
        (compressed_takeoff_df['x'] - cx)**2 + 
        (compressed_takeoff_df['y'] - cy)**2
    )
    best_pos = compressed_takeoff_df.loc[compressed_takeoff_df['dist_to_cluster'].idxmin()]
    truck_pos = np.array([best_pos['x'], best_pos['y']])
    cluster_truck_pos[cid] = truck_pos
    
    print(f"  Region {cid+1} truck position: ({truck_pos[0]:.0f}, {truck_pos[1]:.0f})")

# Recalculate reachability based on OPTIMIZED truck positions
print("\n[Step 5b] Recalculating reachability with optimized truck positions...")

for cid in range(n_clusters):
    mask = forest_gdf['cluster_id'] == cid
    truck_pos = cluster_truck_pos[cid]
    
    forest_gdf.loc[mask, 'dist_to_truck'] = np.sqrt(
        (forest_gdf.loc[mask, 'x'] - truck_pos[0])**2 + 
        (forest_gdf.loc[mask, 'y'] - truck_pos[1])**2
    )

forest_gdf['dist_to_truck'] = forest_gdf['dist_to_truck'].fillna(forest_gdf['dist_to_base'])

forest_gdf['flight_time_to'] = forest_gdf['dist_to_truck'] / DRONE_SPEED_MS / 60
forest_gdf['flight_time_round'] = forest_gdf['flight_time_to'] * 2
forest_gdf['total_time_needed'] = forest_gdf['flight_time_round'] + forest_gdf['scan_time_min']
forest_gdf['is_reachable'] = forest_gdf['total_time_needed'] <= DRONE_MAX_TIME_MIN

reachable_count = forest_gdf['is_reachable'].sum()
unreachable_count = len(forest_gdf) - reachable_count
print(f"  Reachable (with truck optimization): {reachable_count} patches")
print(f"  NOT reachable: {unreachable_count} patches")

# Find unreachable patches
if unreachable_count > 0:
    print("\n  WARNING: Unreachable patches:")
    unreachable = forest_gdf[~forest_gdf['is_reachable']]
    for idx, row in unreachable.iterrows():
        print(f"    Patch {idx}: dist={row['dist_to_truck']:.0f}m, time={row['total_time_needed']:.1f}min > 25min")

# ================= 7. Generate detailed task schedule =================
print("\n[Step 6] Generating task schedule...")

schedule = []
current_time = 8 * 60  # Start at 08:00

for cid in range(n_clusters):
    cluster_data = forest_gdf[forest_gdf['cluster_id'] == cid].copy()
    truck_pos = cluster_truck_pos[cid]
    
    cluster_time = 0
    for idx, row in cluster_data.iterrows():
        flight_to = row['dist_to_base'] / DRONE_SPEED_MS / 60
        flight_back = flight_to
        scan_time = row['scan_time_min']
        
        task = {
            'region': cid + 1,
            'patch_id': idx,
            'time_fly_to': flight_to,
            'scan_time': scan_time,
            'time_fly_back': flight_back,
            'total_time': flight_to + scan_time + flight_back,
            'area': row['area']
        }
        schedule.append(task)

# ================= 8. Data volume estimation =================
print("\n[Step 7] Data volume estimation...")

DATA_PER_SQ_M = 0.001  # GB per square meter
total_data_gb = total_area * DATA_PER_SQ_M / 1024
print(f"  Estimated data: {total_data_gb:.2f} GB")

# ================= 9. Visualization =================
print("\n[Step 8] Generating visualization...")

# Left: Map with optimized truck positions
fig1, ax1 = plt.subplots(1, 1, figsize=(12, 10))
forest_gdf.boundary.plot(ax=ax1, color='gray', linewidth=0.5, alpha=0.5)

ax1.scatter(compressed_takeoff_df['x'], compressed_takeoff_df['y'], 
            c='blue', s=20, alpha=0.5, label=f'50 Compressed Takeoff Points')

colors = plt.cm.Set1(np.linspace(0, 1, n_clusters))

for cid in range(n_clusters):
    cluster_data = forest_gdf[forest_gdf['cluster_id'] == cid]
    color = colors[cid]
    
    for idx, row in cluster_data.iterrows():
        patch_geom = row['geometry']
        minx, miny, maxx, maxy = patch_geom.bounds
    
    bounds = cluster_data.total_bounds
    rect = plt.Rectangle((bounds[0], bounds[1]), bounds[2]-bounds[0], bounds[3]-bounds[1],
                         linewidth=1.5, edgecolor=color, facecolor='none', linestyle='--', alpha=0.5)
    ax1.add_patch(rect)

truck_x = [cluster_truck_pos[i][0] for i in range(n_clusters)]
truck_y = [cluster_truck_pos[i][1] for i in range(n_clusters)]
ax1.scatter(truck_x, truck_y, color='black', marker='s', s=100, zorder=5, label='Truck Stop')
ax1.scatter(base_pos[0], base_pos[1], color='red', marker='*', s=300, zorder=6, label='Base')

ax1.set_xlabel('X (meters)')
ax1.set_ylabel('Y (meters)')
ax1.set_title('Optimized Truck Positions & Flight Paths')
ax1.legend(loc='upper right')
ax1.set_aspect('equal')
plt.tight_layout()
plt.savefig('truck_positions_map.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: truck_positions_map.png")

# Right: Reachability analysis
fig2, ax2 = plt.subplots(1, 1, figsize=(12, 10))
reachable = forest_gdf[forest_gdf['is_reachable']]
unreachable = forest_gdf[~forest_gdf['is_reachable']]

ax2.scatter(reachable['x'], reachable['y'], c='green', s=50, label=f'Reachable ({len(reachable)})')
ax2.scatter(unreachable['x'], unreachable['y'], c='red', s=50, marker='x', label=f'NOT Reachable ({len(unreachable)})')
ax2.scatter(base_pos[0], base_pos[1], color='red', marker='*', s=300, zorder=6, label='Base')

ax2.set_xlabel('X (meters)')
ax2.set_ylabel('Y (meters)')
ax2.set_title('Reachability Analysis')
ax2.legend(loc='upper right')
ax2.set_aspect('equal')
plt.tight_layout()
plt.savefig('reachability_map.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Saved: reachability_map.png")

# ================= 10. Edge Unreachable Analysis =================
print("\n[Step 9] Analyzing edge unreachable patches...")

edge_threshold = DRONE_MAX_TIME_MIN - 5
forest_gdf['is_edge_unreachable'] = forest_gdf['total_time_needed'] > edge_threshold

edge_unreachable = forest_gdf[forest_gdf['is_edge_unreachable']]
regular_unreachable = forest_gdf[~forest_gdf['is_reachable'] & ~forest_gdf['is_edge_unreachable']]

print(f"  Edge unreachable (< 20min remaining): {len(edge_unreachable)} patches")
print(f"  Regular unreachable: {len(regular_unreachable)} patches")

# ================= 11. Truck Route Planning =================
print("\n[Step 10] Planning truck routes...")

truck_route = []
current_pos = base_pos.copy()
truck_route.append(('Start', base_pos[0], base_pos[1], 0))

for cid in range(n_clusters):
    target_pos = cluster_truck_pos[cid]
    dist = np.sqrt((target_pos[0] - current_pos[0])**2 + (target_pos[1] - current_pos[1])**2)
    travel_time = dist / (TRUCK_SPEED_KMH * 1000 / 60)
    truck_route.append((f'Region {cid+1}', target_pos[0], target_pos[1], travel_time))
    current_pos = target_pos.copy()

print("  Truck route:")
for i, (name, x, y, t) in enumerate(truck_route):
    if i == 0:
        print(f"    {t} min: {name} at ({x:.0f}, {y:.0f})")
    else:
        print(f"    +{t:.1f} min: Move to {name} at ({x:.0f}, {y:.0f})")

# ================= 12. Generate Flight Waypoints (Bow-tie pattern) =================
# Skipped - waiting for drone flight route data
print("\n[Step 11] Generating flight waypoints...")
print("  (Skipped - waiting for drone flight route data)")


# ================= 13. Generate Human-Readable Instructions =================
print("\n[Step 12] Generating human-readable instructions...")

instructions = []
instructions.append("=" * 70)
instructions.append("              每日作业时间表 (简明版)")
instructions.append("              给飞手和司机看的！")
instructions.append("=" * 70)
instructions.append("")
instructions.append(f"📅 日期: 2026-04-17")
instructions.append(f"📍 总任务: {len(forest_gdf)} 个林斑, {total_area/10000:.1f} 公顷")
instructions.append(f"💾 预计数据量: {total_data_gb:.1f} GB")
instructions.append("")

instructions.append("=" * 70)
instructions.append("【司机时间表】")
instructions.append("=" * 70)

truck_depart_time = 8 * 60
instructions.append(f"08:00  基地出发 → 前往区域1")
current_time = truck_depart_time
for i, (name, x, y, t) in enumerate(truck_route[1:], 1):
    current_time += t
    hour = int(current_time // 60)
    minute = int(current_time % 60)
    instructions.append(f"{hour:02d}:{minute:02d}  到达 {name} 停靠点 ({x:.0f}, {y:.0f})")

instructions.append("")
instructions.append("=" * 70)
instructions.append("【飞手时间表 - 区域1】")
instructions.append("=" * 70)

truck_pos = cluster_truck_pos[0]
instructions.append(f"📍 卡车位置: ({truck_pos[0]:.0f}, {truck_pos[1]:.0f})")

pilot_start = 8 * 60 + 10
current_time = pilot_start

cluster_data = forest_gdf[forest_gdf['cluster_id'] == 0]
for idx, row in cluster_data.iterrows():
    dist_to_truck = row['dist_to_truck']
    fly_to = dist_to_truck / DRONE_SPEED_MS / 60
    scan_time = row['scan_time_min']
    fly_back = fly_to
    
    depart_time = current_time
    arrive_time = current_time + fly_to
    finish_time = arrive_time + scan_time
    return_time = finish_time + fly_back
    
    hour_d = int(depart_time // 60)
    min_d = int(depart_time % 60)
    hour_r = int(return_time // 60)
    min_r = int(return_time % 60)
    
    instructions.append(f"{hour_d:02d}:{min_d:02d}  起飞 → 林斑{idx}  ({scan_time:.0f}分钟) → {hour_r:02d}:{min_r:02d} 降落")
    
    current_time = return_time + SWAP_TIME_MIN + DOWNLOAD_TIME_MIN

instructions.append("")
instructions.append("=" * 70)
instructions.append("【飞手时间表 - 区域2】")
instructions.append("=" * 70)

truck_pos = cluster_truck_pos[1]
instructions.append(f"📍 卡车位置: ({truck_pos[0]:.0f}, {truck_pos[1]:.0f})")

cluster_data = forest_gdf[forest_gdf['cluster_id'] == 1]
for idx, row in cluster_data.iterrows():
    dist_to_truck = row['dist_to_truck']
    fly_to = dist_to_truck / DRONE_SPEED_MS / 60
    scan_time = row['scan_time_min']
    fly_back = fly_to
    
    depart_time = current_time
    arrive_time = current_time + fly_to
    finish_time = arrive_time + scan_time
    return_time = finish_time + fly_back
    
    hour_d = int(depart_time // 60)
    min_d = int(depart_time % 60)
    hour_r = int(return_time // 60)
    min_r = int(return_time % 60)
    
    instructions.append(f"{hour_d:02d}:{min_d:02d}  起飞 → 林斑{idx}  ({scan_time:.0f}分钟) → {hour_r:02d}:{min_r:02d} 降落")
    
    current_time = return_time + SWAP_TIME_MIN + DOWNLOAD_TIME_MIN

instructions.append("")
instructions.append("=" * 70)
instructions.append("【飞手时间表 - 区域3】")
instructions.append("=" * 70)

truck_pos = cluster_truck_pos[2]
instructions.append(f"📍 卡车位置: ({truck_pos[0]:.0f}, {truck_pos[1]:.0f})")

cluster_data = forest_gdf[forest_gdf['cluster_id'] == 2]
for idx, row in cluster_data.iterrows():
    dist_to_truck = row['dist_to_truck']
    fly_to = dist_to_truck / DRONE_SPEED_MS / 60
    scan_time = row['scan_time_min']
    fly_back = fly_to
    
    depart_time = current_time
    arrive_time = current_time + fly_to
    finish_time = arrive_time + scan_time
    return_time = finish_time + fly_back
    
    hour_d = int(depart_time // 60)
    min_d = int(depart_time % 60)
    hour_r = int(return_time // 60)
    min_r = int(return_time % 60)
    
    instructions.append(f"{hour_d:02d}:{min_d:02d}  起飞 → 林斑{idx}  ({scan_time:.0f}分钟) → {hour_r:02d}:{min_r:02d} 降落")
    
    current_time = return_time + SWAP_TIME_MIN + DOWNLOAD_TIME_MIN

end_hour = int(current_time // 60)
end_min = int(current_time % 60)
instructions.append("")
instructions.append("=" * 70)
instructions.append(f"⏰ 预计结束时间: {end_hour:02d}:{end_min:02d}")
instructions.append("=" * 70)

instructions.append("")

# Write instructions to file
with open('task_orders.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(instructions))
print(f"  Saved: task_orders.txt")

# Print first few instructions
print("\n  Preview (first 30 lines):")
for line in instructions[:30]:
    print(f"    {line}")

# ================= 10. Print Summary =================
print("\n" + "=" * 60)
print("SUMMARY REPORT")
print("=" * 60)

print(f"\n[Base Station]")
print(f"  Position: ({base_pos[0]:.0f}, {base_pos[1]:.0f})")

print(f"\n[Task Summary]")
for cid in range(n_clusters):
    cluster_data = forest_gdf[forest_gdf['cluster_id'] == cid]
    reachable_in_cluster = cluster_data['is_reachable'].sum()
    total_in_cluster = len(cluster_data)
    time_in_cluster = cluster_data['scan_time_min'].sum()
    truck_pos = cluster_truck_pos[cid]
    print(f"  Region {cid+1}: {total_in_cluster} patches ({reachable_in_cluster} reachable), ~{time_in_cluster:.0f} min")
    print(f"    Truck stop: ({truck_pos[0]:.0f}, {truck_pos[1]:.0f})")

print(f"\n[Timeline]")
print(f"  Start: 08:00")
print(f"  End: ~{(8*60 + total_scan_time)/60:.1f}:00")
print(f"  Total work: {total_scan_time:.0f} min ({total_scan_time/60:.1f} hours)")

print(f"\n[Data]")
print(f"  Total: {total_data_gb:.2f} GB")

print(f"\n[Safety Margins]")
print(f"  Max flight time: {DRONE_MAX_TIME_MIN} min")
print(f"  Unreachable patches: {unreachable_count}")

print("\n" + "=" * 60)
print("Done! Saved: truck_positions_map.png, reachability_map.png")
print("=" * 60)
