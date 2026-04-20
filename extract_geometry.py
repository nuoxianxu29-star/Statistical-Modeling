import geopandas as gpd
import pandas as pd
import os

print("=" * 60)
print("Export GeoJSON/Shapefile data to CSV using Geopandas")
print("=" * 60)

os.environ['SHAPE_RESTORE_SHX'] = 'YES'

# 1. Read takeoff points
print("\nReading takeoff points...")
takeoff_gdf = gpd.read_file('takeoff_points.geojson')
print(f"  CRS: {takeoff_gdf.crs}")
print(f"  Records: {len(takeoff_gdf)}")
print(f"  Columns: {list(takeoff_gdf.columns)}")

takeoff_df = pd.DataFrame({
    'id': range(1, len(takeoff_gdf) + 1),
    'x': takeoff_gdf.geometry.x,
    'y': takeoff_gdf.geometry.y,
    'elevation': takeoff_gdf['elevation'],
    'region_id': takeoff_gdf['region_id']
})
takeoff_df.to_csv('takeoff_points.csv', index=False, encoding='utf-8-sig')
print(f"  Exported: takeoff_points.csv")

# 2. Read forest patches
print("\nReading forest patches...")
forest_gdf = gpd.read_file('Task_Area_Project.shp')
print(f"  CRS: {forest_gdf.crs}")
print(f"  Records: {len(forest_gdf)}")
print(f"  Columns: {list(forest_gdf.columns)}")

forest_data = []
for idx, row in forest_gdf.iterrows():
    geom = row.geometry
    exterior_coords = list(geom.exterior.coords)
    
    forest_data.append({
        'id': idx + 1,
        'center_x': geom.centroid.x,
        'center_y': geom.centroid.y,
        'area': geom.area,
        'num_points': len(exterior_coords)
    })

forest_df = pd.DataFrame(forest_data)
forest_df.to_csv('forest_patches.csv', index=False, encoding='utf-8-sig')
print(f"  Exported: forest_patches.csv")

# 3. Read road network
print("\nReading road network...")
road_gdf = gpd.read_file('road_network_line.shp')
print(f"  CRS: {road_gdf.crs}")
print(f"  Records: {len(road_gdf)}")
print(f"  Columns: {list(road_gdf.columns)}")
print(f"  Geometry Type: {road_gdf.geom_type.iloc[0]}")

road_data = []
road_points_data = []

for idx, row in road_gdf.iterrows():
    geom = row.geometry
    
    if geom.geom_type == 'MultiLineString':
        for line_idx, line in enumerate(geom.geoms):
            coords = list(line.coords)
            road_data.append({
                'id': idx + 1,
                'num_points': len(coords),
                'start_x': coords[0][0],
                'start_y': coords[0][1],
                'end_x': coords[-1][0],
                'end_y': coords[-1][1]
            })
            
            for i, coord in enumerate(coords):
                road_points_data.append({
                    'road_id': idx + 1,
                    'point_seq': i + 1,
                    'x': coord[0],
                    'y': coord[1]
                })
    else:
        coords = list(geom.coords)
        road_data.append({
            'id': idx + 1,
            'num_points': len(coords),
            'start_x': coords[0][0],
            'start_y': coords[0][1],
            'end_x': coords[-1][0],
            'end_y': coords[-1][1]
        })
        
        for i, coord in enumerate(coords):
            road_points_data.append({
                'road_id': idx + 1,
                'point_seq': i + 1,
                'x': coord[0],
                'y': coord[1]
            })

road_df = pd.DataFrame(road_data)
road_points_df = pd.DataFrame(road_points_data)

road_df.to_csv('road_network.csv', index=False, encoding='utf-8-sig')
road_points_df.to_csv('road_network_points.csv', index=False, encoding='utf-8-sig')
print(f"  Exported: road_network.csv")
print(f"  Exported: road_network_points.csv")

print("\n" + "=" * 60)
print("CSV Export Complete!")
print("=" * 60)

print(f"\nGenerated files:")
print(f"  - takeoff_points.csv: {len(takeoff_df)} takeoff points")
print(f"  - forest_patches.csv: {len(forest_df)} forest patches")
print(f"  - road_network.csv: {len(road_df)} roads")
print(f"  - road_network_points.csv: {len(road_points_df)} road points")
