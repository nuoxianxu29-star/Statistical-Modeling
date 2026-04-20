"""
Export Voronoi polygons to shapefile
"""

import geopandas as gpd
import numpy as np
from scipy.spatial import Voronoi
from shapely.geometry import Polygon, box, Point

print("Exporting Voronoi polygons to shapefile...")

forest_gdf = gpd.read_file('yuaanshi_data/Task_Area_Project.shp')
if forest_gdf.crs is None:
    forest_gdf = forest_gdf.set_crs('EPSG:32649')
forest_gdf = forest_gdf.to_crs('EPSG:32649')

centroids = []
for idx, row in forest_gdf.iterrows():
    centroid = row['geometry'].centroid
    centroids.append((idx, centroid.x, centroid.y))

centroid_points = np.array([[c[1], c[2]] for c in centroids])
patch_ids = [c[0] for c in centroids]

vor = Voronoi(centroid_points)

minx = forest_gdf.geometry.bounds.minx.min() - 1000
miny = forest_gdf.geometry.bounds.miny.min() - 1000
maxx = forest_gdf.geometry.bounds.maxx.max() + 1000
maxy = forest_gdf.geometry.bounds.maxy.max() + 1000
boundary_box = box(minx, miny, maxx, maxy)

voronoi_polygons = []
valid_patch_ids = []
areas = []

for i, ridge_idx in enumerate(vor.point_region):
    try:
        region_indices = vor.regions[ridge_idx]
        if -1 in region_indices or len(region_indices) == 0:
            continue
        polygon_vertices = [vor.vertices[j] for j in region_indices]
        poly = Polygon(polygon_vertices)
        
        if poly.is_valid and not poly.is_empty:
            clipped_poly = poly.intersection(boundary_box)
            if clipped_poly.is_valid and not clipped_poly.is_empty:
                voronoi_polygons.append(clipped_poly)
                valid_patch_ids.append(patch_ids[i])
                areas.append(clipped_poly.area / 10000)  # Convert to hectares
    except:
        continue

voronoi_gdf = gpd.GeoDataFrame({
    'patch_id': [pid + 1 for pid in valid_patch_ids],
    'area_ha': areas,
    'geometry': voronoi_polygons
}, crs='EPSG:32649')

output_path = 'c:/Users/Lenovo/Desktop/统计建模/output/Voronoi_polygons.shp'
voronoi_gdf.to_file(output_path)
print(f"  Saved: {output_path}")
print(f"  Total polygons: {len(voronoi_gdf)}")
