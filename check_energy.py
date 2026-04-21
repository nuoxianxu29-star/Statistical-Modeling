"""
检查能耗计算
"""
from shapely.geometry import LineString, Point, Polygon as ShapelyPolygon
from shapely.ops import unary_union, nearest_points
from shapely.affinity import rotate
import geopandas as gpd
import math

UAV_BATTERY = 7749000
FLY_DISTANCE = 5
TURN_DISTANCE = 5
HORIZ_SPEED = 6
HORIZ_POWER = 15250
CLIMB_SPEED = 2.0
CLIMB_POWER = 25160
DESCENT_SPEED = 2.0
DESCENT_POWER = 19825

WORKING_CRS = "EPSG:32649"


def calculate_energy(path_length, cruise_altitude=100):
    climb_energy = cruise_altitude * CLIMB_POWER / CLIMB_SPEED
    cruise_energy = path_length * HORIZ_POWER / HORIZ_SPEED
    descent_energy = cruise_altitude * DESCENT_POWER / DESCENT_SPEED
    return climb_energy + cruise_energy + descent_energy


def generate_snake_path(geom, angle, swath_width):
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

    path = LineString(path_points)
    return path.length


R_prime = 2000

hex_points = []
for k in range(6):
    angle = math.radians(60 * k + 30)
    px = 760000 + R_prime * math.cos(angle)
    py = 2580000 + R_prime * math.sin(angle)
    hex_points.append((px, py))

hex_poly = ShapelyPolygon(hex_points)
print(f"六边形边长: {R_prime} m")
print(f"六边形面积: {hex_poly.area/1e6:.2f} km²")

path_length = generate_snake_path(hex_poly, 180, 5)
print(f"航线长度(间距5m): {path_length/1000:.1f} km = {path_length:.0f} m")

energy = calculate_energy(path_length, 100)
print(f"\n能耗: {energy/1e6:.2f} MJ = {energy:.0f} J")
print(f"电池容量: {UAV_BATTERY/1e6:.2f} MJ = {UAV_BATTERY:.0f} J")
print(f"是否能完成: {energy <= UAV_BATTERY}")

print("\n--- 能耗分解 ---")
climb_energy = 100 * CLIMB_POWER / CLIMB_SPEED
cruise_energy = path_length * HORIZ_POWER / HORIZ_SPEED
descent_energy = 100 * DESCENT_POWER / DESCENT_SPEED

print(f"上升(100m): {climb_energy/1e6:.2f} MJ")
print(f"巡航: {cruise_energy/1e6:.2f} MJ")
print(f"下降(100m): {descent_energy/1e6:.2f} MJ")
print(f"总能耗: {(climb_energy + cruise_energy + descent_energy)/1e6:.2f} MJ")

print("\n--- 参数检查 ---")
print(f"水平功率: {HORIZ_POWER} W = {HORIZ_POWER/1000:.1f} kW")
print(f"巡航速度: {HORIZ_SPEED} m/s = {HORIZ_SPEED*3.6:.1f} km/h")
print(f"电池容量: {UAV_BATTERY/3600:.0f} Wh")

flight_time = UAV_BATTERY / HORIZ_POWER
print(f"理论巡航时间: {flight_time:.0f} 秒 = {flight_time/60:.1f} 分钟")
print(f"理论飞行距离: {flight_time * HORIZ_SPEED:.0f} m = {flight_time * HORIZ_SPEED/1000:.1f} km")
