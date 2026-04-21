"""
检查能耗计算 - 50m间距
"""
from shapely.geometry import LineString, Polygon as ShapelyPolygon
from shapely.affinity import rotate
import math

HORIZ_SPEED = 6
HORIZ_POWER = 15250
CLIMB_SPEED = 2.0
CLIMB_POWER = 25160
DESCENT_SPEED = 2.0
DESCENT_POWER = 19825
UAV_BATTERY = 7749000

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

print(f"六边形边长: {R_prime} m, 面积: {hex_poly.area/1e6:.2f} km²")

for swath in [5, 10, 20, 50, 100]:
    path_length = generate_snake_path(hex_poly, 180, swath)
    energy = calculate_energy(path_length, 100)
    can_fly = energy <= UAV_BATTERY
    status = "✓ 可以" if can_fly else "✗ 不可以"
    print(f"间距{swath:3d}m: 航线{path_length/1000:6.1f}km, 能耗{energy/1e6:6.1f}MJ, {status}")
