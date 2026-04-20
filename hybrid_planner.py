"""
无人机任务规划系统 - 直接飞行判断 + 六边形划分
================================================
逻辑：
1. 加载林斑数据
2. 计算整个区域的总能耗
3. 判断能否直接飞
4. 能直接飞 → 不划分
5. 不能飞 → 六边形划分
"""

import numpy as np
from shapely.geometry import box, LineString, Point, Polygon as ShapelyPolygon
from shapely.ops import unary_union, nearest_points
from shapely.affinity import rotate
import geopandas as gpd
import math
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11


UAV_BATTERY = 1000000000000  # J
FLY_DISTANCE = 5             # m
TURN_DISTANCE = 5            # m

HORIZ_SPEED = 6              # m/s
HORIZ_POWER = 15250          # W
CLIMB_SPEED = 2.0            # m/s
CLIMB_POWER = 25160          # W
DESCENT_SPEED = 2.0          # m/s
DESCENT_POWER = 19825        # W

WORKING_CRS = "EPSG:32649"


def calculate_energy(path_length, cruise_altitude=100):
    """计算能耗"""
    climb_energy = cruise_altitude * CLIMB_POWER / CLIMB_SPEED
    cruise_energy = path_length * HORIZ_POWER / HORIZ_SPEED
    descent_energy = cruise_altitude * DESCENT_POWER / DESCENT_SPEED
    return climb_energy + cruise_energy + descent_energy


def generate_snake_path(geom, angle, swath_width):
    """生成蛇形路径并返回长度"""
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
        return 0

    lines_sorted = sorted(lines, key=lambda l: l.bounds[1])

    path_points = []
    for i, line in enumerate(lines_sorted):
        if i % 2 == 0:
            path_points.extend(list(line.coords))
        else:
            path_points.extend(list(line.coords)[::-1])

    path = LineString(path_points)
    return path.length


def HexagonalGriding(fields, R_prime, road_network, step=50):
    """
    六边形网格划分
    """
    print("\n    [六边形划分]")

    if hasattr(fields, 'geometry'):
        fields_geom = unary_union(fields.geometry.tolist())
    else:
        fields_geom = fields

    x_min, y_min, x_max, y_max = fields_geom.bounds
    print(f"      区域范围: x=[{x_min:.0f}, {x_max:.0f}], y=[{y_min:.0f}, {y_max:.0f}]")

    N_x = math.ceil((x_max - x_min) / (math.sqrt(3) * R_prime)) + 2
    N_y = math.ceil((y_max - y_min) / (1.5 * R_prime)) + 2

    print(f"      网格数量: Nx={N_x}, Ny={N_y}")

    grid_centers = []
    for i in range(N_x):
        for j in range(N_y):
            offset_x = i * math.sqrt(3) * R_prime
            offset_y = j * 1.5 * R_prime
            if j % 2 == 1:
                offset_x += (math.sqrt(3) / 2) * R_prime
            grid_centers.append((x_min + offset_x, y_min + offset_y))

    print(f"      初始网格: {len(grid_centers)}")

    def isCoveringField(center, field_geom, R=R_prime):
        """检查六边形是否覆盖农田"""
        cx, cy = center
        hex_points = []
        for k in range(6):
            angle = math.radians(60 * k + 30)
            px = cx + R * math.cos(angle)
            py = cy + R * math.sin(angle)
            hex_points.append((px, py))
        hex_poly = ShapelyPolygon(hex_points)
        return hex_poly.intersects(field_geom)

    valid_centers = [c for c in grid_centers if isCoveringField(c, fields_geom)]
    print(f"      有效网格: {len(valid_centers)}")

    best_centers = valid_centers
    min_count = len(valid_centers)

    print(f"      优化网格位置...")
    for dx in range(0, int(math.sqrt(3) * R_prime), step):
        for dy in range(0, int(1.5 * R_prime), step):
            shifted = [(c[0] + dx, c[1] + dy) for c in grid_centers]
            valid = [c for c in shifted if isCoveringField(c, fields_geom)]
            if len(valid) < min_count:
                min_count = len(valid)
                best_centers = valid

    print(f"      最优网格数: {len(best_centers)}")

    print(f"      道路映射...")
    anchors = []
    for center in best_centers:
        hex_center = Point(center[0], center[1])
        nearest = nearest_points(hex_center, road_network)
        anchor = nearest[1]
        anchors.append((anchor.x, anchor.y))

    print(f"      锚点数量: {len(anchors)}")

    return best_centers, anchors


def visualize(grid_centers, anchors, forest_gdf, road_gdf, R_prime, output_path):
    """可视化六边形划分结果"""
    print("\n    [生成可视化...]")

    try:
        fig, ax = plt.subplots(1, 1, figsize=(14, 12))

        print("      绘制林斑...")
        forest_gdf.boundary.plot(ax=ax, color='green', linewidth=1, alpha=0.8)
        forest_gdf.plot(ax=ax, color='lightgreen', alpha=0.3)

        print("      绘制道路...")
        road_gdf.plot(ax=ax, color='gray', linewidth=1.5, alpha=0.6)

        print("      绘制六边形...")
        for center in grid_centers:
            cx, cy = center
            hex_points = []
            for k in range(6):
                angle = math.radians(60 * k + 30)
                px = cx + R_prime * math.cos(angle)
                py = cy + R_prime * math.sin(angle)
                hex_points.append((px, py))
            hex_poly = ShapelyPolygon(hex_points)
            x, y = hex_poly.exterior.xy
            ax.fill(x, y, color='blue', alpha=0.2, edgecolor='blue', linewidth=1)

        print("      绘制锚点...")
        anchors_arr = np.array(anchors)
        ax.scatter(anchors_arr[:, 0], anchors_arr[:, 1],
                  c='red', s=80, marker='^', edgecolor='white', linewidth=1.5,
                  label=f'Anchors (n={len(anchors)})', zorder=5)

        print("      绘制连线...")
        for i, center in enumerate(grid_centers):
            ax.plot([center[0], anchors[i][0]], [center[1], anchors[i][1]],
                   'r--', linewidth=0.8, alpha=0.4)

        ax.set_xlabel('Easting (m)', fontsize=12)
        ax.set_ylabel('Northing (m)', fontsize=12)
        ax.set_title('Hexagonal Grid Partitioning Result', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize=10)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3, linestyle='--')

        info_text = f'Hexagon Radius: {R_prime}m\nGrid Count: {len(grid_centers)}\nAnchors: {len(anchors)}'
        ax.text(0.02, 0.02, info_text, transform=ax.transAxes, fontsize=10,
               verticalalignment='bottom',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"      图片已保存: {output_path}")

    except Exception as e:
        print(f"      错误: {e}")
        import traceback
        traceback.print_exc()


def main():
    print("=" * 60)
    print("无人机任务规划 - 直接飞行判断")
    print("=" * 60)

    print("\n[无人机参数]")
    print(f"  电池容量: {UAV_BATTERY} J")
    print(f"  水平速度: {HORIZ_SPEED} m/s")
    print(f"  水平功率: {HORIZ_POWER} W")
    print(f"  上升速度: {CLIMB_SPEED} m/s")
    print(f"  上升功率: {CLIMB_POWER} W")
    print(f"  下降速度: {DESCENT_SPEED} m/s")
    print(f"  下降功率: {DESCENT_POWER} W")

    print("\n[1] 加载数据...")
    forest_gdf = gpd.read_file('yuaanshi_data/Task_Area_Project.shp')
    if forest_gdf.crs is None:
        forest_gdf = forest_gdf.set_crs('EPSG:32649')
    forest_gdf = forest_gdf.to_crs('EPSG:32649')

    road_gdf = gpd.read_file('yuaanshi_data/road_network_line.shp')
    if road_gdf.crs is None:
        road_gdf = road_gdf.set_crs('EPSG:32649')
    road_gdf = road_gdf.to_crs('EPSG:32649')

    road_union = unary_union(road_gdf.geometry.tolist())

    print(f"  林斑数量: {len(forest_gdf)}")
    print(f"  道路段数: {len(road_gdf)}")

    bounds = (
        float(forest_gdf.geometry.bounds.minx.min()),
        float(forest_gdf.geometry.bounds.miny.min()),
        float(forest_gdf.geometry.bounds.maxx.max()),
        float(forest_gdf.geometry.bounds.maxy.max())
    )
    print(f"  区域边界: {bounds}")

    print("\n[2] 计算整体区域航线长度...")
    all_geom = unary_union(forest_gdf.geometry.tolist())

    angles = [0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180]
    best_length = float('inf')
    best_angle = 0

    for angle in angles:
        path_length = generate_snake_path(all_geom, angle, TURN_DISTANCE)
        if path_length < best_length:
            best_length = path_length
            best_angle = angle

    print(f"  最优航向角: {best_angle}°")
    print(f"  航线长度: {best_length:.1f} m")

    print("\n[3] 计算能耗...")
    energy = calculate_energy(best_length)
    print(f"  预计能耗: {energy:.1f} J ({energy/1e6:.2f} MJ)")

    print("\n[4] 判断结果...")
    can_direct_fly = energy <= UAV_BATTERY

    print(f"\n  使用电池容量 {UAV_BATTERY} J:")
    if can_direct_fly:
        print(f"    ✓ 可以直接飞行，无需划分")
    else:
        print(f"    ✗ 不能直接飞行，需要划分")

    normal_battery = 7749000
    can_direct_fly_normal = energy <= normal_battery
    print(f"\n  使用正常电池容量 {normal_battery} J:")
    if can_direct_fly_normal:
        print(f"    ✓ 可以直接飞行")
    else:
        print(f"    ✗ 不能直接飞行，需要划分")

    if not can_direct_fly_normal:
        print("\n[5] 执行六边形划分...")
        R_prime = 500
        grid_centers, anchors = HexagonalGriding(forest_gdf, R_prime, road_union)

        print("\n    [划分结果]")
        print(f"      六边形边长: {R_prime} m")
        print(f"      网格数量: {len(grid_centers)}")
        print(f"      锚点数量: {len(anchors)}")

        print("\n[6] 生成可视化...")
        visualize(grid_centers, anchors, forest_gdf, road_gdf, R_prime,
                 'images/hex_grid_result.png')

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
