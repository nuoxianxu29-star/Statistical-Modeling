"""
HexagonalPlanner - 基于六边形网格的任务分配系统
====================================================

功能：
1. 六边形网格化：将区域切分为六边形网格
2. 锚点搜索：为每个六边形找到最近的道路点作为卡车停靠点
3. 可行性检查：验证六边形大小是否满足无人机物理限制

无人机约束：
- 最大飞行半径：2km（单次飞行最远距离）
- 最大覆盖面积：根据飞行时间和扫描效率计算

数学原理：
- 六边形边长 r
- 横向间距：√3 * r
- 纵向间距：1.5 * r
- 六边形面积：A = (3√3/2) * r²
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import RegularPolygon
from shapely.geometry import Point, LineString, box, Polygon as ShapelyPolygon
from shapely.ops import nearest_points
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11


class HexagonalPlanner:
    """
    基于六边形网格的任务分配规划器
    
    Attributes:
        bounds (tuple): 区域边界 (minx, miny, maxx, maxy)
        hex_radius (float): 六边形边长 r (单位：米)
        max_flight_radius (float): 无人机最大飞行半径 (单位：米)
        max_coverage_area (float): 无人机单次最大覆盖面积 (单位：平方米)
    """
    
    def __init__(self, bounds, hex_radius=1000, max_flight_radius=2000):
        """
        初始化六边形规划器
        
        Parameters:
            bounds: 区域边界 (minx, miny, maxx, maxy)
            hex_radius: 六边形边长 r (米)，默认1000m
            max_flight_radius: 无人机最大飞行半径 (米)，默认2000m (2km)
        """
        self.bounds = bounds  # (minx, miny, maxx, maxy)
        self.hex_radius = hex_radius
        self.max_flight_radius = max_flight_radius
        
        # 计算六边形面积: A = (3√3/2) * r²
        self.hex_area = (3 * np.sqrt(3) / 2) * (hex_radius ** 2)
        
        # 无人机最大覆盖面积 = 圆形覆盖区域面积
        # 假设无人机以六边形中心为起点，飞往最远角点
        # 最大飞行距离内的最大覆盖面积
        self.max_coverage_area = np.pi * (max_flight_radius ** 2)
        
        # 存储生成的六边形中心
        self.hex_centers = []
        
        # 存储锚点（路边停靠点）
        self.anchors = []
        
        # 存储每个六边形的覆盖路径长度
        self.path_lengths = []
        
        # 存储可行性检查结果
        self.feasibility = []
        
        print("=" * 60)
        print("HexagonalPlanner 初始化完成")
        print("=" * 60)
        print(f"  区域范围: {bounds}")
        print(f"  六边形边长 r: {hex_radius}m")
        print(f"  六边形面积: {self.hex_area/1e6:.2f} km²")
        print(f"  无人机最大飞行半径: {max_flight_radius}m (2km)")
        print(f"  无人机最大覆盖面积: {self.max_coverage_area/1e6:.2f} km²")
    
    def generate_grid(self):
        """
        生成六边形网格中心点
        
        数学公式：
        - 横向数量 Nx = ceil(Lmax / (√3 * r))
        - 纵向数量 Ny = ceil(Lmin / (1.5 * r))
        
        交错排列：
        - 奇数行偏移 (√3 * r) / 2
        
        Returns:
            self: 返回实例以便链式调用
        """
        minx, miny, maxx, maxy = self.bounds
        
        # 区域长宽
        L_max = maxx - minx  # 横向长度
        L_min = maxy - miny  # 纵向长度
        
        # 六边形几何参数
        # 横向间距 = √3 * r
        # 纵向间距 = 1.5 * r
        h_spacing = np.sqrt(3) * self.hex_radius  # 横向间距
        v_spacing = 1.5 * self.hex_radius  # 纵向间距
        
        # 计算网格数量
        N_x = int(np.ceil(L_max / h_spacing)) + 2
        N_y = int(np.ceil(L_min / v_spacing)) + 2
        
        print(f"\n[1/4] 生成六边形网格...")
        print(f"  区域尺寸: {L_max:.0f}m x {L_min:.0f}m")
        print(f"  网格数量: {N_x} x {N_y} = {N_x * N_y} 个")
        
        # 生成六边形中心点
        hex_centers = []
        
        for row in range(N_y):
            for col in range(N_x):
                # 计算六边形中心坐标
                x = col * h_spacing
                y = row * v_spacing
                
                # 奇数行偏移 √3 * r / 2
                if row % 2 == 1:
                    x += h_spacing / 2
                
                # 调整到实际区域范围
                x += minx - h_spacing
                y += miny - v_spacing
                
                # 只保留在区域内的六边形
                if minx <= x <= maxx and miny <= y <= maxy:
                    hex_centers.append((x, y))
        
        self.hex_centers = np.array(hex_centers)
        
        print(f"  有效六边形数量: {len(self.hex_centers)}")
        
        return self
    
    def find_anchors(self, road_network):
        """
        为每个六边形中心找到最近的道路点作为锚点（卡车停靠点）
        
        数学公式：
        Anchor_i = nearest_point(Center_i, Road_Network)
        
        Parameters:
            road_network: Shapely LineString 或 GeoDataFrame 道路网络
            
        Returns:
            self: 返回实例以便链式调用
        """
        print(f"\n[2/4] 搜索锚点（路边停靠点）...")
        
        # 如果是 GeoDataFrame，提取几何
        if hasattr(road_network, 'geometry'):
            roads = road_network.geometry.tolist()
        else:
            roads = [road_network]
        
        # 合并所有道路为单一几何对象
        if len(roads) > 1:
            from shapely.ops import unary_union
            road_union = unary_union(roads)
        else:
            road_union = roads[0]
        
        anchors = []
        distances = []
        
        for i, (cx, cy) in enumerate(self.hex_centers):
            hex_center = Point(cx, cy)
            
            # 找到道路上最近的点
            # nearest_points 返回两个点：输入点 和 道路上最近的点
            nearest = nearest_points(hex_center, road_union)
            
            anchor_point = nearest[1]
            distance = hex_center.distance(anchor_point)
            
            anchors.append((anchor_point.x, anchor_point.y))
            distances.append(distance)
            
            if (i + 1) % 50 == 0:
                print(f"  已处理 {i+1}/{len(self.hex_centers)} 个六边形...")
        
        self.anchors = np.array(anchors)
        self.anchor_distances = np.array(distances)
        
        print(f"  锚点搜索完成")
        print(f"  平均距离: {np.mean(distances):.1f}m")
        print(f"  最大距离: {np.max(distances):.1f}m")
        print(f"  最小距离: {np.min(distances):.1f}m")
        
        return self
    
    def check_feasibility(self):
        """
        检查每个六边形的可行性
        
        约束条件：
        1. 六边形面积 <= 无人机最大覆盖面积
        2. 无人机飞行总距离 <= 无人机最大飞行距离
        
        飞行距离计算：
        - 无人机从锚点起飞 -> 飞到六边形中心 -> 覆盖六边形 -> 飞回锚点
        - 单程最远距离 = max(到六边形最远角点距离, 锚点到中心距离)
        - 往返 = 2 * 单程最远距离
        - 考虑覆盖路径：额外增加 hex_radius (牛耕法起点到中心的距离)
        
        Returns:
            self: 返回实例以便链式调用
        """
        print(f"\n[3/4] 可行性检查...")
        
        r = self.hex_radius
        
        # 计算每个六边形的飞行距离
        # 1. 从锚点飞到六边形中心的距离 = anchor_distance
        # 2. 从中心飞到最远角点的距离 = r (外接圆半径)
        # 3. 覆盖路径增加量 = r (进场飞行距离)
        
        total_flight_distance = []
        
        for i in range(len(self.hex_centers)):
            # 单程 = max(锚点到中心, 中心到最远角点) + 进场距离
            one_way = max(self.anchor_distances[i], r) + r
            
            # 往返 = 2 * 单程
            round_trip = 2 * one_way
            
            total_flight_distance.append(round_trip)
        
        self.path_lengths = np.array(total_flight_distance)
        
        # 检查可行性：往返距离 <= 最大飞行距离
        self.feasibility = (self.path_lengths <= self.max_flight_radius)
        
        feasible_count = np.sum(self.feasibility)
        total_count = len(self.feasibility)
        
        print(f"  六边形边长 r: {r}m")
        print(f"  最大单程距离: {r}m (到最远角点) + max(锚点距离)")
        print(f"  可行性阈值: {self.max_flight_radius}m")
        print(f"  飞行距离范围: {np.min(self.path_lengths):.0f}m - {np.max(self.path_lengths):.0f}m")
        print(f"  可行六边形: {feasible_count}/{total_count} ({100*feasible_count/total_count:.1f}%)")
        
        return self
    
    def visualize(self, title="Hexagonal Grid Planning", show_anchors=True, 
                  show_connections=True, figsize=(14, 12)):
        """
        可视化六边形网格规划结果
        
        Parameters:
            title: 图表标题
            show_anchors: 是否显示锚点
            show_connections: 是否显示中心到锚点的连线
            figsize: 图像大小
            
        Returns:
            fig, ax: matplotlib 图表对象
        """
        print(f"\n[4/4] 生成可视化...")
        
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        
        minx, miny, maxx, maxy = self.bounds
        
        # 绘制六边形网格
        r = self.hex_radius
        h_spacing = np.sqrt(3) * r
        v_spacing = 1.5 * r
        
        feasible_count = 0
        infeasible_count = 0
        
        for i, (cx, cy) in enumerate(self.hex_centers):
            # 确定颜色：可行=绿色，不可=红色
            if self.feasibility[i]:
                color = '#4CAF50'  # 绿色
                alpha = 0.4
                feasible_count += 1
            else:
                color = '#F44336'  # 红色
                alpha = 0.3
                infeasible_count += 1
            
            # 绘制六边形
            hexagon = RegularPolygon(
                (cx, cy), 
                numVertices=6, 
                radius=r * 0.95,  # 略小于理论尺寸以避免重叠
                orientation=np.pi/6,  # 角度偏移，使平边朝上
                facecolor=color,
                edgecolor='darkgreen' if self.feasibility[i] else 'darkred',
                linewidth=1.5,
                alpha=alpha,
                zorder=2
            )
            ax.add_patch(hexagon)
        
        print(f"  绘制了 {len(self.hex_centers)} 个六边形")
        print(f"  可行: {feasible_count}, 不可行: {infeasible_count}")
        
        # 绘制道路网络（如果已保存）
        if hasattr(self, 'road_network'):
            if hasattr(self.road_network, 'geometry'):
                roads = self.road_network.geometry.tolist()
            else:
                roads = [self.road_network]
            
            for road in roads:
                if road.geom_type == 'LineString':
                    x, y = road.xy
                    ax.plot(x, y, 'k-', linewidth=2, alpha=0.7, zorder=1)
                elif road.geom_type == 'MultiLineString':
                    for part in road.geoms:
                        x, y = part.xy
                        ax.plot(x, y, 'k-', linewidth=2, alpha=0.7, zorder=1)
        
        # 绘制锚点
        if show_anchors and len(self.anchors) > 0:
            ax.scatter(self.anchors[:, 0], self.anchors[:, 1], 
                      c='blue', s=80, marker='^', 
                      edgecolor='white', linewidth=1.5,
                      label=f'Anchors/Truck Stops (n={len(self.anchors)})',
                      zorder=5)
        
        # 绘制中心到锚点的连线
        if show_connections and len(self.anchors) > 0:
            for i in range(len(self.hex_centers)):
                ax.plot([self.hex_centers[i, 0], self.anchors[i, 0]],
                       [self.hex_centers[i, 1], self.anchors[i, 1]],
                       'r--', linewidth=0.8, alpha=0.4, zorder=3)
        
        # 设置图表属性
        ax.set_xlim(minx - r, maxx + r)
        ax.set_ylim(miny - r, maxy + r)
        ax.set_xlabel('Easting (m)', fontsize=12)
        ax.set_ylabel('Northing (m)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3, linestyle='--')
        
        # 图例
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        
        legend_elements = [
            Patch(facecolor='#4CAF50', edgecolor='darkgreen', alpha=0.4, 
                  label=f'Feasible Hexagons (n={feasible_count})'),
            Patch(facecolor='#F44336', edgecolor='darkred', alpha=0.3, 
                  label=f'Infeasible Hexagons (n={infeasible_count})'),
            Line2D([0], [0], color='black', linewidth=2, label='Road Network'),
            Line2D([0], [0], color='red', linestyle='--', linewidth=1, 
                   alpha=0.6, label='Center to Anchor')
        ]
        
        if show_anchors:
            legend_elements.append(
                Line2D([0], [0], marker='^', color='w', markerfacecolor='blue',
                      markersize=10, label=f'Anchors/Truck Stops')
            )
        
        ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
        
        # 添加信息文本
        info_text = (f"Hexagon Radius: {self.hex_radius}m\n"
                     f"Max Flight Radius: {self.max_flight_radius}m\n"
                     f"Feasibility Rate: {100*feasible_count/len(self.hex_centers):.1f}%")
        
        ax.text(0.02, 0.02, info_text, transform=ax.transAxes, fontsize=10,
               verticalalignment='bottom',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        
        return fig, ax
    
    def save_results(self, output_path):
        """
        保存规划结果到文件
        
        Parameters:
            output_path: 输出文件路径
        """
        import pandas as pd
        
        # 创建结果DataFrame
        results = []
        for i in range(len(self.hex_centers)):
            results.append({
                'hex_id': i + 1,
                'center_x': self.hex_centers[i, 0],
                'center_y': self.hex_centers[i, 1],
                'anchor_x': self.anchors[i, 0],
                'anchor_y': self.anchors[i, 1],
                'anchor_distance_m': self.anchor_distances[i],
                'path_length_m': self.path_lengths[i],
                'feasible': self.feasibility[i]
            })
        
        df = pd.DataFrame(results)
        df.to_csv(output_path, index=False)
        print(f"  结果已保存至: {output_path}")
        
        return df


def test_hexagonal_planner():
    """
    测试代码：演示 HexagonalPlanner 的使用
    """
    print("\n" + "=" * 60)
    print("HexagonalPlanner 测试")
    print("=" * 60)
    
    # ============================================================
    # 测试1: 简单模拟区域
    # ============================================================
    print("\n" + "-" * 40)
    print("测试1: 简单模拟区域 (2000m x 2000m)")
    print("-" * 40)
    
    # 创建矩形区域
    bounds = (0, 0, 2000, 2000)
    
    # 创建一条穿过区域的道路
    road = LineString([(0, 1000), (2000, 1000)])
    
    # 初始化规划器（边长500m，最大飞行半径2km）
    planner = HexagonalPlanner(
        bounds=bounds,
        hex_radius=500,  # 500m边长
        max_flight_radius=2000  # 2km最大飞行半径
    )
    
    # 执行规划流程
    planner.generate_grid() \
           .find_anchors(road) \
           .check_feasibility()
    
    # 保存道路网络用于可视化
    planner.road_network = road
    
    # 可视化
    fig1, ax1 = planner.visualize(
        title="Test 1: Simple Grid (2000x2000m, r=500m)",
        figsize=(12, 10)
    )
    plt.savefig('c:/Users/Lenovo/Desktop/统计建模/images/hex_test1_simple.png', 
               dpi=300, bbox_inches='tight')
    plt.close()
    print("  图像已保存: hex_test1_simple.png")
    
    # ============================================================
    # 测试2: 使用实际道路网络
    # ============================================================
    print("\n" + "-" * 40)
    print("测试2: 使用实际道路网络数据")
    print("-" * 40)
    
    try:
        import geopandas as gpd
        
        # 加载实际道路数据
        road_gdf = gpd.read_file('yuaanshi_data/road_network_line.shp')
        if road_gdf.crs is None:
            road_gdf = road_gdf.set_crs('EPSG:32649')
        road_gdf = road_gdf.to_crs('EPSG:32649')
        
        # 获取道路边界
        bounds = (
            road_gdf.geometry.bounds.minx.min(),
            road_gdf.geometry.bounds.miny.min(),
            road_gdf.geometry.bounds.maxx.max(),
            road_gdf.geometry.bounds.maxy.max()
        )
        
        print(f"  道路边界: {bounds}")
        
        # 创建规划器（边长1000m，最大飞行半径2km）
        planner2 = HexagonalPlanner(
            bounds=bounds,
            hex_radius=1000,  # 1km边长
            max_flight_radius=2000  # 2km最大飞行半径
        )
        
        # 执行规划
        planner2.generate_grid() \
                .find_anchors(road_gdf) \
                .check_feasibility()
        
        # 保存道路网络
        planner2.road_network = road_gdf
        
        # 可视化
        fig2, ax2 = planner2.visualize(
            title="Test 2: Real Road Network (r=1000m)",
            figsize=(14, 12)
        )
        plt.savefig('c:/Users/Lenovo/Desktop/统计建模/images/hex_test2_real_roads.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("  图像已保存: hex_test2_real_roads.png")
        
        # 保存结果
        planner2.save_results('c:/Users/Lenovo/Desktop/统计建模/output/hex_planning_results.csv')
        
    except Exception as e:
        print(f"  测试2出错: {e}")
        print("  跳过实际数据测试")
    
    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60)


if __name__ == "__main__":
    test_hexagonal_planner()
