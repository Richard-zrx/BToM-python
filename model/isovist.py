import numpy as np
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union

def isovist(world, c_sub, epsilon=1e-9, snap_dist=0.05):
    """
    计算每个点的可见性多边形（isovist）。
    
    参数：
        world: 包含环境信息的字典，包括障碍物和边界。
        c_sub: 观察者位置坐标集合，形状为 (2, n_c_sub)。
        epsilon: 容差值，默认 1e-9。
        snap_dist: 观测点接近边界的最大距离，默认 0.05。

    返回：
        isovists: 每个观察者位置的可见性多边形（顺时针）。
        env: 定义环境的多边形集合。
    """
    n_c_sub = c_sub.shape[1]
    c_sub_offset = np.array([0.5, 0.5])  # 偏移中心

    graph_pose = np.array([1.0, 1.0])
    graph_sz = np.array(world["graph_sz"]).flatten()
    obst_pose = np.array(world["obst_pose"])
    obst_sz = np.array(world["obst_sz"])

    n_obst = obst_pose.shape[1]

    isovists = [None] * n_c_sub
    env = [None] * (n_obst + 1)

    # 定义外部边界（逆时针）
    env[0] = np.array([
        graph_pose,
        graph_pose + [graph_sz[0], 0.0],
        graph_pose + graph_sz,
        graph_pose + [0.0, graph_sz[1]]
    ])

    # 定义障碍物（顺时针）
    for no in range(n_obst):
        env[no + 1] = np.array([
            obst_pose[:, no] + epsilon,
            obst_pose[:, no] + [epsilon, obst_sz[1, no] - epsilon],
            obst_pose[:, no] + obst_sz[:, no] - epsilon,
            obst_pose[:, no] + [obst_sz[0, no] - epsilon, epsilon]
        ])

    # 计算每个观察者位置的可见性多边形
    for nc in range(n_c_sub):
        observer_pos = c_sub[:, nc] + c_sub_offset
        iso_tmp = visibility_polygon(observer_pos, env, epsilon, snap_dist)
        if iso_tmp is not None:
            iso_cw = clockwise_order(iso_tmp)
            isovists[nc] = iso_cw

    return isovists, env

def visibility_polygon(observer_pos, env, epsilon, snap_dist):
    """
    计算从特定观察者位置出发的可见性多边形。

    参数：
        observer_pos: 观察者位置坐标。
        env: 环境多边形集合。
        epsilon: 容差值。
        snap_dist: 观察者接近边界的距离。

    返回：
        可见性多边形的顶点列表。
    """
    try:
        # 使用障碍物和边界构建环境
        boundary = Polygon(env[0])
        holes = [Polygon(hole) for hole in env[1:]]
        full_env = unary_union([boundary] + holes)

        # 确保观察者点在边界内
        observer = Point(observer_pos)
        if not full_env.contains(observer.buffer(epsilon)):
            return None

        # 计算可见性多边形（此处为占位逻辑）
        return np.array(full_env.exterior.coords)
    except Exception as e:
        print(f"Error computing visibility polygon: {e}")
        return None

def clockwise_order(polygon_coords):
    """
    将多边形顶点排序为顺时针顺序。

    参数：
        polygon_coords: 多边形顶点的坐标数组。

    返回：
        按顺时针顺序排列的顶点坐标。
    """
    polygon = Polygon(polygon_coords)
    if polygon.is_clockwise:
        return np.array(polygon.exterior.coords)
    else:
        return np.array(list(reversed(polygon.exterior.coords)))
