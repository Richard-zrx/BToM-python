import numpy as np
from shapely.geometry import Polygon

def create_obs_dist(world, c_sub, is_c_ind_valid, obs_noise):
    """
    创建观测分布及相关参数。
    
    参数:
        world: 世界的定义列表。
        c_sub: 坐标子集。
        is_c_ind_valid: 表示有效状态的布尔数组。
        obs_noise: 观测噪声。
        
    返回:
        obs_dist: 观测分布矩阵，形状为 (n_obs, n_c_sub, n_world)。
        obs: 观测集合。
        isovist_polygon: 可见空间多边形。
        vis_area: 可见区域的比例。
        epsilon: 容差值。
    """
    n_world = len(world)
    n_c_sub = c_sub.shape[1]
    n_c_ind = is_c_ind_valid.shape[1]

    epsilon = 1e-9
    snap_dist = 0.0

    # 初始化输出变量
    isovist_polygon = [[None for _ in range(n_c_sub)] for _ in range(n_world)]
    objects = np.zeros((n_world, n_c_sub))
    
    for w in range(n_world):
        # 计算每个世界中的可见空间多边形
        valid_coords = is_c_ind_valid[w, :n_c_sub]
        isovist_polygon[w] = isovist(world[w], c_sub[:, valid_coords], epsilon, snap_dist)

        # 标记无效状态
        objects[w, ~valid_coords] = -1
        for ng, goal_pose in enumerate(world[w].get('goal_pose', [])):
            if goal_pose is not None:
                mask = np.all(c_sub == goal_pose[:, np.newaxis], axis=0)
                objects[w, mask] = ng + 1

    # 计算独特的观测对象
    distinct_objects = [np.unique(objects[:, c]) for c in range(n_c_sub)]
    n_distinct_objects = np.array([len(d) for d in distinct_objects])

    # 标识产生不同观测的坐标索引
    obs_diff_ind = np.where(n_distinct_objects > 1)[0]
    n_obs_diff_ind = len(obs_diff_ind)

    # 生成所有可能的观测组合
    obs_det = np.unique(objects[:, obs_diff_ind], axis=0)
    obs_fail = np.array(np.meshgrid(*[[0, 1]] * n_obs_diff_ind)).T.reshape(-1, n_obs_diff_ind)
    obs_fail_val = obs_det.max() + 1

    obs = obs_det
    for failure in obs_fail[1:]:
        new_obs = obs_det.copy()
        new_obs[:, failure == 1] = obs_fail_val
        obs = np.vstack([obs, np.unique(new_obs, axis=0)])

    n_obs = obs.shape[0]

    # 计算可见区域的比例
    vis_area = np.zeros((n_obs_diff_ind, n_c_sub, n_world))
    for w in range(n_world):
        for c1 in range(n_c_sub):
            if not is_c_ind_valid[w, c1]:
                continue
            for n2, c2 in enumerate(obs_diff_ind):
                c_polygon = Polygon([
                    c_sub[:, c2],
                    c_sub[:, c2] + [0, 1],
                    c_sub[:, c2] + [1, 1],
                    c_sub[:, c2] + [1, 0]
                ])
                isovist_poly = Polygon(isovist_polygon[w][c1])
                intersection = isovist_poly.intersection(c_polygon)
                vis_area[n2, c1, w] = intersection.area if intersection.is_valid else 0

    # 计算观测分布
    obs_dist = np.zeros((n_obs, n_c_ind, n_world))
    for c in range(n_c_sub):
        for w in range(n_world):
            for o, failure in enumerate(obs_fail):
                obs_no = objects[w, obs_diff_ind]
                obs_no[failure == 1] = obs_fail_val
                obs_ind = np.all(obs == obs_no, axis=1)
                obs_prob = np.concatenate([
                    1 - ((1 - obs_noise) * vis_area[failure == 1, c, w]),
                    (1 - obs_noise) * vis_area[failure == 0, c, w]
                ])
                obs_dist[obs_ind, c, w] += np.prod(obs_prob)

    obs_dist[-1, n_c_sub:, :] = 1  # 设置无效状态的默认观测值

    # 归一化
    obs_dist /= np.sum(obs_dist, axis=0, keepdims=True)

    return obs_dist, obs, isovist_polygon, vis_area, epsilon

def isovist(world, coords, epsilon, snap_dist):
    """
    模拟计算每个坐标的可见性多边形（示例函数）。
    具体实现取决于具体场景和库支持。
    """
    return [np.random.rand(10, 2) for _ in coords.T]  # 示例数据，需替换为实际实现
