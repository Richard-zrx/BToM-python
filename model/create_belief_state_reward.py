import numpy as np
from .create_state_reward import create_state_reward
from utils import length

def create_belief_state_reward(world, s_sub, s_dim, b_sub, c_sub, is_c_ind_valid, goal_reward, cost):
    """
    创建信念状态奖励函数
    Input:
        - world: 世界的定义
        - s_sub: 状态子空间
        - s_dim: 状态维度
        - b_sub: 子状态数组
        - c_sub: 坐标转换
        - is_c_ind_valid: 布尔数组，指示哪些状态有效
        - goal_reward: 目标奖励
        - cost: 动作成本
    Output:
        - reward: 信念状态奖励矩阵
    """
    
    # n_world = length(world);
    n_world = length(world)

    # n_s_ind = prod(s_dim);
    n_s_ind = np.prod(s_dim)

    # [n_b_sub,n_c_sub] = deal(s_dim(1),s_dim(2));
    n_b_sub, n_c_sub = s_dim[0], s_dim[1]

    # n_action = size(cost,2);
    n_action = cost.shape[1]

    # get fully observable reward function
    ws_reward = create_state_reward(world, c_sub, is_c_ind_valid, goal_reward, cost)

    # create belief state reward
    tmp1 = np.reshape(ws_reward, (n_world, 1, n_c_sub, n_action), order='F')
    tmp1 = np.tile(tmp1, (1, n_b_sub, 1, 1))
    tmp1 = np.reshape(tmp1, (n_world, n_s_ind, n_action), order='F')

    # tmp2 = repmat(b_sub(:,s_sub(1,:)),[1 1 n_action]);
    indices = s_sub[0, :] - 1  # Adjust for zero-based indexing
    tmp2 = b_sub[:, indices]  # Shape: (n_world, n_s_ind)
    tmp2 = np.tile(tmp2[:, :, np.newaxis], (1, 1, n_action))  # Shape: (n_world, n_s_ind, n_action)

    # reward = squeeze(sum(tmp1.*tmp2,1));
    reward = np.sum(tmp1 * tmp2, axis=0)  # Sum over n_world dimension

    return reward
