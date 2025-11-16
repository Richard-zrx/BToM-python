import os
import numpy as np
import scipy.io
from scipy.io import loadmat
from .config import *     # 假设有 b_precision, n_reward_grid 等
from model import *       # 假设有 create_goal_reward 等
from utils import *       # 假设有 convert_mat_data, ind2subv 等
from scipy.special import logsumexp

def print_cells(var, prefix='smooth'):
    """
    Python 等价函数，用于类似 MATLAB printCells 的功能。
    遍历 var，如果是 list 则继续递归，如果是其他类型则直接打印。
    """
    if not isinstance(var, list):
        print(f"{prefix} = {var}")
    else:
        for idx, item in enumerate(var, start=1):
            new_prefix = f"{prefix}{{{idx}}}"
            print_cells(item, new_prefix)

# def create_goal_reward(world, n_reward_grid):
#     """
#     占位函数：根据实际需求实现。
#     在 MATLAB 中用来生成 goal_reward。
#     这里简单示例返回一个随机矩阵。
#     """
#     # 假设返回大小 [n_reward_grid^n_goal_obj, n_goal_obj]
#     # 具体实现需与原 MATLAB 函数逻辑一致。
#     n_goal_obj = len(world)  # 示例：假设 world 里元素个数当作 n_goal_obj
#     # 这里仅作示例随便生成一个 (n_reward_grid, n_goal_obj) 的矩阵
#     return np.random.rand(n_reward_grid, n_goal_obj)

# def ind2subv(shape, idx_array):
#     """
#     MATLAB ind2subv(repmat(n_reward_grid, 1, n_goal_obj), 1:(n_reward_grid^n_goal_obj))
#     用 itertools.product 模拟。
#     shape: tuple, e.g. (n_reward_grid, n_reward_grid, ..., n_goal_obj 次)
#     idx_array: 要转换的索引序列（从 1 开始）
    
#     返回一个 shape=(len(idx_array), len(shape)) 的二维数组，每行是一组 (sub1, sub2, ..., subN)。
#     注意：MATLAB 索引从 1 开始，而 Python 从 0 开始，需要做相应偏移。
#     """
#     import itertools
    
#     # 如果 shape=(n_reward_grid, n_reward_grid, ..., n_goal_obj 次)，
#     # 则总数是 n_reward_grid**(n_goal_obj)，对应 MATLAB 里的 1:(n_reward_grid^n_goal_obj)
#     # 先生成所有坐标（Python 是从 0 开始）
#     all_coords = list(itertools.product(*(range(s) for s in shape)))
#     # all_coords 长度应为 n_reward_grid^n_goal_obj
    
#     # MATLAB 是从 1 开始，这里 idx_array 是从 1 到 n_reward_grid^n_goal_obj
#     # 转为 Python 的 0-based 索引
#     coords_out = []
#     for idx in idx_array:  # idx in [1..n_reward_grid^n_goal_obj]
#         coords_out.append(all_coords[idx - 1])  # 转为 0-based
    
#     return np.array(coords_out)

# def group_conds(flag):
#     """
#     占位函数：MATLAB group_conds(false)，
#     假设返回某种场景分组的索引列表，例如：[[1,2,3],[4,5,6],...]
#     """
#     # 举例：返回一个包含若干列表的列表
#     return [[1], [2, 3]]

# def btom_parameters():
#     """
#     占位函数，用于示例加载/定义 MATLAB 中的 b_precision, n_reward_grid 等全局参数。
#     这里示例仅返回若干参数。可自行替换。
#     """
#     b_precision = 10.0
#     n_reward_grid = 3
#     return b_precision, n_reward_grid

def btom_result1():
    # -------------------------
    #--------------------------------------------------
    # (1) 读取 stimuli.mat
    #    MATLAB: load('data/stimuli.mat')
    #    假设 data['scenario'], data['worlds'] 分别对应 scenario, worlds
    #--------------------------------------------------
    data = scipy.io.loadmat('data/stimuli.mat', simplify_cells=True)

    scenario = data['scenario']
    worlds   = data['worlds']

    # 若需要转换 (MATLAB struct -> Python dict)
    scenario = convert_mat_data(scenario)
    print("scenario (converted):", scenario)
    
    worlds   = convert_mat_data(worlds)
    print("worlds (converted):", worlds)

    n_scenario = len(scenario)
    print(f"n_scenario = {n_scenario}")

    #--------------------------------------------------
    # (2) 模型相关参数
    #     (此处假设已经从 .config 里 import 进来)
    #     比如 b_precision, n_reward_grid 等
    #--------------------------------------------------
    # b_precision = ...
    # n_reward_grid = ...

    #--------------------------------------------------
    # (3) 定义空容器（Pythonic：用列表装每个 scenario）
    #--------------------------------------------------
    belief_sub        = [None]*n_scenario
    smooth_joint_post = [None]*n_scenario
    belief_marg       = [None]*n_scenario
    reward_marg       = [None]*n_scenario

    print("belief_sub 初始化:", belief_sub)
    print("smooth_joint_post 初始化:", smooth_joint_post)
    print("belief_marg 初始化:", belief_marg)
    print("reward_marg 初始化:", reward_marg)
    # -------------------------
    # 这里只处理第一个 scenario (for debug/demo)
    # -------------------------
    for ns in range(1):  # range(1) 即只处理索引 0 的 scenario
        print(f"Processing scenario {ns+1}/{n_scenario}\n")
        
        # 构造加载路径
        loaddir = f'output/score_scenarios/scenario{ns+1:02d}'
        print(f"loaddir: {loaddir}\n")
        
        # MATLAB 中 scenario{ns}.condition(1)
        # 如果 scenario 是 numpy object array，可能需要 scenario[0]['condition'][0][0] 之类的方式
        # 这里仅示例
        nw = scenario[0]['condition'][0][0]  # 注意根据实际结构索引
        print(f"nw (world index) for scenario {ns+1}: {nw}\n")
        
        # scenario{ns}.path 的长度 path_len
        path_len = len(scenario[0]['path'][0])  # 同样需根据实际结构来索引
        print(f"path_len for scenario {ns+1}: {path_len}\n")
        
        # n_worlds = length(worlds{nw})
        # 这里假设 worlds 是多维数组/list，需要根据 nw 索引
        # 注意 MATLAB 下标从 1 开始，Python 从 0 开始
        # 这里仅示例：
        this_worlds = worlds[nw-1]  # 如果 nw 是从 1 开始
        n_worlds = len(this_worlds)
        print(f"n_worlds for scenario {ns+1}: {n_worlds}\n")
        
        # 调用函数 create_goal_reward
        goal_reward = create_goal_reward(this_worlds, n_reward_grid)
        print("goal_reward:")
        print(goal_reward)
        n_goal_reward = goal_reward.shape[0]
        print(f"n_goal_reward: {n_goal_reward}\n")
        
        n_goal_obj = goal_reward.shape[1]
        print(f"n_goal_obj: {n_goal_obj}\n")
        
        # G = ind2subv(repmat(n_reward_grid, 1, n_goal_obj), 1:(n_reward_grid^n_goal_obj))
        shape = tuple([n_reward_grid]*n_goal_obj)
        idx_array = list(range(1, (n_reward_grid**n_goal_obj) + 1))
        G = ind2subv(shape, idx_array).astype(float)
        print("G:")
        print(G)
        
        # b_sub_unique, fwd, smooth 的大小为 (n_goal_reward, path_len)
        b_sub_unique = [[None]*path_len for _ in range(n_goal_reward)]
        fwd = [[None]*path_len for _ in range(n_goal_reward)]
        smooth = [[None]*path_len for _ in range(n_goal_reward)]
        
        # 逐个载入 score 文件
        for ng in range(n_goal_reward):
            score_path = os.path.join(loaddir, f"score{ng+1:03d}.mat")
            score = loadmat(score_path)
            print(f"Loaded score{ng+1:03d}.mat")
            
            # 假设在 score 字典中：score['b_sub_unique'], score['fwd'], score['smooth'] ...
            # 需要根据实际结构来取
            b_sub_unique[ng] = score['b_sub_unique'][0]  # 此处示例
            fwd[ng]          = score['fwd'][0]
            smooth[ng]       = score['smooth'][0]
        
        # 示范查看某个 smooth 元素
        # print(smooth[2][2])  # 对应 MATLAB smooth{3,3} (Python 下标从 0 开始)
        
        # 初始化存储
        belief_sub[ns] = [None]*path_len
        belief_ind_all = [None]*path_len
        
        smooth_joint_score = [None]*path_len
        smooth_joint_post[ns] = [None]*path_len
        
        # 逐时间步处理
        for t in range(path_len):
            print(f"Processing time step t = {t+1} for scenario {ns+1}\n")
            
            # b_sub_cell = b_sub_unique[:, t] -> 在 Python 中：
            b_sub_cell = [b_sub_unique[i][t] for i in range(n_goal_reward)]
            
            # 需要把这些 list/array 拼起来
            # MATLAB cell2mat(b_sub_cell) -> Python 可以直接拼接
            b_sub_all = np.concatenate(b_sub_cell, axis=0)
            
            # 注意：round(b_precision * b_sub_all')/b_precision
            # 在 Python 中先转置再处理
            temp = np.round(b_precision * b_sub_all.T)/b_precision
            # unique(..., 'rows') -> np.unique(temp, axis=0, return_index=True, return_inverse=True)
            unique_temp, _, inv_idx = np.unique(temp, axis=0, return_index=True, return_inverse=True)
            
            belief_sub[ns][t] = unique_temp  # 对应 MATLAB: belief_sub{ns}{t}
            belief_ind_all[t] = inv_idx      # 对应 MATLAB: belief_ind_all{t}
            
            smooth_joint_score[t] = [None]*(t+1)  # size (1, t) in MATLAB, 这里 Python 仅放 [1..t]
            smooth_joint_post[ns][t] = [None]*(t+1)
            
            # 仅处理 tau in [1, t], 但是 MATLAB 下标从 1 开始
            # 我们在 Python 用 [0, t] 表示
            for tau in [0, t]:
                print(f"Processing tau = {tau+1} for t = {t+1} in scenario {ns+1}\n")
                
                # b_sub_smooth_cell{nr} = smooth{nr, t}{tau}
                # 在 Python 中 -> smooth[nr][t][tau]
                b_sub_smooth_cell = []
                for nr in range(n_goal_reward):
                    # 这里要确保 smooth[nr][t] 是一个 list，并且 smooth[nr][t][tau] 也是数值或数组
                    b_sub_smooth_cell.append(smooth[nr][t][tau])
                
                # 再拼成一个整体
                b_sub_smooth_all = np.concatenate(b_sub_smooth_cell, axis=0)
                
                n_b_sub_smooth_reward = [len(x) for x in b_sub_smooth_cell]
                b_sub_reward_smooth_ind = np.concatenate(
                    ([0], np.cumsum(n_b_sub_smooth_reward))
                )
                
                joint_smooth_reward_ind = np.zeros((b_sub_smooth_all.shape[0],), dtype=int)
                
                for nr in range(n_goal_reward):
                    start_idx = b_sub_reward_smooth_ind[nr]
                    end_idx   = b_sub_reward_smooth_ind[nr+1]
                    # MATLAB 里: joint_smooth_reward_ind(1, indices) = nr
                    # 在 Python 我们设置 nr 到对应段
                    joint_smooth_reward_ind[int(start_idx):int(end_idx)] = nr
                
                # smooth_joint_score{t}{tau} = -inf(n_goal_reward, n_smooth_belief_sub)
                n_smooth_belief_sub = belief_sub[ns][tau].shape[0]
                temp_score = -np.inf * np.ones((n_goal_reward, n_smooth_belief_sub))
                
                # 逐一更新
                for nb in range(n_smooth_belief_sub):
                    reward_belief_score_ind = np.where(belief_ind_all[tau] == nb)[0]
                    # 令该 reward_belief_score_ind 对应的行 = nr
                    # Python 中 joint_smooth_reward_ind[reward_belief_score_ind] 得到 nr
                    # 对应列 nb
                    row_indices = joint_smooth_reward_ind[reward_belief_score_ind]
                    temp_score[row_indices, nb] = b_sub_smooth_all[reward_belief_score_ind]
                
                smooth_joint_score[t][tau] = temp_score
                # smooth_joint_post{ns}{t}{tau} = smooth_joint_score{t}{tau} - logsumexp(...)
                tmp_logsum = logsumexp(temp_score.ravel())
                smooth_joint_post[ns][t][tau] = temp_score - tmp_logsum
                a
        # 计算边际
        belief_marg[ns] = np.zeros((n_worlds, path_len))
        reward_marg[ns] = np.zeros((n_goal_obj, path_len))
        
        for t in range(path_len):
            print(f"Computing marginals for t = {t+1} in scenario {ns+1}\n")
            
            # MATLAB 中：smooth_joint_post_marg = exp(smooth_joint_post{ns}{t}{1});
            # 这里 Python 下标对应 [ns][t][0]
            smooth_joint_post_marg = np.exp(smooth_joint_post[ns][t][0])
            fwd_joint_post_marg    = np.exp(smooth_joint_post[ns][t][t])
            
            # smooth_belief_post_marg = sum(smooth_joint_post_marg, 1)
            smooth_belief_post_marg = np.sum(smooth_joint_post_marg, axis=0)
            # reward_post_marg = sum(fwd_joint_post_marg, 2)
            reward_post_marg = np.sum(fwd_joint_post_marg, axis=1)
            
            # belief_marg{ns}(:, t) = (smooth_belief_post_marg * belief_sub{ns}{1})'
            # 注意：MATLAB 里是 matrix * matrix; 这里 Python 要注意 shapes
            # 其中 belief_sub{ns}{1} -> 在 Python 是 belief_sub[ns][0]
            # 先看维度：smooth_belief_post_marg.shape = [n_smooth_belief_sub, ]
            #           belief_sub[ns][0].shape = [n_smooth_belief_sub, n_worlds] (?)
            # 需根据具体数据维度判断乘法方式
            # 这里仅示例：
            # (1 x n_smooth_belief_sub) dot (n_smooth_belief_sub x n_worlds) = (1 x n_worlds)
            
            # 如果 shape 不符合，需要转置/reshape
            belief_marg[ns][:, t] = (smooth_belief_post_marg @ belief_sub[ns][0])  # shape (n_worlds,)
            
            # reward_marg{ns}(:, t) = G' * reward_post_marg
            # G shape: (n_reward_grid^n_goal_obj, n_goal_obj)
            # reward_post_marg shape: (n_goal_reward,)
            # 需注意维度对应
            # 这里假设 G.shape[0] == n_goal_reward
            # G.T -> (n_goal_obj, n_goal_reward)
            # => (n_goal_obj,) = (n_goal_obj, n_goal_reward) dot (n_goal_reward,)
            reward_marg[ns][:, t] = G.T @ reward_post_marg
    
    # -------------------------
    # model inferences
    # -------------------------
    desire_model = np.zeros((3, n_scenario))
    belief_model = np.zeros((3, n_scenario))
    
    print(f"Initialized desire_model with zeros of size: {desire_model.shape}\n")
    print(f"Initialized belief_model with zeros of size: {belief_model.shape}\n")
    
    for ns in range(1):  # 只做前面那个 scenario
        print(f"Assigning desire_model and belief_model for scenario {ns+1}\n")
        # desire_model(:, ns) = reward_marg{ns}(:, end)
        # 这里注意 Python 下标
        # reward_marg[ns] shape: (n_goal_obj, path_len)
        # 这里硬编码 n_goal_obj=3 以示例
        desire_model[:, ns] = reward_marg[ns][:, -1]
        
        # belief_model(:, ns) = belief_marg{ns}(:, end)
        # 同理，对应 n_worlds=3
        belief_model[:, ns] = belief_marg[ns][:, -1]
    
    # grouped scenarios
    group_inds = group_conds(False)
    print("group_inds:")
    print(group_inds)
    print(f"Size of group_inds: {len(group_inds)}\n")
    
    # desire_model_group, belief_model_group
    # 假设 group_inds 的长度
    n_groups = len(group_inds)
    desire_model_group = np.zeros((3, n_groups))
    belief_model_group = np.zeros((3, n_groups))
    desire_model_group_se = np.zeros((3, n_groups))
    belief_model_group_se = np.zeros((3, n_groups))
    
    print(f"Initialized desire_model_group with zeros of size: {desire_model_group.shape}\n")
    print(f"Initialized belief_model_group with zeros of size: {belief_model_group.shape}\n")
    print(f"Initialized desire_model_group_se with zeros of size: {desire_model_group_se.shape}\n")
    print(f"Initialized belief_model_group_se with zeros of size: {belief_model_group_se.shape}\n")
    
    for ng in range(n_groups):
        print(f"Processing group {ng+1}/{n_groups}\n")
        # group_inds[ng] 是该 group 下包含的 scenario 下标（MATLAB 里从 1 开始，Python 要减 1）
        # 这里举例 group_inds[ng] = [1,2] 表示 scenario index = 1,2 (MATLAB)，
        # 在 Python 里应实际访问 desire_model[:, x-1]
        
        # 转成 Python index
        py_idx_list = [x-1 for x in group_inds[ng]]
        
        # desire_model_group(:, ng) = mean(desire_model(:, group_inds{ng}), 2)
        # 这里 axis=1 -> 对列做平均
        sub = desire_model[:, py_idx_list]
        desire_model_group[:, ng] = np.mean(sub, axis=1)
        
        # belief_model_group(:, ng) = mean(belief_model(:, group_inds{ng}), 2)
        sub_belief = belief_model[:, py_idx_list]
        belief_model_group[:, ng] = np.mean(sub_belief, axis=1)
        
        # desire_model_group_se(:, ng) = std(...) / length(group_inds{ng})
        # 这里 std 默认是对行计算，需要 axis=1
        desire_model_group_se[:, ng] = np.std(sub, axis=1) / len(py_idx_list)
        
        # belief_model_group_se(:, ng) = ...
        belief_model_group_se[:, ng] = np.std(sub_belief, axis=1) / len(py_idx_list)
    
    # 完成后可根据需要返回或保存结果
    print("Done.")

if __name__ == "__main__":
    main()
