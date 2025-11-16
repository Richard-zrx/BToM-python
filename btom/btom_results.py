import os
import numpy as np
import scipy.io

from .config import *     # 假设有 b_precision, n_reward_grid 等
from model import *       # 假设有 create_goal_reward 等
from utils import *       # 假设有 convert_mat_data, ind2subv 等
from scipy.special import logsumexp

# from .group_conds import group_conds  # 若需要分组

def btom_results():
    """
    从 stimuli.mat 中读取 scenario/worlds, 
    再读取 output/score_scenarios 下各 scenario 的 score 文件，
    计算出 smooth_joint_post、belief_marg、reward_marg、desire_model、belief_model 等结果。

    注意：其中保留了原 MATLAB 中的调试 'a'，会在 Python 中报错 NameError。
    如需真正跑通，可自行移除/注释。
    """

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
    
    worlds   = convert_mat_data(worlds)

    n_scenario = len(scenario)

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

    #--------------------------------------------------
    # (4) 主循环：对每个 scenario（纯 0-based）
    #--------------------------------------------------
    for ns in range(n_scenario):#n_scenario
        # 假设你有一个固定路径 scoredir = 'output/score_scenarios'
        # MATLAB: loaddir = sprintf('%s/scenario%02d', scoredir, ns)
        # 这里用 ns+1 生成 scenario01, scenario02 等文件夹
        loaddir = f'output/score_scenarios/scenario{ns+1:02d}'

        #--------------------------------------------------
        # scenario[ns]['condition'] 里可能是个数组，例如 [1, ...]
        # 在原先的 MATLAB 里写的是 scenario{ns}.condition(1)，那是 1-based。
        # 在纯 Python 里若要 0-based，则“减 1”。
        #--------------------------------------------------
        cond = scenario[ns]['condition']
        nw   = cond[0] - 1   # 若原本是 1-based
        # nw 就是 0-based 的世界索引

        # 路径长度
        path_len = len(scenario[ns]['path'])
        # worlds[nw] 就是第 nw 个 world
        n_worlds = len(worlds[nw])

        # 创建 (goal, reward) 组合
        goal_reward = create_goal_reward(worlds[nw], n_reward_grid)
        n_goal_reward = goal_reward.shape[0]
        n_goal_obj    = goal_reward.shape[1]

        # G: 所有 reward 取值组合 (0-based)
        all_inds = np.arange(n_reward_grid**n_goal_obj)
        G = ind2subv([n_reward_grid]*n_goal_obj, all_inds)

        # 用 numpy object 数组来存 b_sub_unique, fwd, smooth
        b_sub_unique = np.empty((n_goal_reward, path_len), dtype=object)
        fwd          = np.empty((n_goal_reward, path_len), dtype=object)
        smooth       = np.empty((n_goal_reward, path_len), dtype=object)

        #--------------------------------------------------
        # 读入每个 goal_reward 的得分文件（score001.mat, score002.mat, ...）
        #--------------------------------------------------
        for ng in range(n_goal_reward):
            print(ns, ng)
            score_file = os.path.join(loaddir, f"score{ng+1:03d}.mat")
            score_data = scipy.io.loadmat(score_file, simplify_cells=True)

            # 每一行都是该 scenario 的 b_sub_unique/fwd/smooth
            b_sub_unique[ng, :] = score_data['b_sub_unique']
            fwd[ng, :]          = score_data['fwd']
            smooth[ng, :]       = score_data['smooth']
            
        #--------------------------------------------------
        # 建一些中间容器 (对应 MATLAB 中 cell(...) )
        #--------------------------------------------------
        belief_sub[ns]         = [None]*path_len
        smooth_joint_post[ns]  = [None]*path_len

        # 这里临时放置的数组，用来记每个 t 时刻
        belief_ind_all         = [None]*path_len
        smooth_joint_score     = [None]*path_len

        #--------------------------------------------------
        # 主循环: t = 0..(path_len-1)
        #--------------------------------------------------
        for t in range(path_len):
            # 把第 t 步上所有 goal_reward(ng) 的 b_sub_unique 拼一起

            b_sub_cell = [b_sub_unique[i][t] for i in range(len(b_sub_unique))]

            # 水平拼接成完整矩阵
            b_sub_all = np.column_stack(b_sub_cell)

            b_sub_all_T = b_sub_all.T  # (9604, 3)

            # 四舍五入
            rounded = np.round(b_precision * b_sub_all_T) / b_precision

            # 获取唯一行和索引
            unique_rows, indices = np.unique(rounded, axis=0, return_inverse=True)

            # 确保 belief_sub[ns] 是一个列表，并有足够的长度
            if not isinstance(belief_sub[ns], list):
                belief_sub[ns] = []
            # 赋值
            belief_sub[ns][t] = unique_rows
            belief_ind_all[t] = indices

            b_sub_all_rounded = np.round(b_precision * b_sub_all.T) / b_precision
            unique_beliefs, inv_idx = np.unique(b_sub_all_rounded, axis=0, return_inverse=True)

            # 存到对应位置
            belief_sub[ns][t]  = unique_beliefs
            belief_ind_all[t]  = inv_idx

            if t ==3:
                pass

            # MATLAB 中: smooth_joint_score{t} = cell(1, t)
            # 这里建一个 list 大小 t+1, 仅用 smooth_joint_score[t][0] / smooth_joint_score[t][t]
            smooth_joint_score[t]    = [None]*(t+1)
            smooth_joint_post[ns][t] = [None]*(t+1)

            #--------------------------------------------------
            # MATLAB: for tau=[1, t]
            #  1-based -> Python: for tau in [0, t]
            #--------------------------------------------------
            for tau in [0, t]:
                # b_sub_smooth_cell{nr} = smooth{nr, t}{tau}
                # 在 Python 中 -> smooth[nr][t][tau]
                b_sub_smooth_cell = []
                for nr in range(n_goal_reward):
                    # 这里要确保 smooth[nr][t] 是一个 list，并且 smooth[nr][t][tau] 也是数值或数组
                    if t == 0:
                         b_sub_smooth_cell.append(smooth[nr][t])
                    else:
                         if type(smooth[nr][t][tau]) == float:
                             arr = [smooth[nr][t][tau]]
                             b_sub_smooth_cell.append(arr)
                         else:
                            b_sub_smooth_cell.append(smooth[nr][t][tau])

                # 再拼成一个整体
                b_sub_smooth_all = np.concatenate(b_sub_smooth_cell, axis=0)

                # 对每个单元都是 1D array，大小 = arr.size
                b_sub_smooth_all_list = []
                for c in b_sub_smooth_cell:
                    # 若 c=None 或不是 np.ndarray，就先转成至少1维的 numpy 数组:
                    if c is None:
                        c = np.array([])
                    elif not isinstance(c, np.ndarray):
                        c = np.atleast_1d(c)

                    # 把 c 拉平（flatten），收集到列表里
                    b_sub_smooth_all_list.append(c.flatten())

                # 现在，每个单元都是 1D array，大小 = arr.size
                n_b_sub_smooth_reward = [arr.size for arr in b_sub_smooth_all_list]

                # 然后把它们拼起来
                b_sub_smooth_all = np.hstack(b_sub_smooth_all_list)

                # 再计算分块索引
                b_sub_reward_smooth_ind = np.concatenate(
                    ([0], np.cumsum(n_b_sub_smooth_reward))
                )
                n_b_sub_smooth_all = b_sub_smooth_all.size
                joint_smooth_reward_ind = np.zeros(n_b_sub_smooth_all, dtype=int)

                n_smooth_belief_sub = belief_sub[ns][tau].shape[0]

                # 给每段标记 reward_idx
                for nr in range(n_goal_reward):
                    start_ = b_sub_reward_smooth_ind[nr]
                    end_   = b_sub_reward_smooth_ind[nr+1]
                    joint_smooth_reward_ind[start_:end_] = nr

                # 初始化临时得分 (n_goal_reward × n_smooth_belief_sub)
                tmp_score = np.full((n_goal_reward, n_smooth_belief_sub), -np.inf)

                for nb in range(n_smooth_belief_sub):
                    reward_belief_score_ind = np.where(belief_ind_all[tau] == nb)[0]
                    tmp_score[joint_smooth_reward_ind[reward_belief_score_ind], nb] = b_sub_smooth_all[reward_belief_score_ind]

                # 存到 smooth_joint_score 与 smooth_joint_post
                smooth_joint_score[t][tau] = tmp_score

                # 归一化（log-sum-exp）
                offset = logsumexp(tmp_score.ravel())

                smooth_joint_post[ns][t][tau] = tmp_score - offset

        #--------------------------------------------------
        # 计算边际推断 (marginal)
        #   belief_marg[ns] = zeros(n_worlds,   path_len)
        #   reward_marg[ns] = zeros(n_goal_obj, path_len)
        #--------------------------------------------------
       
        belief_marg[ns] = np.zeros((n_worlds,   path_len))
        reward_marg[ns] = np.zeros((n_goal_obj, path_len))
        for t in range(path_len):
            # 对应 MATLAB: smooth_joint_post{ns}{t}{1}, smooth_joint_post{ns}{t}{t}
            # 在 Python 里就是 smooth_joint_post[ns][t][0], smooth_joint_post[ns][t][t]
            smooth_joint_post_marg = np.exp(smooth_joint_post[ns][t][0])
            
            fwd_joint_post_marg    = np.exp(smooth_joint_post[ns][t][t])
            
            # sum over reward
            smooth_belief_post_marg = np.sum(smooth_joint_post_marg, axis=0)
            # sum over belief
            reward_post_marg        = np.sum(fwd_joint_post_marg,    axis=1)
            
            belief_marg[ns][:, t] = (smooth_belief_post_marg @ belief_sub[ns][0]).T

            # 更新 reward_marg 和打印相关信息
            # MATLAB: reward_marg{ns}(:, t) = G' * reward_post_marg;
            # Python 对应：
            reward_marg[ns][:, t] = G.T @ reward_post_marg

    #--------------------------------------------------
    # 最终得到 desire_model, belief_model (假设各是 3×n_scenario)
    #--------------------------------------------------
    # 如果你有 n_worlds=3, n_goal_obj=3，
    # 就可以把最后一列拿来当结果
    desire_model = np.zeros((3, n_scenario))
    belief_model = np.zeros((3, n_scenario))

    for ns in range(n_scenario):#n_scenario
        desire_model[:, ns] = reward_marg[ns][:, -1]
        belief_model[:, ns] = belief_marg[ns][:, -1]

    group_inds = group_conds(False)
    n_group = len(group_inds)
    desire_model_group      = np.zeros((3, n_group))
    belief_model_group      = np.zeros((3, n_group))
    desire_model_group_se   = np.zeros((3, n_group))
    belief_model_group_se   = np.zeros((3, n_group))
    
    for g in range(n_group):
        idx_list = group_inds[g]  # 这里就是一串场景索引
        sub_desire = desire_model[:, idx_list]
        sub_belief = belief_model[:, idx_list]
        desire_model_group[:, g] = np.mean(sub_desire, axis=1)
        belief_model_group[:, g] = np.mean(sub_belief, axis=1)
        desire_model_group_se[:, g] = np.std(sub_desire, axis=1, ddof=1) / np.sqrt(len(idx_list))
        belief_model_group_se[:, g] = np.std(sub_belief, axis=1, ddof=1) / np.sqrt(len(idx_list))

    # return {
    #     'belief_sub':        belief_sub,
    #     'smooth_joint_post': smooth_joint_post,
    #     'belief_marg':       belief_marg,
    #     'reward_marg':       reward_marg,
    #     'desire_model':      desire_model,
    #     'belief_model':      belief_model,
    #     'desire_model_group': desire_model_group,
    #     'belief_model_group': belief_model_group,
    #     'desire_model_group_se': desire_model_group_se,
    #     'belief_model_group_se': belief_model_group_se
    # }
    return (
        belief_model,
        desire_model,
        belief_model_group,
        desire_model_group
    )

def group_conds(irrational):
    """
    返回7组条件的索引，这些条件下模型和人类推理应遵循相似的模式。

    组别:
        1. 检查 - 返回 (G2存在)
        2. 检查 - 保留 (G2存在)
        3. 不检查 (G2存在)
        4. 检查 - 返回 (G2不存在)
        5. 不检查 (G2不存在)
        6. 部分检查 (G2存在)
        7. 部分检查 (G2不存在)
    
    参数:
        irrational (bool): 标志是否启用非理性条件。
    
    返回:
        list of lists: 包含七个子列表的列表，每个子列表代表一组条件索引（0基）。
    """
    if not irrational:
        group_inds = [
            # 组1: 检查 - 返回 (G2存在)
            [0, 5, 2, 7, 12, 39, 42, 45, 24, 27, 30],
            # 组2: 检查 - 保留 (G2存在)
            [1, 6, 3, 8, 13, 40, 43, 46, 25, 28, 31],
            # 组3: 不检查 (G2存在)
            [4, 9, 14, 41, 44, 47, 26, 29, 32],
            # 组4: 检查 - 返回 (G2不存在)
            [15, 18, 16, 19, 22, 48, 50, 52, 33, 35, 37],
            # 组5: 不检查 (G2不存在)
            [17, 20, 23, 49, 51, 53, 34, 36, 38],
            # 组6: 部分检查 (G2存在)
            [54, 62, 58, 66, 74, 56, 64, 72, 60, 68, 76],
            # 组7: 部分检查 (G2不存在)
            [55, 63, 59, 67, 75, 57, 65, 73, 61, 69, 77],
        ]
    else:
        group_inds = [
            # 组1: 检查 - 返回 (G2存在)
            [0, 5, 10, 2, 7, 12, 39, 42, 45, 24, 27, 30],
            # 组2: 检查 - 保留 (G2存在)
            [1, 6, 11, 3, 8, 13, 40, 43, 46, 25, 28, 31],
            # 组3: 不检查 (G2存在)
            [4, 9, 14, 41, 44, 47, 26, 29, 32],
            # 组4: 检查 - 返回 (G2不存在)
            [15, 18, 21, 16, 19, 22, 48, 50, 52, 33, 35, 37],
            # 组5: 不检查 (G2不存在)
            [17, 20, 23, 49, 51, 53, 34, 36, 38],
            # 组6: 部分检查 (G2存在)
            [54, 62, 70, 58, 66, 74, 56, 64, 72, 60, 68, 76],
            # 组7: 部分检查 (G2不存在)
            [55, 63, 71, 59, 67, 75, 57, 65, 73, 61, 69, 77],
        ]
    
    return group_inds

# 示例用法：
# irrational = False
# groups = group_conds(irrational)
# print(groups)
