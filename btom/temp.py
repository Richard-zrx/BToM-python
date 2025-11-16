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

    #--------------------------------------------------
    # (4) 主循环：对每个 scenario（纯 0-based）
    #--------------------------------------------------
    for ns in range(1):#n_scenario
        print("\n----- 处理 scenario 索引 ns =", ns, "-----")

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
            score_file = os.path.join(loaddir, f"score{ng+1:03d}.mat")
            score_data = scipy.io.loadmat(score_file, simplify_cells=True)

            # 每一行都是该 scenario 的 b_sub_unique/fwd/smooth
            b_sub_unique[ng, :] = score_data['b_sub_unique']
            fwd[ng, :]          = score_data['fwd']
            smooth[ng, :]       = score_data['smooth']
            
        # print(smooth[3][3])
        # a
        # a
        #--------------------------------------------------
        # 建一些中间容器 (对应 MATLAB 中 cell(...) )
        #--------------------------------------------------
        belief_sub[ns]         = [None]*path_len
        smooth_joint_post[ns]  = [None]*path_len

        # 这里临时放置的数组，用来记每个 t 时刻
        belief_ind_all         = [None]*path_len
        smooth_joint_score     = [None]*path_len

        print(f"belief_sub[{ns}] 初始化:", belief_sub[ns])
        print("belief_ind_all 初始化:", belief_ind_all)
        print("smooth_joint_score 初始化:", smooth_joint_score)
        print(f"smooth_joint_post[{ns}] 初始化:", smooth_joint_post[ns])

        #--------------------------------------------------
        # 主循环: t = 0..(path_len-1)
        #--------------------------------------------------
        for t in range(path_len):
            print(f"\n--- ns = {ns}, t = {t} ---")

            # 把第 t 步上所有 goal_reward(ng) 的 b_sub_unique 拼一起
            # print(b_sub_unique.shape)
            # a
            # b_sub_cell = b_sub_unique[:, t]  # shape=(n_goal_reward,)
            # b_sub_all_list = []

            # for item in b_sub_cell:
            #     b_sub_all_list.append(item)  # 可能是 np.array

            # b_sub_all = np.hstack(b_sub_all_list)  # 合并

            # # 做 rounding + unique
            b_sub_cell = [row[t] for row in b_sub_unique]
            
            # 将列表中的各个数组水平拼接成一个整体数组
            b_sub_all = np.hstack(b_sub_cell)

            b_sub_all_rounded = np.round(b_precision * b_sub_all.T) / b_precision
            unique_beliefs, inv_idx = np.unique(b_sub_all_rounded, axis=0, return_inverse=True)
            # if t==2:
            #     print(b_sub_cell[0])
            #     a
            # 存到对应位置
            belief_sub[ns][t]  = unique_beliefs
            belief_ind_all[t]  = inv_idx
            # if t ==3:
            #     print(len(belief_ind_all[3]))
            #     a

            # MATLAB 中: smooth_joint_score{t} = cell(1, t)
            # 这里建一个 list 大小 t+1, 仅用 smooth_joint_score[t][0] / smooth_joint_score[t][t]
            smooth_joint_score[t]    = [None]*(t+1)
            smooth_joint_post[ns][t] = [None]*(t+1)

            #--------------------------------------------------
            # MATLAB: for tau=[1, t]
            #  1-based -> Python: for tau in [0, t]
            #--------------------------------------------------
            for tau in [0, t]:
                print(f"\n--- ns = {ns}, t = {t}, tau = {tau} ---")
                # if tau ==t:
                #      print(smooth)
                #      b_sub_all = np.vstack(b_sub_cell)
                #      print(b_sub_all)
                     
                #      b_sub_all_rounded = np.round(b_precision * b_sub_all) / b_precision
                #      unique_beliefs, inv_idx = np.unique(b_sub_all_rounded, axis=0, return_inverse=True)
                #      belief_sub[ns][t]  = unique_beliefs
                #      belief_ind_all[t]  = inv_idx
                     
                     
                # 收集各 goal_reward 的 smooth[nr, t][tau]
                # b_sub_smooth_cell = [None]*n_goal_reward
                # print(smooth.shape)
                # a
                # for nr in range(n_goal_reward):
                    # smooth= [smooth]
                    # print(smooth)
                    # print("1111111111111111111111111111111111111111111111")
                    # print(smooth[0][3])
                    # print("1111111111111111111111111111111111111111111111")
                    # print(smooth[0][3][0])
                    # a
                #     if t == 0:
                #         cell_val = smooth[nr][t]
                #     else:
                #         cell_val = smooth[nr][t][tau]
                    
                #     b_sub_smooth_cell[nr] = np.atleast_1d(cell_val)  # 确保为 1D 数组
                #     # if t==3 and tau ==3:
                #     #     print(b_sub_smooth_cell[nr])
                #     #     a
                # b_sub_smooth_list = [arr for arr in b_sub_smooth_cell]
                # # if t==3 and tau==0:
                #     # print(b_sub_smooth_cell[1])
                #     # a
                # # 将这些拼成一维
                # b_sub_smooth_all  = np.hstack(b_sub_smooth_list) 
                print(f"Processing tau = {tau+1} for t = {t+1} in scenario {ns+1}\n")
                
                # b_sub_smooth_cell{nr} = smooth{nr, t}{tau}
                # 在 Python 中 -> smooth[nr][t][tau]
                b_sub_smooth_cell = []
                for nr in range(n_goal_reward):
                    # 这里要确保 smooth[nr][t] 是一个 list，并且 smooth[nr][t][tau] 也是数值或数组
                    temp = smooth[nr][t][tau]
                    if t == 0:
                         temp = smooth[nr][t]
                    elif t == tau and t!= 0:
                         temp = [smooth[nr][t][tau]]   
                    else:
                         temp = temp
                    temp = np.asarray(temp).reshape(-1)
                    b_sub_smooth_cell.append(temp)
                # 再拼成一个整体
                b_sub_smooth_all = np.concatenate(b_sub_smooth_cell, axis=0)
                # if t==1:
                #     print(b_sub_smooth_cell[0])
                #     print(len(b_sub_smooth_cell))
                #     a
                #     print(b_sub_smooth_all)
                #     print(len(b_sub_smooth_all[0]))
                #     a
                # 若维度不是 (N,) 则需要再 flatten()

                # 计算分块大小
                # def safe_length(cell):
                #     try:
                #         # 如果 cell 是一个数组、列表、字符串等，可以计算长度
                #         return len(cell)
                #     except TypeError:
                #         # 如果 cell 是 float 或其他不支持 len() 的类型，则认为“长度”为 1
                #         return 1

                # n_b_sub_smooth_reward = [safe_length(cell) for cell in b_sub_smooth_cell]

                # b_sub_reward_smooth_ind = np.concatenate(([0], np.cumsum(n_b_sub_smooth_reward)))
                # b_sub_smooth_all_list = []
                # for c in b_sub_smooth_cell:
                #     # 若 c=None 或不是 np.ndarray，就先转成至少1维的 numpy 数组:
                #     if c is None:
                #         c = np.array([])
                #     elif not isinstance(c, np.ndarray):
                #         c = np.atleast_1d(c)

                #     # 把 c 拉平（flatten），收集到列表里
                #     b_sub_smooth_all_list.append(c.flatten())

                # # 现在，每个单元都是 1D array，大小 = arr.size
                # n_b_sub_smooth_reward = [arr.size for arr in b_sub_smooth_all_list]
                n_b_sub_smooth_reward = [len(x) for x in b_sub_smooth_cell]
                # if t==3 and tau ==3:
                #     print(b_sub_smooth_cell[2])
                #     a
                
                # 然后把它们拼起来
                # b_sub_smooth_all = np.hstack(b_sub_smooth_all_list)

                # # 再计算分块索引
                # b_sub_reward_smooth_ind = np.concatenate(
                #     ([0], np.cumsum(n_b_sub_smooth_reward))
                # )
                b_sub_reward_smooth_ind = np.concatenate(
                    ([0], np.cumsum(n_b_sub_smooth_reward))
                )
                # n_b_sub_smooth_all = b_sub_smooth_all.size
                # joint_smooth_reward_ind = np.zeros(n_b_sub_smooth_all, dtype=int)
                joint_smooth_reward_ind = np.zeros((b_sub_smooth_all.shape[0],), dtype=int)
                for nr in range(n_goal_reward):
                    start_idx = b_sub_reward_smooth_ind[nr]
                    end_idx   = b_sub_reward_smooth_ind[nr+1]
                    # MATLAB 里: joint_smooth_reward_ind(1, indices) = nr
                    # 在 Python 我们设置 nr 到对应段
                    joint_smooth_reward_ind[int(start_idx):int(end_idx)] = nr

                n_smooth_belief_sub = belief_sub[ns][tau].shape[0]

                # # 给每段标记 reward_idx
                # for nr in range(n_goal_reward):
                #     start_ = b_sub_reward_smooth_ind[nr]
                #     end_   = b_sub_reward_smooth_ind[nr+1]
                #     joint_smooth_reward_ind[start_:end_] = nr

                # 初始化临时得分 (n_goal_reward × n_smooth_belief_sub)
                # tmp_score = np.full((n_goal_reward, n_smooth_belief_sub), -np.inf)
                tmp_score = -np.inf * np.ones((n_goal_reward, n_smooth_belief_sub))
                # print("n_goal_reward =", n_goal_reward)
                # print("n_smooth_belief_sub =", n_smooth_belief_sub)
                # print("tmp_score.shape =", tmp_score.shape)
                # a
                print("tmp_score (初始):", tmp_score)

            
                
                for nb in range(n_smooth_belief_sub):
                    # print(belief_ind_all )
                    # a
                    reward_belief_score_ind = np.where(belief_ind_all[tau] == nb)[0]
                    # if t==3 and tau ==3:
                    #     print(reward_belief_score_ind)
                    #     print(len(reward_belief_score_ind))
                    #     print(b_sub_smooth_all)
                    #     a
                    tmp_score[joint_smooth_reward_ind[reward_belief_score_ind], nb] = b_sub_smooth_all[reward_belief_score_ind]
                    
                    # try:
                    #     tmp_score[joint_smooth_reward_ind[reward_belief_score_ind], nb] = b_sub_smooth_all[reward_belief_score_ind]
                    #     if t==3 and tau==3:
                    #         print("!11111")
                    #         # print(tmp_score[joint_smooth_reward_ind[reward_belief_score_ind], nb])
                    #         a

                    # except Exception as e:
                    #     print("发生错误:", e)
                    #     # b_sub_all_rounded = np.round(b_precision * b_sub_all.T) / b_precision
                    #     np.set_printoptions(threshold=np.inf)
                    #     print(reward_belief_score_ind)
                    #     print(len(b_sub_smooth_all))
                        
                    #     print(b_precision)
                    #     print(inv_idx)
                    #     print(belief_ind_all[2])
                    #     print(t, tau, nb)
                    #     # 根据需要，可以选择中断程序或重新抛出异常
                    #     raise
                print("tmp_score 更新后:", tmp_score)
                # if t==3 and tau==3:
                #         print("!11111")
                #         print(tmp_score[joint_smooth_reward_ind[reward_belief_score_ind], nb])
                #         a

                # 存到 smooth_joint_score 与 smooth_joint_post
                smooth_joint_score[t][tau] = tmp_score

                # 归一化（log-sum-exp）
                offset = logsumexp(tmp_score.ravel())
                print("offset (logsumexp):", offset)
                
                smooth_joint_post[ns][t][tau] = tmp_score - offset
                print(smooth_joint_post[ns][t][tau])
                
                # if t==0 and tau==0:
                #     print(smooth_joint_post[ns][t][tau])
                #     a

                # if t == 1:
                #     print(b_sub_smooth_all)
                #     print(len(b_sub_smooth_all))
                #     a
        print("qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq")
        # print(smooth_joint_post) 
        # a   

        #--------------------------------------------------
        # 计算边际推断 (marginal)
        #   belief_marg[ns] = zeros(n_worlds,   path_len)
        #   reward_marg[ns] = zeros(n_goal_obj, path_len)
        #--------------------------------------------------
       
        belief_marg[ns] = np.zeros((n_worlds,   path_len))
        reward_marg[ns] = np.zeros((n_goal_obj, path_len))
        print(f"belief_marg[{ns}] 初始化:", belief_marg[ns])
        print(f"reward_marg[{ns}] 初始化:", reward_marg[ns])
        for t in range(path_len):
            print(f"\n--- 计算边际推断 ns = {ns}, t = {t} ---")

            # 对应 MATLAB: smooth_joint_post{ns}{t}{1}, smooth_joint_post{ns}{t}{t}
            # 在 Python 里就是 smooth_joint_post[ns][t][0], smooth_joint_post[ns][t][t]
            smooth_joint_post_marg = np.exp(smooth_joint_post[ns][t][0])
            # print(smooth_joint_post[ns][t][0].shape)
            a
            fwd_joint_post_marg    = np.exp(smooth_joint_post[ns][t][t])
            print(len(smooth_joint_post))
            print(smooth_joint_post_marg.shape)
            print(fwd_joint_post_marg)
            a
            # sum over reward
            smooth_belief_post_marg = np.sum(smooth_joint_post_marg, axis=0)
            # sum over belief
            reward_post_marg        = np.sum(fwd_joint_post_marg,    axis=1)
            print("smooth_belief_post_marg shape:", smooth_belief_post_marg.shape)
            print("belief_sub[ns][0] shape:", belief_sub[ns][0].shape)
            belief_marg[ns][:, t] = (smooth_belief_post_marg @ belief_sub[ns][0]).T

            print(f'Updated belief_marg[{ns}][:, {t}]:')
            print(belief_marg[ns][:, t])
            print(f'Size of belief_marg[{ns}][:, {t}]: {belief_marg[ns][:, t].shape}\n')

            # 更新 reward_marg 和打印相关信息
            # MATLAB: reward_marg{ns}(:, t) = G' * reward_post_marg;
            # Python 对应：
            reward_marg[ns][:, t] = G.T @ reward_post_marg

            print(f'Updated reward_marg[{ns}][:, {t}]:')
            print(reward_marg[ns][:, t])
            print(f'Size of reward_marg[{ns}][:, {t}]: {reward_marg[ns][:, t].shape}\n')
            # # 根据你自己需求，以下只是示例
            # # belief_sub[ns][0] 是 (n_b_sub_..., 3) ？
            # if belief_sub[ns][0].ndim == 2:
            #     belief_marg[ns][:, t] = smooth_belief_post_marg @ belief_sub[ns][0]

            # # 同理对 reward
            # if G.shape[1] == n_goal_obj:
            #     reward_marg[ns][:, t] = G.T @ reward_post_marg

    #--------------------------------------------------
    # 最终得到 desire_model, belief_model (假设各是 3×n_scenario)
    #--------------------------------------------------
    # 如果你有 n_worlds=3, n_goal_obj=3，
    # 就可以把最后一列拿来当结果
    desire_model = np.zeros((3, n_scenario))
    belief_model = np.zeros((3, n_scenario))

    for ns in range(1):#n_scenario
        desire_model[:, ns] = reward_marg[ns][:, -1]
        belief_model[:, ns] = belief_marg[ns][:, -1]

    #--------------------------------------------------
    # 如果需要分组 (group_conds)
    #--------------------------------------------------
    # group_inds = group_conds(False)
    # n_group = len(group_inds)
    # desire_model_group      = np.zeros((3, n_group))
    # belief_model_group      = np.zeros((3, n_group))
    # desire_model_group_se   = np.zeros((3, n_group))
    # belief_model_group_se   = np.zeros((3, n_group))
    #
    # for g in range(n_group):
    #     idx_list = group_inds[g]  # 这里就是一串场景索引
    #     sub_desire = desire_model[:, idx_list]
    #     sub_belief = belief_model[:, idx_list]
    #     desire_model_group[:, g] = np.mean(sub_desire, axis=1)
    #     belief_model_group[:, g] = np.mean(sub_belief, axis=1)
    #     desire_model_group_se[:, g] = np.std(sub_desire, axis=1, ddof=1) / np.sqrt(len(idx_list))
    #     belief_model_group_se[:, g] = np.std(sub_belief, axis=1, ddof=1) / np.sqrt(len(idx_list))

    print("全部 0-based 的处理完成！")

    return {
        'belief_sub':        belief_sub,
        'smooth_joint_post': smooth_joint_post,
        'belief_marg':       belief_marg,
        'reward_marg':       reward_marg,
        'desire_model':      desire_model,
        'belief_model':      belief_model,
        # 如果做了分组，也可以一并 return
        # 'desire_model_group': desire_model_group,
        # 'belief_model_group': belief_model_group,
        # 'desire_model_group_se': desire_model_group_se,
        # 'belief_model_group_se': belief_model_group_se
    }
