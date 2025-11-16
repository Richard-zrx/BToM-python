import os
import numpy as np
import scipy.io
from .config import *  # Import custom configurations
from model import *    # Import custom model functions
from utils import convert_mat_data, length  # Import utilities

def btom_score_scenarios(beta_score):
    """
    Main function to score scenarios using the MOMDP solver.
    Parameters:
        beta_score: Scalar value used for scoring.
    """

    # Load stimuli and scenario data
    data = scipy.io.loadmat('data/stimuli.mat', simplify_cells=True)
    worlds = convert_mat_data(data['worlds'])
    scenario = convert_mat_data(data['scenario'])
    n_scenario = len(scenario)
    
    # Handle visibility settings
    if visilibity:
        obs_dist = [None] * len(worlds)
    else:
        obs_data = scipy.io.loadmat('data/visilibity/observation_distribution.mat', simplify_cells=True)
        obs_dist = np.array(convert_mat_data(obs_data['obs_dist']))
    
    # Process each scenario
    for ns in range(n_scenario):
        
        # Extract conditions
        nw = scenario[ns]['condition'][0] - 1  # 索引从0开始
        n_world = len(worlds[nw])
        wi = scenario[ns]['condition'][1] - 1  # 索引从0开始
        
        # Initialize MOMDP components
        loaddir = f'output/solve_momdps/worlds{nw + 1}'
        
        goal_reward = create_goal_reward(worlds[nw], n_reward_grid)
        n_goal_reward = goal_reward.shape[0]
        
        c_trans, c_sub, is_c_ind_valid = create_coord_trans(worlds[nw], action, move_noise)
        
        if visilibity:
            obs_dist[nw] = create_obs_dist(worlds[nw], c_sub, is_c_ind_valid, obs_noise)
        
        w_trans = np.eye(n_world)  # Identity matrix for world transitions
        
        # Create belief state components
        s_sub, s_dim, b_sub, b_sub_to_g_sub, g_ind_to_b_ind = create_belief_state(is_c_ind_valid, n_belief_grid)
        
        s_trans, s_trans_ind = create_belief_state_sptrans(
            s_dim, s_sub, w_trans, c_trans, obs_dist[nw], b_sub, b_sub_to_g_sub, g_ind_to_b_ind
        )
        
        mdp_options = {'trans_ind': s_trans_ind}
        
        # Initialize prior belief state
        b_sub0 = b_sub * (1 - b_sub_space) + (b_sub_space / n_world)
        b_sub0_prior = np.zeros((1, b_sub0.shape[1]))
        
        # Score each goal reward
        for ng in range(n_goal_reward):
            
            value_file = os.path.join(loaddir, f'value{ng + 1:03d}.mat')
            value_data = scipy.io.loadmat(value_file, simplify_cells=True)
            Q, V = value_data['Q'], value_data['V']
            
            # Create directory for saving results
            savedir = f'output/score_scenarios/scenario{ns + 1:02d}'
            os.makedirs(savedir, exist_ok=True)
            
            # 评分 MOMDP 路径

            # 捕获整个返回字典
            # 评分函数返回后：results 包含了所有键
            results = score_momdp_path2(
                scenario[ns]['path'], wi, b_sub0, b_sub0_prior, Q, V, beta_score,
                s_dim, w_trans, c_trans, obs_dist[nw], b_sub_to_g_sub, g_ind_to_b_ind, b_precision
            )

            save_dict = {}

            # 对每个你想存的关键字，都转成 object array
            b_sub_unique_list = results['b_sub_unique']  # 这是一个长度为 path_len 的列表，每个元素 shape 不同
            n_items = len(b_sub_unique_list)

            # 1) 先建一个一维空的object数组，长度为 n_items
            b_sub_unique_obj = np.empty(n_items, dtype=object)

            # 2) 逐个塞进去
            for i, arr in enumerate(b_sub_unique_list):
                b_sub_unique_obj[i] = arr

            # 3) 放到要保存的字典中
            save_dict['b_sub_unique'] = b_sub_unique_obj

            save_dict['fwd']          = np.array(results['fwd'], dtype=object)
            save_dict['smooth']       = np.array(results['smooth'], dtype=object)

            # 将这个字典直接用 savemat 保存
            filename = f"{savedir}/score{ng + 1:03d}.mat"
            scipy.io.savemat(filename, save_dict)
