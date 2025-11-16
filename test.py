import numpy as np

from btom import btom_solve_momdps, btom_score_scenarios, btom_results
import os
import matplotlib.pyplot as plt
from scipy.io import savemat, loadmat

def run_btom():
    
    # beta_score_values = np.array([0.5])  
    # # 如果需要多个值, 可以用:
    beta_score_values = np.arange(0.5, 10.00, 0.5)
    beta_score_values = [0.5]
    n_beta_score = len(beta_score_values)
    for beta_score in beta_score_values:
        print(beta_score)
        # btom_solve_momdps(beta_score)
        # btom_score_scenarios(beta_score)
        belief_model, desire_model, belief_model_group, desire_model_group = btom_results()
        # 保存为 .mat 文件(与 MATLAB 兼容)
        savemat(f'result/btom_results{beta_score:.1f}.mat', {
            'belief_model': belief_model,
            'desire_model': desire_model,
            'belief_model_group': belief_model_group,
            'desire_model_group': desire_model_group
        })
        
    #------------------------------
    # 2) 将所有结果整合到一个三维数组中并保存
    #------------------------------
    # 这里根据 MATLAB 代码预设的尺寸进行初始化
    belief_model_all = np.zeros((3, 78, n_beta_score))
    desire_model_all = np.zeros((3, 78, n_beta_score))
    belief_model_group_all = np.zeros((3, 7, n_beta_score))
    desire_model_group_all = np.zeros((3, 7, n_beta_score))

    # 循环加载刚才保存的各个 beta_score 数据
    for i, beta_score in enumerate(beta_score_values):
        data = loadmat(f'result/btom_results{beta_score:.1f}.mat')
        # 注意在 Python 中, loadmat 读取的字典中键值可能包含 '__header__' 等
        # 我们需要取出真正的数组数据
        belief_model_all[:, :, i] = data['belief_model']
        desire_model_all[:, :, i] = data['desire_model']
        belief_model_group_all[:, :, i] = data['belief_model_group']
        desire_model_group_all[:, :, i] = data['desire_model_group']

    # 将整合后的结果保存到一个完整的 .mat 文件中
    savemat('result/btom_results_complete.mat', {
        'belief_model': belief_model_all,
        'desire_model': desire_model_all,
        'belief_model_group': belief_model_group_all,
        'desire_model_group': desire_model_group_all,
        'beta_score_values': beta_score_values
    })
    #------------------------------
    # 3) 加载整合后的数据, 并可视化
    #------------------------------
    final_data = loadmat('result/btom_results_complete.mat')

    belief_model = final_data['belief_model']  # shape: (3, 78, n_beta_score)
    desire_model = final_data['desire_model']  # shape: (3, 78, n_beta_score)
    beta_score_values_loaded = final_data['beta_score_values'].flatten()  # 取出 1D 的 numpy 数组

    # 选择要可视化的场景, MATLAB 中场景为 1, Python 索引从 0 开始
    ns = 0  # 场景编号 (1-based)
    scenario_name = f'Scenario {ns}'

    # 选择一个 beta_score 的下标(这里是第 0 个, 对应 beta=0.5)
    bi = 0
    beta = beta_score_values_loaded[bi]

    # belief, desire 在 Python 中下标要 -1
    belief = belief_model[:, ns - 1, bi]
    desire = desire_model[:, ns - 1, bi]

    #------------------------------
    # 绘图
    #------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].bar(range(len(belief)), belief)
    axes[0].set_title(f"{scenario_name} - Belief Distribution (beta = {beta})")
    axes[0].set_xlabel("Belief State")
    axes[0].set_ylabel("Probability")
    axes[0].set_ylim([0, 1])

    axes[1].bar(range(len(desire)), desire)
    axes[1].set_title(f"{scenario_name} - Desire Distribution (beta = {beta})")
    axes[1].set_xlabel("Desire State")
    axes[1].set_ylabel("Probability")
    axes[1].set_ylim([0, 1])

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_btom()