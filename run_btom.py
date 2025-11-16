import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

def run_btom():
    
    # --------------------------------------------
    # 1) 原有的主流程（可保持不变或略加修改）
    # --------------------------------------------
    
    # beta_score_values = np.arange(0.5, 10.00, 0.5)
    beta_score_values = [0.5]  # 仅作为示例，测试一个 beta
    
    # ... 这里省略了你原先的btom_solve_momdps、btom_score_scenarios等调用 ...
    # 假设我们已经在 result/btom_results_complete.mat 里
    # 得到整合好的 belief_model / desire_model 等
    
    # --------------------------------------------
    # 2) 加载整合后的结果
    # --------------------------------------------
    final_data = loadmat('result/btom_results_complete.mat')
    
    belief_model_all = final_data['belief_model']         # shape: (3, 78, n_beta)
    desire_model_all = final_data['desire_model']         # shape: (3, 78, n_beta)
    beta_score_values_loaded = final_data['beta_score_values'].flatten()
    
    # 如果只存了一个 beta，通常 n_beta=1
    # 若有多个 beta，可以选择想要可视化的下标
    bi = 0  # 这里假设只看第0个(即 beta=0.5)
    
    # --------------------------------------------
    # 3) 对每个场景逐一绘图并显示
    # --------------------------------------------
    
    # belief_model_all 维度解释: [3, 78, n_beta]
    #   - 3 表示可能是3种belief状态(比如对应3种卡车/世界)
    #   - 78 表示场景数量(如Exp.1是73或78个场景)
    # desire_model_all 同理
    
    n_scenarios = belief_model_all.shape[1]  # 78
    # 场景的下标在Python里是 0 ~ 77
    
    # 根据第 bi 个 beta_value
    beta_value = beta_score_values_loaded[bi]  
    print(f"可视化 beta = {beta_value}")
    
    for ns in range(n_scenarios):
        # 提取该场景下的3种belief后验概率 & 3种desire后验概率
        belief_vec = belief_model_all[:, ns, bi]   # 3D -> shape=(3,)
        desire_vec = desire_model_all[:, ns, bi]   # shape=(3,)
        
        # 创建图
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        
        # --- 左图: Belief ---
        axes[0].bar(range(len(belief_vec)), belief_vec, color='skyblue')
        axes[0].set_title(f"Scenario {ns+1} - Belief (beta={beta_value})")
        axes[0].set_xlabel("Belief State Index")
        axes[0].set_ylabel("Probability")
        axes[0].set_ylim([0, 1])  # 如果是概率
        
        # --- 右图: Desire ---
        axes[1].bar(range(len(desire_vec)), desire_vec, color='salmon')
        axes[1].set_title(f"Scenario {ns+1} - Desire (beta={beta_value})")
        axes[1].set_xlabel("Desire State Index")
        axes[1].set_ylabel("Probability")
        axes[1].set_ylim([0, 1])  # 如果是概率
        
        plt.tight_layout()
        plt.savefig(f"result/scenario_{ns+1}_beta_{beta_value}.png")
        plt.close(fig)
        # 如果场景数较多，不想一次弹 78 个窗口，可加 plt.close(fig) 或改成自动保存图片
    
    # 至此，每个场景都输出了一个图，左边是信念后验，右边是目标后验

if __name__ == "__main__":
    run_btom()
