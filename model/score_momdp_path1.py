import numpy as np
from scipy.special import logsumexp
# 请根据你本地的包结构正确导入这几个函数
from .barycentric_coord import barycentric_coord
from .sub2indv import sub2indv
from .ind2subv import ind2subv

def score_momdp_path1(
        c_ind_seq,
        w_ind0,
        b_sub0,
        b_sub0_prior,
        Q,
        V,
        beta,
        s_dim,
        w_trans,
        c_trans,
        obs_dist,
        b_sub_to_g_sub,
        g_ind_to_b_ind,
        b_precision
    ):
    """
    这是修订后的 Python 版，未改变原有逻辑，仅在关键位置添加 print() 输出各变量值，
    以便调试时查看每一步的中间变量。
    !!! 注意：如果数据量很大，print 输出会非常庞大，请酌情屏蔽部分 print !!!
    """

    # 将 c_ind_seq 统一转换为 0-based
    c_ind_seq = c_ind_seq - 1

    # ---------------- 基本参数 ----------------
    path_len = len(c_ind_seq)
    n_world = w_trans.shape[0]
    n_b_sub, n_c_sub = s_dim[0], s_dim[1]
    n_action = Q.shape[1]
    n_obs = obs_dist.shape[0]
    n_b_sub0 = b_sub0.shape[1]

    # ---------------- 初始化容器 ----------------
    b_sub_unique = [None]*path_len
    b_ind = [None]*path_len
    fwd = [None]*path_len
    bwd = [None]*path_len
    filter_list = [None]*(path_len-1)
    smooth = [None]*path_len
    trans = [None]*(path_len-1)
    trans_unique = [None]*(path_len-1)
    o_ind = [None]*path_len
    a_ind = [None]*(path_len-1)
    b_prev = [None]*(path_len-1)

    # ---------------- 时间 t = 0 的初始化 ----------------
    o_score1 = obs_dist[:, c_ind_seq[0], :].T  # shape (n_world, n_obs)
    o_score2 = o_score1[w_ind0, :].T  # shape (n_obs,) or (n_obs, x)

    # 初始化存放各候选状态的列表
    b_t = [None]*n_b_sub0
    fwd_t = [None]*n_b_sub0
    o_t = [None]*n_b_sub0

    for bi in range(n_b_sub0):
        b_next = o_score1 * b_sub0[:, bi][:, np.newaxis]  # shape (n_world, n_obs)
        b_next_sum = b_next.sum(axis=0)
        b_next_ind = np.where(b_next_sum > 0)[0]
        if b_next_ind.size > 0:
            b_next_norm = b_next[:, b_next_ind] / b_next_sum[b_next_ind][np.newaxis, :]
        else:
            b_next_norm = np.array([]).reshape(n_world, 0)
        b_t[bi] = b_next_norm
        o_t[bi] = b_next_ind
        fwd_t[bi] = b_sub0_prior[bi] if b_sub0_prior.ndim == 1 else b_sub0_prior[0, bi]

    # ---------------- forward loop ----------------
    for t in range(path_len):
        # 将 fwd_t 中可能为 None 的用 -inf 替换
        fwd_all_list = []
        for val in fwd_t:
            if val is not None and val.size > 0:
                fwd_all_list.append(val)

        if len(fwd_all_list) > 0:
            # 把所有一维数组横向拼成一个大的一维数组
            fwd_all = np.hstack(fwd_all_list)
        else:
            # 如果什么都没有，就给个空数组
            fwd_all = np.array([], dtype=float)

        # 收集 b_t 中非空的列块
        b_all_list = []
        for idx, x in enumerate(b_t):
            if x is not None and x.size > 0:
                b_all_list.append(x)
        if len(b_all_list) > 0:
            b_all = np.hstack(b_all_list)
        else:
            b_all = np.zeros((n_world, 0))

        # 收集 o_t 中非空的
        o_all_list = []
        for idx, x in enumerate(o_t):
            if x is not None and x.size > 0:
                o_all_list.append(x)
        if len(o_all_list) > 0:
            o_all = np.hstack(o_all_list)
        else:
            o_all = np.array([], dtype=int)

        # 有效索引（fwd_all 中不为 -inf 的位置）
        fwd_all_valid_ind = np.where(~np.isinf(fwd_all))[0]

        fwd_all_valid = fwd_all[fwd_all_valid_ind]
        b_all_valid = b_all[:, fwd_all_valid_ind]

        if o_all.size > 0:
            o_ind[t] = o_all[fwd_all_valid_ind]
        else:
            o_ind[t] = np.array([], dtype=int)

        # 计算 unique
        b_all_valid_rounded = np.round(b_precision * b_all_valid.T) / b_precision

        b_sub_unique_unnormalized, first_inds, inv_idx = np.unique(
            b_all_valid_rounded, axis=0, return_index=True, return_inverse=True
        )

        b_ind[t] = inv_idx
        n_b = b_sub_unique_unnormalized.shape[0]

        b_sub_un_t_T = b_sub_unique_unnormalized.T
        sums_ = b_sub_un_t_T.sum(axis=0, keepdims=True)
        b_sub_unique[t] = b_sub_un_t_T / sums_

        # 计算 fwd[t]
        cur_fwd = np.zeros(n_b)
        for bi in range(n_b):
            mask = (inv_idx == bi)
            val = logsumexp(fwd_all_valid[mask])
            cur_fwd[bi] = val
        fwd[t] = cur_fwd

        # 处理 trans_unique (若 t>0)
        if t > 0:
            b_prev_all = np.hstack(b_prev_t) if b_prev_t else np.array([], dtype=int)
            a_all = np.hstack(a_t) if a_t else np.array([], dtype=int)
            trans_all = np.hstack(trans_t) if trans_t else np.array([], dtype=float)

            b_prev[t-1] = b_prev_all[fwd_all_valid_ind]
            a_ind[t-1] = a_all[fwd_all_valid_ind]
            trans[t-1] = trans_all[fwd_all_valid_ind]

            n_b_prev = b_sub_unique[t-1].shape[1]
            trans_unique[t-1] = np.zeros((n_b, n_b_prev))
            for np_ in range(n_b_prev):
                for nt_ in range(n_b):
                    mask2 = (b_prev[t-1] == np_) & (b_ind[t] == nt_)
                    trans_unique[t-1][nt_, np_] = np.sum(np.exp(trans[t-1][mask2]))

        if t == path_len - 1:
            break

        # 准备下一时刻数据
        b_t = [None]*n_b
        trans_t = [None]*n_b
        fwd_t = [None]*n_b
        o_t = [None]*n_b
        a_t = [None]*n_b
        b_prev_t = [None]*n_b

        c_score1 = c_trans[c_ind_seq[t+1], c_ind_seq[t], :, :]
        c_score2 = c_score1[w_ind0, :]

        o_score1 = obs_dist[:, c_ind_seq[t+1], :]
        o_score1_T = o_score1.T  # shape (n_world, n_obs)

        c_score1_reshaped = c_score1.reshape(n_world, 1, n_action)
        co_score1 = o_score1_T[:, :, np.newaxis] * np.repeat(c_score1_reshaped, n_obs, axis=1)
        co_score2 = co_score1[w_ind0, :, :]

        w_pred1 = w_trans @ b_sub_unique[t]

        filter_list[t] = np.zeros(n_b)

        # 遍历每个 bi 计算转移
        for bi in range(n_b):
            b_next = co_score1 * w_pred1[:, bi][:, np.newaxis, np.newaxis]
            b_next_sum = b_next.sum(axis=0)
            b_next_ind = np.where(b_next_sum > 0)
            if len(b_next_ind[0]) > 0:
                b_next_slice = b_next[:, b_next_ind[0], b_next_ind[1]]
                sums_ = b_next_sum[b_next_ind[0], b_next_ind[1]]
                b_next_norm = b_next_slice / sums_[np.newaxis, :]
                b_t[bi] = b_next_norm
                o_t[bi] = b_next_ind[0]
                a_t[bi] = b_next_ind[1]
                b_prev_t[bi] = np.full(b_next_ind[0].size, bi, dtype=int)

                # 调用策略函数
                policy_bi = policy_b_sub(
                    b_sub_unique[t][:, bi],
                    c_ind_seq[t],
                    Q,
                    beta,
                    s_dim,
                    b_sub_to_g_sub,
                    g_ind_to_b_ind
                )
                filter_list[t][bi] = np.log(policy_bi @ c_score2) + fwd[t][bi]
                b_next_score = co_score2 * policy_bi[np.newaxis, :]
                trans_vals = np.log(b_next_score[b_next_ind])
                trans_t[bi] = trans_vals
                fwd_t[bi] = trans_vals + fwd[t][bi]
            else:
                b_t[bi] = np.array([])
                o_t[bi] = np.array([], dtype=int)
                a_t[bi] = np.array([], dtype=int)
                b_prev_t[bi] = np.array([], dtype=int)
                trans_t[bi] = np.array([])
                fwd_t[bi] = np.array([])  

    # ---------------- backward loop ----------------
    for T in range(path_len-1, -1, -1):
        bwd[T] = [None]*(T+1)
        smooth[T] = [None]*(T+1)
        bwd[T][T] = np.zeros_like(fwd[T])
        smooth[T][T] = fwd[T] + bwd[T][T]
        for t in range(T-1, -1, -1):
            n_b_ = b_sub_unique[t].shape[1]
            bwd[T][t] = np.full((n_b_,), -np.inf)

            for bi in range(n_b_):
                bi_index = (b_prev[t] == bi)
                if np.any(bi_index):
                    sum_ = trans[t][bi_index] + bwd[T][t+1][b_ind[t+1][bi_index]]
                    bwd[T][t][bi] = logsumexp(sum_)
            smooth[T][t] = fwd[t] + bwd[T][t]

    return {
        'b_sub_unique': b_sub_unique,
        'b_ind': b_ind,
        'fwd': fwd,
        'bwd': bwd,
        'filter_list': filter_list,
        'smooth': smooth,
        'trans_unique': trans_unique,
        'o_ind': o_ind,
        'a_ind': a_ind
    }

def policy_b_sub(b_sub, c_ind, Q, beta, s_dim, b_to_g, g_to_b):
    neighbor_g_ind, lambda_ = barycentric_coord(b_sub.reshape(-1, 1), b_to_g)

    g_ind_valid = (neighbor_g_ind > 0)
    neighbor_g_ind = neighbor_g_ind[g_ind_valid]
    lambda_ = lambda_[g_ind_valid]

    # 取整后转换为 0-based
    neighbor_g_ind = neighbor_g_ind.astype(int) - 1

    neighbor_b_ind = g_to_b[neighbor_g_ind]

    b_ind_valid = (neighbor_b_ind > 0)
    neighbor_b_ind = neighbor_b_ind[b_ind_valid]
    lambda_ = lambda_[b_ind_valid]

    n_neighbor = len(neighbor_b_ind)
    if n_neighbor == 0:
        raise ValueError("policy_b_sub() -- no valid neighbor_b_ind, possibly numerical error")

    if Q.ndim == 2:
        n_action = Q.shape[1]
    elif Q.ndim == 3:
        n_action = Q.shape[2]

    Q_dim = (n_neighbor, n_action, 1)

    total = np.prod(Q_dim)  # 应为 n_neighbor * n_action * 1
    indices = np.arange(total)
    indices += 1  # 模拟 1-based
    Q_sub_inds = ind2subv(Q_dim, indices).T - 1

    # 构造 Q_sub，下标行分别为 neighbor_b_ind, 固定 c_ind, 以及动作下标（加1恢复1-based对应关系）
    Q_sub_0 = neighbor_b_ind[Q_sub_inds[0, :]]
    Q_sub_1 = np.full(Q_sub_0.shape, c_ind, dtype=int)
    Q_sub_2 = Q_sub_inds[1, :] + 1
    Q_sub = np.vstack([Q_sub_0, Q_sub_1, Q_sub_2])

    full_shape = (s_dim[0], s_dim[1], n_action)

    Q_ind = sub2indv(full_shape, Q_sub)

    Q_flat = np.array(Q.flatten('F'))
    Q_neighbors = Q_flat[Q_ind].reshape(n_neighbor, n_action, order='F')

    Q_s = np.dot(lambda_, Q_neighbors)

    if np.isinf(beta):
        policy = np.zeros_like(Q_s)
        policy[Q_s == np.max(Q_s)] = 1
    else:
        policy = np.exp(beta * (Q_s - np.max(Q_s)))
    policy /= np.sum(policy)
    return policy
