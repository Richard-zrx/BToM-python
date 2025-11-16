import numpy as np
from scipy.special import logsumexp
from .barycentric_coord import barycentric_coord
from .sub2indv import sub2indv
from .ind2subv import ind2subv

def score_momdp_path(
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
    直接对应你提供的 Matlab 函数score_momdp_path(), 
    在关键位置插入 print() 全面打印主要变量的示例。
    !!! 若数据量非常大，可能打印输出会很庞大，请酌情调整 !!!
    """

    path_len = len(c_ind_seq)
    n_world = w_trans.shape[0]
    n_b_sub, n_c_sub = s_dim[0], s_dim[1]
    n_action = Q.shape[1]
    n_obs = obs_dist.shape[0]
    n_b_sub0 = b_sub0.shape[1]

    # 初始化若干 list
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

    # ==== initialize belief ====
    o_score1 = obs_dist[:, c_ind_seq[0], :].T  # shape (n_world, n_obs)

    o_score2 = o_score1[w_ind0, :]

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
        fwd_t[bi] = b_sub0_prior[0, bi]

    # ==== forward loop ====
    for t in range(path_len):
        fwd_all = np.array(fwd_t, dtype=float)  # shape (n_b_sub0,)

        b_all_list = [x for x in b_t if x is not None and x.size > 0]
        if b_all_list:
            b_all = np.hstack(b_all_list)
        else:
            b_all = np.zeros((n_world,0))

        o_all_list = [x for x in o_t if x is not None and x.size > 0]
        if o_all_list:
            o_all = np.hstack(o_all_list)
        else:
            o_all = np.array([], dtype=int)

        # 有效索引
        fwd_all_valid_ind = np.where(~np.isinf(fwd_all))[0]

        fwd_all_valid = fwd_all[fwd_all_valid_ind]

        b_all_valid = b_all[:, fwd_all_valid_ind]

        if o_all.size > 0:
            o_ind[t] = o_all[fwd_all_valid_ind]
        else:
            o_ind[t] = np.array([], dtype=int)

        # 计算 unique
        b_all_valid_rounded = np.round(b_precision * b_all_valid.T)/b_precision

        b_sub_unique_unnormalized, _, inv_idx = np.unique(
            b_all_valid_rounded, axis=0, return_index=True, return_inverse=True
        )

        b_ind[t] = inv_idx
        n_b = b_sub_unique_unnormalized.shape[0]
        b_sub_un_t_T = b_sub_unique_unnormalized.T  # shape (n_world, n_b)
        sums = b_sub_un_t_T.sum(axis=0, keepdims=True)

        b_sub_unique[t] = b_sub_un_t_T / sums  # shape (n_world, n_b)

        fwd[t] = np.zeros(n_b)
        for bi in range(n_b):
            mask = (inv_idx == bi)
            val = logsumexp(fwd_all_valid[mask])
            fwd[t][bi] = val

        # 处理 trans_unique (若 t>0)
        if t > 0:
            if t ==2:
                a
            b_prev_all = np.hstack(b_prev_t)
            a_all = np.hstack(a_t)
            trans_all = np.hstack(trans_t)

            b_prev[t-1] = b_prev_all[fwd_all_valid_ind]
            a_ind[t-1] = a_all[fwd_all_valid_ind]
            trans[t-1] = trans_all[fwd_all_valid_ind]

            n_b_prev = b_sub_unique[t-1].shape[1]
            trans_unique[t-1] = np.zeros((n_b, n_b_prev))
            for np_ in range(n_b_prev):
                for nt_ in range(n_b):
                    mask2 = (b_prev[t-1] == np_) & (b_ind[t] == nt_)
                    trans_unique[t-1][nt_, np_] = np.sum(np.exp(trans[t-1][mask2]))

        # 若已经到达最后一层就退出
        if t == path_len - 1:
            break

        # 否则准备下一时刻的数据
        b_t = [None]*n_b
        trans_t = [None]*n_b
        fwd_t = [None]*n_b
        o_t = [None]*n_b
        a_t = [None]*n_b
        b_prev_t = [None]*n_b

        c_score1 = c_trans[c_ind_seq[t+1], c_ind_seq[t], :, :]
        c_score2 = c_score1[w_ind0, :]

        o_score1 = obs_dist[:, c_ind_seq[t+1], :]
        o_score1_T = o_score1.T
        c_score1_reshaped = c_score1.reshape(n_world, 1, n_action)
        co_score1 = (o_score1_T[:, :, np.newaxis]) * np.repeat(c_score1_reshaped, n_obs, axis=1)

        co_score2 = co_score1[w_ind0, :, :]

        w_pred1 = w_trans @ b_sub_unique[t]

        filter_list[t] = np.zeros(n_b)

        for bi in range(n_b):
            b_next = co_score1 * w_pred1[:, bi][:, np.newaxis, np.newaxis]

            b_next_sum = b_next.sum(axis=0)

            b_next_ind = np.where(b_next_sum > 0)

            if len(b_next_ind[0])>0:
                n_b_next = b_next_ind[0].size
                b_next_slice = b_next[:, b_next_ind[0], b_next_ind[1]]
                sums_ = b_next_sum[b_next_ind[0], b_next_ind[1]]
                b_next_norm = b_next_slice / sums_[np.newaxis, :]

                b_t[bi] = b_next_norm
                o_t[bi] = b_next_ind[0]
                a_t[bi] = b_next_ind[1]
                b_prev_t[bi] = np.full(n_b_next, bi, dtype=int)

                # 调用policy_b_sub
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
                # 如果没有候选，就空
                b_t[bi] = np.array([])
                o_t[bi] = np.array([], dtype=int)
                a_t[bi] = np.array([], dtype=int)
                b_prev_t[bi] = np.array([], dtype=int)
                trans_t[bi] = np.array([])
                fwd_t[bi] = np.array([])  
    # ==== backward loop ====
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
                    sum_ = trans[t][bi_index] + bwd[T][t+1][ b_ind[t+1][bi_index] ]
                    bwd[T][t][bi] = logsumexp(sum_)
            smooth[T][t] = fwd[t] + bwd[T][t]

    return (b_sub_unique,
            b_ind,
            fwd,
            bwd,
            filter_list,
            smooth,
            trans_unique,
            o_ind,
            a_ind)


def policy_b_sub(b_sub, c_ind, Q, beta, s_dim, b_to_g, g_to_b):
    neighbor_g_ind, lambda_ = barycentric_coord(b_sub.reshape(-1,1), b_to_g)

    g_ind_valid = (neighbor_g_ind>0)
    neighbor_g_ind = neighbor_g_ind[g_ind_valid]
    lambda_ = lambda_[g_ind_valid]

    neighbor_g_ind = neighbor_g_ind.astype(int) - 1

    neighbor_b_ind = g_to_b[neighbor_g_ind]

    b_ind_valid = (neighbor_b_ind>0)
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
    # 生成 0-based 线性下标：0,1,...,total-1
    indices = np.arange(total)
    # 生成 Q_dim 下所有下标组合，返回 shape (3, total)
    indices +=1
    Q_sub_inds = ind2subv(Q_dim, indices).T - 1

    # 构造 Q_sub:
    # 第一行：利用 Q_sub_inds[0, :] 作为 neighbor_b_ind 的索引
    Q_sub_0 = neighbor_b_ind[ Q_sub_inds[0, :] ]   # shape (total,)
    # 第二行：固定为 c_ind
    Q_sub_1 = np.full(Q_sub_0.shape, c_ind, dtype=int)
    # 第三行：动作维度：利用 Q_sub_inds[1, :]
    Q_sub_2 = Q_sub_inds[1, :] + 1

    # 堆叠成 Q_sub, shape (3, total)
    Q_sub = np.vstack([Q_sub_0, Q_sub_1, Q_sub_2])
    # 原始 Q 的完整形状为 (s_dim[0], s_dim[1], n_action)，也即 (28,76,n_action)
    full_shape = (s_dim[0], s_dim[1], n_action)

    # 利用 sub2indv 将 Q_sub 转换为线性下标（0-based）
    Q_ind = sub2indv(full_shape, Q_sub)

    # 将 Q 转换为平坦数组，并从中取出对应元素，再 reshape 为 (n_neighbor, n_action)
    Q_flat = np.array(Q.flatten('F'))
    Q_neighbors = Q_flat[Q_ind].reshape(n_neighbor, n_action, order='F')

    # Weighted sum using lambda
    Q_s = np.dot(lambda_, Q_neighbors)

    # Compute policy
    if np.isinf(beta):
        policy = np.zeros_like(Q_s)
        policy[Q_s == np.max(Q_s)] = 1
    else:
        policy = np.exp(beta * (Q_s - np.max(Q_s)))

    policy /= np.sum(policy)
    return policy
