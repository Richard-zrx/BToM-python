import numpy as np
from scipy.special import logsumexp

from .barycentric_coord import barycentric_coord
from .ind2subv import ind2subv
# 不再 reshape Q，所以不需要 sub2indv_0base_fortran_3d

def score_momdp_path2(
        c_ind_seq,      # 路径索引，可能是1-based，也可能包含0
        w_ind0,         # 0-based
        b_sub0,         # shape (n_world, n_b_sub0)
        b_sub0_prior,   # shape (1, n_b_sub0)
        Q,              # shape (n_b_sub*n_c_sub, n_action) => e.g. (2128, 6)
        V,              # unused
        beta,
        s_dim,          # s_dim=[n_b_sub, n_c_sub], e.g. [28,76]
        w_trans,        # (n_world, n_world)
        c_trans,        # (n_c_sub, n_c_sub, n_world, n_action)
        obs_dist,       # (n_obs, n_c_sub, n_world)
        b_sub_to_g_sub, # shape?
        g_ind_to_b_ind, # shape?
        b_precision
    ):
    # 如果你想只在 c_ind_seq>=1 时做 -1，否则保留原状，可按需写：
    c_min = c_ind_seq.min()
    if c_min >= 1:
        # 说明 c_ind_seq 全>=1 => 做一次性 -1 => 0-based
        c_ind_seq = c_ind_seq - 1
    # else: 已经是0-based 或含0 => 不再盲目-1

    path_len = len(c_ind_seq)
    n_world = w_trans.shape[0]
    n_b_sub, n_c_sub = s_dim[0], s_dim[1]
    # 这里 Q 是 (n_b_sub*n_c_sub, n_action) => shape e.g. (2128, 6)
    n_action = Q.shape[1]
    n_obs = obs_dist.shape[0]
    n_b_sub0 = b_sub0.shape[1]

    # 容器
    b_sub_unique = [None] * path_len
    b_ind = [None] * path_len
    fwd = [None] * path_len
    bwd = [None] * path_len
    filter_list = [None] * (path_len - 1)
    smooth = [None] * path_len
    trans = [None] * (path_len - 1)
    trans_unique = [None] * (path_len - 1)
    o_ind = [None] * path_len
    a_ind = [None] * (path_len - 1)
    b_prev = [None] * (path_len - 1)

    # 初始化 (t=0)
    # obs_dist: (n_obs, n_c_sub, n_world)
    # c_ind_seq[0] in [0..n_c_sub-1] => obs_dist[:, c_ind_seq[0], :] => shape (n_obs,n_world)
    # => .T => (n_world,n_obs)
    o_score1 = obs_dist[:, c_ind_seq[0], :].T

    o_score2 = o_score1[w_ind0, :].T

    # 初始化
    b_t = [None] * n_b_sub0
    fwd_t = [None] * n_b_sub0
    o_t = [None] * n_b_sub0

    # 初始 belief
    for bi in range(n_b_sub0):
        #  b_sub0[:,bi] => shape (n_world,)
        b_next = o_score1 * b_sub0[:, bi][:, np.newaxis]  # => (n_world,n_obs)
        b_next_sum = b_next.sum(axis=0)
        b_next_ind = np.where(b_next_sum > 0)[0]
        if b_next_ind.size > 0:
            b_next_norm = b_next[:, b_next_ind] / b_next_sum[b_next_ind]
        else:
            b_next_norm = np.zeros((n_world, 0))
        b_t[bi] = b_next_norm
        o_t[bi] = b_next_ind
        # fwd_t[bi]
        if b_sub0_prior.ndim == 2:
            fwd_t[bi] = b_sub0_prior[0, bi]
        else:
            fwd_t[bi] = b_sub0_prior[bi]

    # forward loop
    for t in range(path_len):

        # 收集 fwd_t
        fwd_all_list = []
        for val in fwd_t:
            if val is not None and val.size > 0:
                fwd_all_list.append(val)
        if fwd_all_list:
            fwd_all = np.hstack(fwd_all_list)
        else:
            fwd_all = np.array([], dtype=float)

        # 收集 b_t
        b_all_list = []
        for x in b_t:
            if x is not None and x.size > 0:
                b_all_list.append(x)
        if b_all_list:
            b_all = np.hstack(b_all_list)  # shape (n_world, total_valid)
        else:
            b_all = np.zeros((n_world, 0))

        # 收集 o_t
        o_all_list = []
        for x in o_t:
            if x is not None and x.size > 0:
                o_all_list.append(x)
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

        # belief 去重
        b_all_valid_rounded = np.round(b_precision * b_all_valid.T) / b_precision
        # unique
        b_sub_unnorm, _, inv_idx = np.unique(b_all_valid_rounded, axis=0, return_index=True, return_inverse=True)
        n_b = b_sub_unnorm.shape[0]
        b_ind[t] = inv_idx
        b_sub_un_t_T = b_sub_unnorm.T
        sums_ = b_sub_un_t_T.sum(axis=0, keepdims=True)
        b_sub_unique[t] = b_sub_un_t_T / sums_
        # 计算 fwd[t]
        cur_fwd = np.zeros(n_b)
        for bi in range(n_b):
            mask = (inv_idx == bi)
            if np.any(mask):
                cur_fwd[bi] = logsumexp(fwd_all_valid[mask])
            else:
                cur_fwd[bi] = -np.inf
        fwd[t] = cur_fwd

        # 如果 t > 0 => trans_unique
        if t > 0:
            # 拼接 b_prev_t, a_t, trans_t
            b_prev_all_list = []
            a_all_list = []
            trans_all_list = []
            for x in b_prev_t:
                if x is not None and x.size > 0:
                    b_prev_all_list.append(x)
            for x in a_t:
                if x is not None and x.size > 0:
                    a_all_list.append(x)
            for x in trans_t:
                if x is not None and x.size > 0:
                    trans_all_list.append(x)

            b_prev_all = np.hstack(b_prev_all_list) if b_prev_all_list else np.array([], dtype=int)
            a_all_ = np.hstack(a_all_list) if a_all_list else np.array([], dtype=int)
            trans_all_ = np.hstack(trans_all_list) if trans_all_list else np.array([], dtype=float)

            b_prev[t - 1] = b_prev_all[fwd_all_valid_ind]
            a_ind[t - 1] = a_all_[fwd_all_valid_ind]
            trans[t - 1] = trans_all_[fwd_all_valid_ind]

            n_b_prev = b_sub_unique[t - 1].shape[1]
            trans_unique[t - 1] = np.zeros((n_b, n_b_prev))
            for np_ in range(n_b_prev):
                for nt_ in range(n_b):
                    mask2 = (b_prev[t - 1] == np_) & (b_ind[t] == nt_)
                    trans_unique[t - 1][nt_, np_] = np.sum(np.exp(trans[t - 1][mask2]))

        if t == path_len - 1:
            # forward到此结束
            break

        # 准备下一时刻容器
        b_t = [None] * n_b
        trans_t = [None] * n_b
        fwd_t = [None] * n_b
        o_t = [None] * n_b
        a_t = [None] * n_b
        b_prev_t = [None] * n_b

        # c_score1 => shape (n_world, n_action)
        # c_ind_seq[t], c_ind_seq[t+1]必须在 [0..n_c_sub-1]
        c_score1 = c_trans[c_ind_seq[t + 1], c_ind_seq[t], :, :]
        c_score2 = c_score1[w_ind0, :]
        # obs_dist => shape (n_obs,n_c_sub,n_world)
        o_score1 = obs_dist[:, c_ind_seq[t + 1], :].T  # => (n_world,n_obs)
        c_score1_reshaped = c_score1.reshape(n_world, 1, n_action)
        co_score1 = np.repeat(c_score1_reshaped, o_score1.shape[1], axis=1) * o_score1[:, :, np.newaxis]
        # => shape (n_world,n_obs,n_action)
        co_score2 = co_score1[w_ind0, :, :]
        w_pred1 = w_trans @ b_sub_unique[t]
        filter_list[t] = np.zeros(n_b)

        # 遍历 bi
        for bi in range(n_b):
            b_next = co_score1 * w_pred1[:, bi][:, np.newaxis, np.newaxis]
            b_next_sum = b_next.sum(axis=0)
            b_next_ind = np.where(b_next_sum > 0)
            if len(b_next_ind[0]) > 0:
                b_next_slice = b_next[:, b_next_ind[0], b_next_ind[1]]
                sums_ = b_next_sum[b_next_ind[0], b_next_ind[1]]
                b_next_norm = b_next_slice / sums_

                b_t[bi] = b_next_norm
                o_t[bi] = b_next_ind[0]
                a_t[bi] = b_next_ind[1]
                b_prev_t[bi] = np.full(b_next_ind[0].size, bi, dtype=int)

                # policy
                policy_bi = policy_b_sub_2d(
                    b_sub_unique[t][:, bi],
                    c_ind_seq[t],
                    Q,        # 2D shape=(n_b_sub*n_c_sub, n_action)
                    beta,
                    s_dim,
                    b_sub_to_g_sub,
                    g_ind_to_b_ind
                )
                # filter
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

    # backward loop
    for T in range(path_len - 1, -1, -1):
        bwd[T] = [None] * (T + 1)
        smooth[T] = [None] * (T + 1)
        bwd[T][T] = np.zeros_like(fwd[T])
        smooth[T][T] = fwd[T] + bwd[T][T]
        for t in range(T - 1, -1, -1):
            n_b_ = b_sub_unique[t].shape[1]
            bwd[T][t] = np.full(n_b_, -np.inf)
            for bi in range(n_b_):
                mask = (b_prev[t] == bi)
                if np.any(mask):
                    sum_ = trans[t][mask] + bwd[T][t + 1][b_ind[t + 1][mask]]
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

def policy_b_sub_2d(b_sub, c_ind, Q, beta, s_dim, b_to_g, g_to_b):
    """
    b_sub: shape (n_world,) -> belief
    c_ind: 0-based coordinate index in [0.. n_c_sub-1]
    Q: shape (n_b_sub*n_c_sub, n_action)
    s_dim=[n_b_sub, n_c_sub]
    ...
    """
    neighbor_g_ind, lambda_ = barycentric_coord(b_sub.reshape(-1, 1), b_to_g)
    # neighbor_g_ind 可能是1-based => 做 -1
    # 先过滤 >0
    mask = (neighbor_g_ind > 0)
    neighbor_g_ind = neighbor_g_ind[mask].astype(int) - 1
    lambda_ = lambda_[mask]

    neighbor_b_ind = g_to_b[neighbor_g_ind]
    # 再过滤 >=0
    mask2 = (neighbor_b_ind >= 0)
    neighbor_b_ind = neighbor_b_ind[mask2].astype(int)
    lambda_ = lambda_[mask2]

    n_neighbor = len(neighbor_b_ind)
    if n_neighbor == 0:
        # no valid => raise or return uniform ?
        raise ValueError("policy_b_sub_2d => no valid neighbor_b_ind")

    n_b_sub, n_c_sub = s_dim
    n_action = Q.shape[1]  # e.g. (2128,6) => 6

    # 访问 Q(b_idx + c_idx*n_b_sub, a)
    # 先构造 neighbor_b_sub + c_ind*n_b_sub
    # neighbor_b_ind 本身是 b_idx in [0..n_b_sub-1]
    # c_ind in [0..n_c_sub-1]
    # => global idx = neighbor_b_ind + c_ind*n_b_sub
    full_idx = neighbor_b_ind + c_ind * n_b_sub

    # 取出 Q_neighbors => shape=(n_neighbor, n_action)
    Q_neighbors = Q[full_idx, :]

    # 加权
    # lambda_: shape (n_neighbor,)
    # Q_neighbors: shape (n_neighbor,n_action)
    Q_s = lambda_ @ Q_neighbors  # => (n_action,)
    # softmax
    if np.isinf(beta):
        policy = np.zeros_like(Q_s)
        max_val = np.max(Q_s)
        policy[Q_s == max_val] = 1.0
    else:
        shift = Q_s - np.max(Q_s)
        policy = np.exp(beta * shift)
        policy /= np.sum(policy)

    return policy
