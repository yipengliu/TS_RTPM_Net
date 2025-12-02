import math
from torch.fft import fft, ifft
from tqdm import tqdm
from global_variables import *


def fast_contraction1_3d(tensor1, tensor2, tensor3, dim, h, s, num_sketches, num_batches):
    tensor1 = torch.real(ifft(tensor1 * torch.conj(tensor2) * torch.conj(tensor3), dim=2))
    ind = torch.arange(num_sketches * num_batches, device=device).reshape(-1, 1).repeat(1, dim).flatten() * tensor1.size()[2]
    tensor2 = s * tensor1.flatten()[h + ind]
    return torch.quantile(tensor2.reshape(num_batches, 1, num_sketches, dim), q=0.5, dim=2)


def fast_contraction1_4d(tensor1, tensor2, tensor3, dim, h, s, num_sketches, num_batches):
    tensor1 = torch.real(ifft(tensor1.unsqueeze(dim=3) * torch.conj(tensor2) * torch.conj(tensor3), dim=2))
    sketched_dim, para_l = tensor1.size()[2:]
    ind = torch.arange(num_sketches * num_batches, device=device).reshape(-1, 1).repeat(1, dim).flatten() * sketched_dim
    tensor2 = s.unsqueeze(dim=1) * tensor1.reshape(-1, para_l)[h + ind]
    return torch.quantile(tensor2.reshape(num_batches, 1, num_sketches, dim, -1), q=0.5, dim=2)


def fast_contraction2_3d(tensor1, tensor2):
    return torch.quantile(torch.real(torch.sum(tensor1 * torch.conj(tensor2), dim=2)), q=0.5, dim=1)


def fast_contraction2_4d(tensor1, tensor2):
    return torch.quantile(torch.real(torch.sum(tensor1.unsqueeze(dim=3) * torch.conj(tensor2), dim=2)), q=0.5, dim=1)


def sketching_based_asym_rtpm_for_h(f_sketched_input, rank, dim1, dim2, dim3, sketched_dim, num_sketches, batch_size,
                                    para_t, h1, h2, h3, s1, s2, s3, U0, V0, W0, cs_mtx1, cs_mtx2, cs_mtx3,
                                    num_bins_sample=None):
    # 因为涉及到逐矩阵乘，cs无法表示为稀疏形式
    with torch.no_grad():
        # assert bs == 1
        f_sketched_input = fft(f_sketched_input, dim=2)
        T_approx = torch.zeros(batch_size, dim1, dim2, dim3, device=device)

        for r in range(rank):

            U = U0[r]
            V = V0[r]
            W = W0[r]
            for t in range(para_t):
                f_cs1_U = fft(torch.matmul(cs_mtx1, U), dim=2)
                f_cs2_V = fft(torch.matmul(cs_mtx2, V), dim=2)
                f_cs3_W = fft(torch.matmul(cs_mtx3, W), dim=2)

                U = fast_contraction1_4d(f_sketched_input, f_cs2_V, f_cs3_W, dim1, h1, s1, num_sketches, batch_size)
                V = fast_contraction1_4d(f_sketched_input, f_cs1_U, f_cs3_W, dim2, h2, s2, num_sketches, batch_size)
                W = fast_contraction1_4d(f_sketched_input, f_cs1_U, f_cs2_V, dim3, h3, s3, num_sketches, batch_size)
                U = U / torch.norm(U, dim=2).unsqueeze(dim=2)
                V = V / torch.norm(V, dim=2).unsqueeze(dim=2)
                W = W / torch.norm(W, dim=2).unsqueeze(dim=2)

            f_cs1_U = fft(torch.matmul(cs_mtx1, U), dim=2)
            f_cs2_V = fft(torch.matmul(cs_mtx2, V), dim=2)
            f_cs3_W = fft(torch.matmul(cs_mtx3, W), dim=2)
            value = fast_contraction2_4d(f_sketched_input, f_cs1_U * f_cs2_V * f_cs3_W) / sketched_dim
            ind = torch.argmax(value, dim=1)
            u = U[torch.arange(batch_size), :, :, ind]
            v = V[torch.arange(batch_size), :, :, ind]
            w = W[torch.arange(batch_size), :, :, ind]

            # Do another T round of power iteration
            for t in range(para_t):
                f_cs1_u = fft((torch.matmul(cs_mtx1, u.unsqueeze(dim=3))).squeeze(dim=3), dim=2)
                f_cs2_v = fft((torch.matmul(cs_mtx2, v.unsqueeze(dim=3))).squeeze(dim=3), dim=2)
                f_cs3_w = fft((torch.matmul(cs_mtx3, w.unsqueeze(dim=3))).squeeze(dim=3), dim=2)

                u = fast_contraction1_3d(f_sketched_input, f_cs2_v, f_cs3_w, dim1, h1, s1, num_sketches, batch_size)
                v = fast_contraction1_3d(f_sketched_input, f_cs1_u, f_cs3_w, dim2, h2, s2, num_sketches, batch_size)
                w = fast_contraction1_3d(f_sketched_input, f_cs1_u, f_cs2_v, dim3, h3, s3, num_sketches, batch_size)

                u /= torch.norm(u, dim=2).unsqueeze(dim=2)
                v /= torch.norm(v, dim=2).unsqueeze(dim=2)
                w /= torch.norm(w, dim=2).unsqueeze(dim=2)

            f_cs1_u = fft((torch.matmul(cs_mtx1, u.unsqueeze(dim=3))).squeeze(dim=3), dim=2)
            f_cs2_v = fft((torch.matmul(cs_mtx2, v.unsqueeze(dim=3))).squeeze(dim=3), dim=2)
            f_cs3_w = fft((torch.matmul(cs_mtx3, w.unsqueeze(dim=3))).squeeze(dim=3), dim=2)

            res = f_cs1_u * f_cs2_v * f_cs3_w

            del f_cs1_u, f_cs2_v, f_cs3_w

            lamb = fast_contraction2_3d(f_sketched_input, res) / sketched_dim

            u = u.squeeze(dim=1).unsqueeze(dim=2).unsqueeze(dim=3)
            v = v.squeeze(dim=1).unsqueeze(dim=1).unsqueeze(dim=3)
            w = w.squeeze(dim=1).unsqueeze(dim=1).unsqueeze(dim=2)

            T_approx += lamb.unsqueeze(dim=1).unsqueeze(dim=2).unsqueeze(dim=3) * u * v * w

            # deflation
            if num_bins_sample is None:
                f_sketched_input -= lamb * res
            else:
                f_sketched_input -= lamb.unsqueeze(dim=1).unsqueeze(dim=2) * res
            del res

        return T_approx


def evaluate_psnr(x1, x2, batch_size=1):
    # assert max_val == 1.0
    x1 = x1 - x2
    x1 = x1.reshape(batch_size, -1)
    x1 = torch.sqrt(torch.mean(x1 ** 2., dim=1))
    return -20 * torch.log10(x1)


def evaluate_greedy1(sketch_type, tensor, rank, dim1, dim2, dim3, sketched_dim,
                         num_sketches, para_t, h1, h2, h3, s1, s2, s3, S, U, V, W, metric='psnr',
                         num_bins_sample=None, batch_size=1):

    with torch.no_grad():
        if sketch_type == "TS":
            assert tensor.ndim == 3
            batch_num = int(num_bins_sample / batch_size)
            T_approx = torch.zeros(num_bins_sample, dim1, dim2, dim3, device=device)

            S = S.flatten().repeat(batch_size)
            ind = torch.zeros(2, batch_size * num_sketches * dim1 * dim2 * dim3, device=device, dtype=torch.int64)
            ind_ = torch.arange(num_sketches * batch_size, device=device).reshape(-1, 1).repeat(1, dim1 * dim2 * dim3).flatten() * sketched_dim
            ind[1] = ((torch.arange(dim3, device=device) * dim1 * dim2).unsqueeze(0).unsqueeze(1) + (
                    torch.arange(dim2, device=device) * dim1).unsqueeze(0).unsqueeze(2) + torch.arange(dim1,
                                                                                                       device=device).unsqueeze(
                1).unsqueeze(2)).flatten().repeat(num_sketches * batch_size)
            F_TS_T = None
            if h1.ndim == 3:
                s1 = s1.repeat(batch_size)
                h23 = h2.unsqueeze(dim=1).unsqueeze(dim=3).unsqueeze(dim=0) + h3.unsqueeze(dim=1).unsqueeze(dim=2).unsqueeze(dim=0)
                h2 = h2.flatten()
                h3 = h3.flatten()

                r = h2 + torch.arange(num_sketches, device=device).reshape(-1, 1).repeat(1, dim2).flatten() * sketched_dim
                c = torch.arange(dim2).repeat(num_sketches)
                cs_mtx2 = torch.zeros(num_sketches * sketched_dim, dim2, device=device)
                cs_mtx2[r, c] = s2
                cs_mtx2 = cs_mtx2.reshape(num_sketches, sketched_dim, dim2).unsqueeze(0)

                r = h3 + torch.arange(num_sketches, device=device).reshape(-1, 1).repeat(1, dim3).flatten() * sketched_dim
                c = torch.arange(dim3).repeat(num_sketches)
                cs_mtx3 = torch.zeros(num_sketches * sketched_dim, dim3, device=device)
                cs_mtx3[r, c] = s3
                cs_mtx3 = cs_mtx3.reshape(num_sketches, sketched_dim, dim3).unsqueeze(0)

                h2 = h2.unsqueeze(0).repeat(batch_size, 1, 1).flatten()
                h3 = h3.unsqueeze(0).repeat(batch_size, 1, 1).flatten()

                s2 = s2.unsqueeze(0).repeat(batch_size, 1, 1).flatten()
                s3 = s3.unsqueeze(0).repeat(batch_size, 1, 1).flatten()

                for i in range(batch_num):
                    batch_ind = torch.arange(i * batch_size, (i + 1) * batch_size)
                    ind[0] = ((h1[batch_ind].unsqueeze(dim=3).unsqueeze(dim=4) + h23) % sketched_dim).reshape(-1, dim1 * dim2 * dim3).flatten() + ind_
                    H = torch.sparse_coo_tensor(indices=ind, values=S,
                                                size=[batch_size * num_sketches * sketched_dim, dim1 * dim2 * dim3],
                                                device=device)

                    F_TS_T = torch.matmul(H, tensor.permute([2, 1, 0]).reshape(-1, 1)).reshape([batch_size, num_sketches, sketched_dim])
                    del H

                    r = h1[batch_ind].flatten() + torch.arange(num_sketches * batch_size, device=device).reshape(-1, 1).repeat(1, dim1).flatten() * sketched_dim
                    c = torch.arange(dim1).repeat(num_sketches * batch_size)
                    cs_mtx1 = torch.zeros(num_sketches * sketched_dim * batch_size, dim1, device=device)
                    cs_mtx1[r, c] = s1
                    cs_mtx1 = cs_mtx1.reshape(batch_size, num_sketches, sketched_dim, dim1)

                    T_approx[batch_ind] = sketching_based_asym_rtpm_for_h(F_TS_T, rank, dim1, dim2, dim3, sketched_dim,
                                                                          num_sketches, batch_size, para_t,
                                                                          h1[batch_ind].flatten(), h2, h3, s1, s2, s3,
                                                                          U, V, W, cs_mtx1, cs_mtx2, cs_mtx3,
                                                                          num_bins_sample)
            elif h2.ndim == 3:
                s2 = s2.repeat(batch_size)
                h13 = h1.unsqueeze(dim=2).unsqueeze(dim=3).unsqueeze(dim=0) + h3.unsqueeze(dim=1).unsqueeze(dim=2).unsqueeze(dim=0)
                h1 = h1.flatten()
                h3 = h3.flatten()

                r = h1 + torch.arange(num_sketches, device=device).reshape(-1, 1).repeat(1, dim1).flatten() * sketched_dim
                c = torch.arange(dim1).repeat(num_sketches)
                cs_mtx1 = torch.zeros(num_sketches * sketched_dim, dim1, device=device)
                cs_mtx1[r, c] = s1
                cs_mtx1 = cs_mtx1.reshape(num_sketches, sketched_dim, dim1).unsqueeze(0)

                r = h3 + torch.arange(num_sketches, device=device).reshape(-1, 1).repeat(1, dim3).flatten() * sketched_dim
                c = torch.arange(dim3).repeat(num_sketches)
                cs_mtx3 = torch.zeros(num_sketches * sketched_dim, dim3, device=device)
                cs_mtx3[r, c] = s3
                cs_mtx3 = cs_mtx3.reshape(num_sketches, sketched_dim, dim3).unsqueeze(0)

                h1 = h1.unsqueeze(0).repeat(batch_size, 1, 1).flatten()
                h3 = h3.unsqueeze(0).repeat(batch_size, 1, 1).flatten()

                s1 = s1.unsqueeze(0).repeat(batch_size, 1, 1).flatten()
                s3 = s3.unsqueeze(0).repeat(batch_size, 1, 1).flatten()
                for i in range(batch_num):
                    batch_ind = torch.arange(i * batch_size, (i + 1) * batch_size)
                    ind[0] = ((h2[batch_ind].unsqueeze(dim=2).unsqueeze(dim=4) + h13) % sketched_dim).reshape(-1, dim1 * dim2 * dim3).flatten() + ind_
                    H = torch.sparse_coo_tensor(indices=ind, values=S,
                                                size=[batch_size * num_sketches * sketched_dim, dim1 * dim2 * dim3],
                                                device=device)

                    F_TS_T = torch.matmul(H, tensor.permute([2, 1, 0]).reshape(-1, 1)).reshape([batch_size, num_sketches, sketched_dim])

                    del H

                    r = h2[batch_ind].flatten() + torch.arange(num_sketches * batch_size, device=device).reshape(-1, 1).repeat(1,
                                                                                                          dim2).flatten() * sketched_dim
                    c = torch.arange(dim2).repeat(num_sketches * batch_size)
                    cs_mtx2 = torch.zeros(num_sketches * sketched_dim * batch_size, dim2, device=device)
                    cs_mtx2[r, c] = s2
                    cs_mtx2 = cs_mtx2.reshape(batch_size, num_sketches, sketched_dim, dim2)
                    T_approx[batch_ind] = sketching_based_asym_rtpm_for_h(F_TS_T, rank, dim1, dim2, dim3, sketched_dim,
                                                                          num_sketches, batch_size, para_t,
                                                                          h1, h2[batch_ind].flatten(), h3, s1, s2, s3,
                                                                          U, V, W, cs_mtx1, cs_mtx2, cs_mtx3,
                                                                          num_bins_sample)

            else:
                s3 = s3.repeat(batch_size)
                h12 = h1.unsqueeze(dim=2).unsqueeze(dim=3).unsqueeze(dim=0) + h2.unsqueeze(dim=1).unsqueeze(dim=3).unsqueeze(dim=0)
                h1 = h1.flatten()
                h2 = h2.flatten()

                r = h1 + torch.arange(num_sketches, device=device).reshape(-1, 1).repeat(1, dim1).flatten() * sketched_dim
                c = torch.arange(dim1).repeat(num_sketches)
                cs_mtx1 = torch.zeros(num_sketches * sketched_dim, dim1, device=device)
                cs_mtx1[r, c] = s1
                cs_mtx1 = cs_mtx1.reshape(num_sketches, sketched_dim, dim1).unsqueeze(0)

                r = h2 + torch.arange(num_sketches, device=device).reshape(-1, 1).repeat(1, dim2).flatten() * sketched_dim
                c = torch.arange(dim2).repeat(num_sketches)
                cs_mtx2 = torch.zeros(num_sketches * sketched_dim, dim2, device=device)
                cs_mtx2[r, c] = s2
                cs_mtx2 = cs_mtx2.reshape(num_sketches, sketched_dim, dim2).unsqueeze(0)

                h1 = h1.unsqueeze(0).repeat(batch_size, 1, 1).flatten()
                h2 = h2.unsqueeze(0).repeat(batch_size, 1, 1).flatten()

                s1 = s1.unsqueeze(0).repeat(batch_size, 1, 1).flatten()
                s2 = s2.unsqueeze(0).repeat(batch_size, 1, 1).flatten()
                for i in range(batch_num):
                    batch_ind = torch.arange(i * batch_size, (i + 1) * batch_size)
                    ind[0] = ((h12 + h3[batch_ind].unsqueeze(dim=2).unsqueeze(dim=3)) % sketched_dim).reshape(-1, dim1 * dim2 * dim3).flatten() + ind_
                    H = torch.sparse_coo_tensor(indices=ind, values=S,
                                                size=[batch_size * num_sketches * sketched_dim, dim1 * dim2 * dim3],
                                                device=device)

                    F_TS_T = torch.matmul(H, tensor.permute([2, 1, 0]).reshape(-1, 1)).reshape([batch_size, num_sketches, sketched_dim])

                    del H

                    r = h3[batch_ind].flatten() + torch.arange(num_sketches * batch_size, device=device).reshape(-1, 1).repeat(1, dim3).flatten() * sketched_dim
                    c = torch.arange(dim3).repeat(num_sketches * batch_size)
                    cs_mtx3 = torch.zeros(num_sketches * sketched_dim * batch_size, dim3, device=device)
                    cs_mtx3[r, c] = s3
                    cs_mtx3 = cs_mtx3.reshape(batch_size, num_sketches, sketched_dim, dim3)
                    T_approx[batch_ind] = sketching_based_asym_rtpm_for_h(F_TS_T, rank, dim1, dim2, dim3, sketched_dim,
                                                                          num_sketches, batch_size, para_t,
                                                                          h1, h2, h3[batch_ind].flatten(), s1, s2, s3,
                                                                          U, V, W, cs_mtx1, cs_mtx2, cs_mtx3,
                                                                          num_bins_sample)

            if metric == 'mse':
                T_approx -= tensor
                res = torch.norm(T_approx.reshape(num_bins_sample, -1), dim=1)
            elif metric == 'psnr':
                res = evaluate_psnr(T_approx, tensor, batch_size=num_bins_sample)
            return res


def evaluate_greedy2(sketch_type, tensor, rank, dim1, dim2, dim3, sketched_dim, num_sketches, para_t,
              h1, h2, h3, s1, s2, s3, S, U0, V0, W0, num_candidate=None, batch_size=1):

    with torch.no_grad():
        if sketch_type == "TS":
            batch_num = int(num_candidate / batch_size)
            T_approx = torch.zeros(num_candidate, dim1, dim2, dim3, device=device)
            assert h1.ndim == h2.ndim == h3.ndim == 2

            tensor_permute = tensor.permute([2, 1, 0]).reshape(-1, 1)
            S = S.flatten().repeat(batch_size)
            s1 = s1.repeat(batch_size)
            s2 = s2.repeat(batch_size)
            s3 = s3.repeat(batch_size)
            ind_ = torch.arange(num_sketches * batch_size, device=device).reshape(-1, 1).repeat(1, dim1 * dim2 * dim3).flatten() * sketched_dim
            ind = torch.zeros(2, batch_size * num_sketches * dim1 * dim2 * dim3, device=device,
                              dtype=torch.int64)
            ind[1] = ((torch.arange(dim3, device=device) * dim1 * dim2).unsqueeze(0).unsqueeze(1) + (
                    torch.arange(dim2, device=device) * dim1).unsqueeze(0).unsqueeze(2) + torch.arange(dim1, device=device).unsqueeze(
                1).unsqueeze(2)).flatten().repeat(num_sketches * batch_size)
            f_sketched_input = None
            for i in range(batch_num):
                batch_ind = torch.arange(i * batch_size, (i + 1) * batch_size)
                ind[0] = ((h1[batch_ind].unsqueeze(dim=2).unsqueeze(dim=3) + h2[batch_ind].unsqueeze(dim=1).unsqueeze(
                    dim=3) + h3[batch_ind].unsqueeze(dim=1).unsqueeze(dim=2)) % sketched_dim).\
                             reshape(-1, dim1 * dim2 * dim3).repeat(1, num_sketches).flatten() + ind_
                H = torch.sparse_coo_tensor(indices=ind, values=S,
                                            size=[batch_size * num_sketches * sketched_dim, dim1 * dim2 * dim3],
                                            device=device)

                f_sketched_input = torch.matmul(H, tensor_permute).reshape(batch_size, num_sketches, -1)
                del H

                r = h1[batch_ind].repeat(1, num_sketches).flatten() + torch.arange(num_sketches * batch_size, device=device).reshape(-1, 1).repeat(1, dim1).flatten() * sketched_dim
                c = torch.arange(dim1).repeat(num_sketches * batch_size)
                cs_mtx1 = torch.zeros(num_sketches * sketched_dim * batch_size, dim1, device=device)
                cs_mtx1[r, c] = s1
                cs_mtx1 = cs_mtx1.reshape(batch_size, num_sketches, sketched_dim, dim1)

                r = h2[batch_ind].repeat(1, num_sketches).flatten() + torch.arange(num_sketches * batch_size, device=device).reshape(-1, 1).repeat(1, dim2).flatten() * sketched_dim
                c = torch.arange(dim2).repeat(num_sketches * batch_size)
                cs_mtx2 = torch.zeros(num_sketches * sketched_dim * batch_size, dim2, device=device)
                cs_mtx2[r, c] = s2
                cs_mtx2 = cs_mtx2.reshape(batch_size, num_sketches, sketched_dim, dim2)

                r = h3[batch_ind].repeat(1, num_sketches).flatten() + torch.arange(num_sketches * batch_size, device=device).reshape(-1, 1).repeat(1, dim3).flatten() * sketched_dim
                c = torch.arange(dim3).repeat(num_sketches * batch_size)
                cs_mtx3 = torch.zeros(num_sketches * sketched_dim * batch_size, dim3, device=device)
                cs_mtx3[r, c] = s3
                cs_mtx3 = cs_mtx3.reshape(batch_size, num_sketches, sketched_dim, dim3)

                del r, c
                T_approx[batch_ind] = sketching_based_asym_rtpm_for_h(f_sketched_input, rank, dim1, dim2, dim3,
                                                                      sketched_dim, num_sketches, batch_size, para_t,
                                                                      h1[batch_ind].repeat(1, num_sketches).flatten(),
                                                                      h2[batch_ind].repeat(1, num_sketches).flatten(),
                                                                      h3[batch_ind].repeat(1, num_sketches).flatten(),
                                                                      s1, s2, s3, U0, V0, W0, cs_mtx1, cs_mtx2, cs_mtx3,
                                                                      num_candidate)

            res = evaluate_psnr(T_approx, tensor, batch_size=num_candidate)
            return res


def greedy1(train_loader, args, s1, s2, s3, U0, V0, W0, n_early_factor=1, num_bins_sample=0,
                            weird=False, greedy_learn_portion=0.5):
    with torch.no_grad():
        print("Running exp on device %s" % device)
        dim1, dim2, dim3 = args.dim1, args.dim2, args.dim3
        num_sketches = args.num_sketches

        m = args.hash_len

        h1 = torch.randint(m, [num_sketches, dim1], device=device, dtype=torch.int64)
        h2 = torch.randint(m, [num_sketches, dim2], device=device, dtype=torch.int64)
        h3 = torch.randint(m, [num_sketches, dim3], device=device, dtype=torch.int64)

        num_sketches = args.num_sketches

        S = s1.unsqueeze(dim=2).unsqueeze(dim=3) * s2.unsqueeze(dim=1).unsqueeze(dim=3) * s3.unsqueeze(dim=1).unsqueeze(dim=2)

        s1 = s1.flatten()
        s2 = s2.flatten()
        s3 = s3.flatten()

        for exp_num in range(args.num_exp):
            print("exp_num %d" % exp_num)
            if weird and (exp_num == 0 or exp_num == 1):
                continue

            for iter, (dataname, data) in enumerate(train_loader):
                train_sample = data[0].to(device).squeeze(dim=0)
                break

            # Todo: if bs > 1, need make sure train_sample has a dimension to represent bs. For simplicity assume bs = 1
            # assert bs == 1

            if num_bins_sample == 0:
                num_bins_sample = m

            greedy_learn_ind = int(greedy_learn_portion * dim1)
            shuff_row_ind1 = np.arange(dim1)
            np.random.shuffle(shuff_row_ind1)
            m_init_ind1 = shuff_row_ind1[:greedy_learn_ind]
            h1[:, m_init_ind1] = 0
            # early termination option
            end_ind1 = math.ceil(greedy_learn_ind * n_early_factor)
            #
            greedy_learn_ind = int(greedy_learn_portion * dim2)
            shuff_row_ind2 = np.arange(dim2)
            np.random.shuffle(shuff_row_ind2)
            m_init_ind2 = shuff_row_ind2[:greedy_learn_ind]
            h2[:, m_init_ind2] = 0
            # early termination option
            end_ind2 = math.ceil(greedy_learn_ind * n_early_factor)

            greedy_learn_ind = int(greedy_learn_portion * dim3)
            shuff_row_ind3 = np.arange(dim3)
            np.random.shuffle(shuff_row_ind3)
            m_init_ind3 = shuff_row_ind3[:greedy_learn_ind]
            h3[:, m_init_ind3] = 0
            # early termination option
            end_ind3 = math.ceil(greedy_learn_ind * n_early_factor)

            for d in range(num_sketches):
                for i in tqdm(m_init_ind1[0:end_ind1]):
                    h1_J = h1.unsqueeze(dim=0).repeat(num_bins_sample, 1, 1)
                    h1_J[:, d, i] = torch.randperm(m)[0:num_bins_sample]
                    mse = evaluate_greedy1(args.sketch_type, train_sample, args.rank,
                                               dim1, dim2, dim3, m, num_sketches, args.para_t, h1_J, h2, h3,
                                               s1, s2, s3, S, U0, V0, W0, metric='mse', num_bins_sample=num_bins_sample,
                                               batch_size=args.batch_size)
                    min_ind = torch.argmin(mse)

                    # update sketch vector/values
                    h1[d, i] = h1_J[min_ind, d, i]

                if 'h1_J' in vars():
                    del h1_J

                for i in tqdm(m_init_ind2[0:end_ind2]):
                    h2_J = h2.unsqueeze(dim=0).repeat(num_bins_sample, 1, 1)
                    h2_J[:, d, i] = torch.randperm(m)[0:num_bins_sample]
                    mse = evaluate_greedy1(args.sketch_type, train_sample, args.rank,
                                               dim1, dim2, dim3, m, num_sketches, args.para_t, h1, h2_J, h3,
                                               s1, s2, s3, S, U0, V0, W0, metric='mse', num_bins_sample=num_bins_sample,
                                               batch_size=args.batch_size)

                    # print(torch.max(mse))
                    min_ind = torch.argmin(mse)

                    # update sketch vector/values
                    h2[d, i] = h2_J[min_ind, d, i]

                if 'h2_J' in vars():
                    del h2_J

                for i in tqdm(m_init_ind3[0:end_ind3]):
                    h3_J = h3.unsqueeze(dim=0).repeat(num_bins_sample, 1, 1)
                    h3_J[:, d, i] = torch.randperm(m)[0:num_bins_sample]
                    mse = evaluate_greedy1(args.sketch_type, train_sample, args.rank,
                                               dim1, dim2, dim3, m, num_sketches, args.para_t, h1, h2, h3_J,
                                               s1, s2, s3, S, U0, V0, W0, metric='mse', num_bins_sample=num_bins_sample,
                                               batch_size=args.batch_size)
                    # print(torch.max(mse))
                    min_ind = torch.argmin(mse)

                    # update sketch vector/values
                    h3[d, i] = h3_J[min_ind, d, i]

                if 'h3_J' in vars():
                    del h3_J

        return h1, h2, h3


def greedy2(train_loader, args, s1, s2, s3, U, V, W, num_exp=1,
                              weird=False, num_candidate=10000):
    with torch.no_grad():
        print("Running exp on device %s" % device)
        dim1, dim2, dim3 = args.dim1, args.dim2, args.dim3

        m = args.hash_len
        num_sketches = args.num_sketches

        for exp_num in range(num_exp):
            print("exp_num %d" % exp_num)
            if weird and (exp_num == 0 or exp_num == 1):
                continue

            for iter, (dataname, data) in enumerate(train_loader):
                train_sample = data[0].to(device).squeeze(dim=0)
                break

            # Todo: if bs > 1, need make sure train_sample has a dimension to represent bs. For simplicity assume bs = 1
            # assert bs == 1
            S = s1.unsqueeze(dim=2).unsqueeze(dim=3) * s2.unsqueeze(dim=1).unsqueeze(dim=3) * s3.unsqueeze(dim=1).unsqueeze(dim=2)

            h1 = torch.randint(m, [num_candidate, dim1], device=device, dtype=torch.int64)
            h2 = torch.randint(m, [num_candidate, dim2], device=device, dtype=torch.int64)
            h3 = torch.randint(m, [num_candidate, dim3], device=device, dtype=torch.int64)

            res = evaluate_greedy2(args.sketch_type, train_sample, args.rank, dim1, dim2, dim3,
                              m, num_sketches, args.para_t, h1, h2, h3, s1.flatten(), s2.flatten(), s3.flatten(), S,
                              U, V, W, num_candidate=num_candidate, batch_size=args.batch_size)

            # update sketch vector/values
            print(res.max())
            h1 = h1[torch.topk(res, k=num_sketches).indices]
            h2 = h2[torch.topk(res, k=num_sketches).indices]
            h3 = h3[torch.topk(res, k=num_sketches).indices]

        return h1, h2, h3
