import os
import time

import numpy as np
import torch
from torch import nn
from torch.fft import fft, ifft

from common.useful_functions import greedy1, greedy2

# from memory_profiler import profile


def fast_contraction1_3d(tensor1, tensor2, tensor3, dim, h, s, bs, num_sketches, device, sketched_dim, para_l):
    tensor1 = torch.real(ifft(tensor1.unsqueeze(dim=2) * torch.conj(tensor2) * torch.conj(tensor3), dim=1))
    ind = torch.arange(num_sketches, device=device).reshape(-1, 1).repeat(1, dim).flatten() * sketched_dim
    tensor2 = s.unsqueeze(dim=1).unsqueeze(dim=2) * tensor1.reshape(-1, para_l, bs)[h + ind]
    return torch.quantile(tensor2.reshape(num_sketches, dim, -1, bs), q=0.5, dim=0).reshape(dim, -1)


def fast_contraction1_2d(tensor1, tensor2, tensor3, dim, h, s, bs, num_sketches, device, sketched_dim):
    tensor1 = torch.real(ifft(tensor1 * torch.conj(tensor2) * torch.conj(tensor3), dim=1))
    ind = torch.arange(num_sketches, device=device).reshape(-1, 1).repeat(1, dim).flatten() * sketched_dim
    tensor2 = s.unsqueeze(dim=1) * tensor1.reshape(-1, bs)[h + ind]
    return torch.quantile(tensor2.reshape(num_sketches, dim, bs), q=0.5, dim=0)


def fast_contraction2_3d(tensor1, tensor2):
    return torch.quantile(torch.real(torch.sum(tensor1.unsqueeze(dim=2) * torch.conj(tensor2), dim=1)), q=0.5, dim=0)


def fast_contraction2_2d(tensor1, tensor2):
    return torch.quantile(torch.sum(torch.real(tensor1 * torch.conj(tensor2)), dim=1), q=0.5, dim=0)


# @profile
def ts_rtpm_net(args, tensor, bs, device, load=False, save_dir=None):
    dim1 = args.dim1
    dim2 = args.dim2
    dim3 = args.dim3
    dim = dim1 * dim2 * dim3
    num_sketches = args.num_sketches
    hash_len = args.hash_len
    sketched_dim = args.hash_len if args.model_type == "TS" else args.hash_len * 3 - 2
    para_l = args.para_l
    para_t = args.para_t
    rank = args.rank

    if load:
        # h1 = torch.Tensor(h5py.File('h1.mat')['h1']).int().to(device) - 1
        # h2 = torch.Tensor(h5py.File('h2.mat')['h2']).int().to(device) - 1
        # h3 = torch.Tensor(h5py.File('h3.mat')['h3']).int().to(device) - 1
        # s1 = torch.Tensor(h5py.File('s1.mat')['s1']).to(device)
        # s2 = torch.Tensor(h5py.File('s2.mat')['s2']).to(device)
        # s3 = torch.Tensor(h5py.File('s3.mat')['s3']).to(device)
        # U0 = torch.Tensor(h5py.File('U.mat')['U']).to(device).permute([2, 1, 0])
        # V0 = torch.Tensor(h5py.File('V.mat')['V']).to(device).permute([2, 1, 0])
        # W0 = torch.Tensor(h5py.File('W.mat')['W']).to(device).permute([2, 1, 0])

        h1, h2, h3, s1, s2, s3, U, V, W = torch.load(save_dir)
        h1 = h1.reshape(args.num_sketches, args.dim1).to(device)
        h2 = h2.reshape(args.num_sketches, args.dim2).to(device)
        h3 = h3.reshape(args.num_sketches, args.dim3).to(device)
        s1 = s1.reshape(args.num_sketches, args.dim1).to(device).detach()
        s2 = s2.reshape(args.num_sketches, args.dim2).to(device).detach()
        s3 = s3.reshape(args.num_sketches, args.dim3).to(device).detach()
        U0 = U.to(device).detach()
        V0 = V.to(device).detach()
        W0 = W.to(device).detach()
    else:
        h1 = torch.randint(hash_len, [num_sketches, dim1], device=device, dtype=torch.int64)
        h2 = torch.randint(hash_len, [num_sketches, dim2], device=device, dtype=torch.int64)
        h3 = torch.randint(hash_len, [num_sketches, dim3], device=device, dtype=torch.int64)
        s1 = 2 * torch.round(torch.rand(num_sketches, dim1, device=device)) - 1
        s2 = 2 * torch.round(torch.rand(num_sketches, dim2, device=device)) - 1
        s3 = 2 * torch.round(torch.rand(num_sketches, dim3, device=device)) - 1
        U0 = torch.randn(args.rank, dim1, args.para_l, device=device)
        V0 = torch.randn(args.rank, dim2, args.para_l, device=device)
        W0 = torch.randn(args.rank, dim3, args.para_l, device=device)

    start = time.time()
    ind = torch.zeros(2, num_sketches * dim, device=device, dtype=torch.int64)
    ind1 = torch.arange(num_sketches, device=device).reshape(-1, 1).repeat(1, dim).flatten() * sketched_dim

    if args.model_type == "TS":
        ind[0] = ((h1.unsqueeze(dim=2).unsqueeze(dim=3) + h2.unsqueeze(dim=1).unsqueeze(dim=3)
                   + h3.unsqueeze(dim=1).unsqueeze(dim=2)) % sketched_dim).flatten() + ind1
    else:
        ind[0] = ((h1.unsqueeze(dim=2).unsqueeze(dim=3) + h2.unsqueeze(dim=1).unsqueeze(dim=3)
                   + h3.unsqueeze(dim=1).unsqueeze(dim=2))).flatten() + ind1

    ind[1] = ((torch.arange(dim3, device=device) * dim1 * dim2).unsqueeze(0).unsqueeze(1) + (
            torch.arange(dim2, device=device) * dim1).unsqueeze(0).unsqueeze(2) +
              torch.arange(dim1, device=device).unsqueeze(1).unsqueeze(2)).flatten().repeat(num_sketches)
    S = s1.unsqueeze(dim=2).unsqueeze(dim=3) * s2.unsqueeze(dim=1).unsqueeze(dim=3) * s3.unsqueeze(dim=1).unsqueeze(dim=2)

    H = torch.sparse_coo_tensor(indices=ind, values=S.flatten(), size=[num_sketches * sketched_dim, dim], device=device)
    print('TS construction:', time.time() - start)
    start = time.time()
    f_ts_tensor = torch.matmul(H, tensor.permute([3, 2, 1, 0]).reshape(-1, bs)).reshape(num_sketches, -1, bs)
    print('TS computation:', time.time() - start)
    f_ts_tensor = fft(f_ts_tensor, dim=1)

    h1 = h1.flatten()
    h2 = h2.flatten()
    h3 = h3.flatten()

    s1 = s1.flatten()
    s2 = s2.flatten()
    s3 = s3.flatten()

    ind = torch.zeros(2, dim1 * num_sketches, device=device, dtype=torch.int64)
    ind1 = torch.arange(num_sketches, device=device).reshape(-1, 1).repeat(1, dim1).flatten() * sketched_dim
    ind[0] = h1 + ind1
    ind[1] = torch.arange(dim1).repeat(num_sketches)
    cs_mtx1 = torch.sparse_coo_tensor(indices=ind, values=s1, size=[num_sketches * sketched_dim, dim1], device=device)

    ind = torch.zeros(2, dim2 * num_sketches, device=device, dtype=torch.int64)
    ind1 = torch.arange(num_sketches, device=device).reshape(-1, 1).repeat(1, dim2).flatten() * sketched_dim
    ind[0] = h2 + ind1
    ind[1] = torch.arange(dim2).repeat(num_sketches)
    cs_mtx2 = torch.sparse_coo_tensor(indices=ind, values=s2, size=[num_sketches * sketched_dim, dim2], device=device)

    ind = torch.zeros(2, dim3 * num_sketches, device=device, dtype=torch.int64)
    ind1 = torch.arange(num_sketches, device=device).reshape(-1, 1).repeat(1, dim3).flatten() * sketched_dim
    ind[0] = h3 + ind1
    ind[1] = torch.arange(dim3).repeat(num_sketches)
    cs_mtx3 = torch.sparse_coo_tensor(indices=ind, values=s3, size=[num_sketches * sketched_dim, dim3], device=device)

    T_approx = torch.zeros(dim1, dim2, dim3, bs, device=device)

    for r in range(rank):
        U = U0[r].repeat(1, bs)
        V = V0[r].repeat(1, bs)
        W = W0[r].repeat(1, bs)
        if args.model_name == 'minus':
            max_val = -torch.ones(bs, device=device) * torch.inf
            theta1 = torch.zeros(dim1, bs, device=device)
            theta2 = torch.zeros(dim2, bs, device=device)
            theta3 = torch.zeros(dim3, bs, device=device)
            for tau in range(para_l):
                u = U[r, :, tau].unsqueeze(dim=1).repeat(1, bs)
                v = V[r, :, tau].unsqueeze(dim=1).repeat(1, bs)
                w = W[r, :, tau].unsqueeze(dim=1).repeat(1, bs)
                for t in range(para_t):
                    f_cs1_u = fft(torch.matmul(cs_mtx1, u).reshape(num_sketches, sketched_dim, bs), dim=1)
                    f_cs2_v = fft(torch.matmul(cs_mtx2, v).reshape(num_sketches, sketched_dim, bs), dim=1)
                    f_cs3_w = fft(torch.matmul(cs_mtx3, w).reshape(num_sketches, sketched_dim, bs), dim=1)

                    u = fast_contraction1_2d(f_ts_tensor, f_cs2_v, f_cs3_w, dim1, h1, s1, bs, num_sketches, device, sketched_dim)
                    v = fast_contraction1_2d(f_ts_tensor, f_cs1_u, f_cs3_w, dim2, h2, s2, bs, num_sketches, device, sketched_dim)
                    w = fast_contraction1_2d(f_ts_tensor, f_cs1_u, f_cs2_v, dim3, h3, s3, bs, num_sketches, device, sketched_dim)
                    u = u / torch.norm(u, dim=0).unsqueeze(dim=0)
                    v = v / torch.norm(v, dim=0).unsqueeze(dim=0)
                    w = w / torch.norm(w, dim=0).unsqueeze(dim=0)

                f_cs1_u = fft(torch.matmul(cs_mtx1, u).reshape(num_sketches, sketched_dim, bs), dim=1)
                f_cs2_v = fft(torch.matmul(cs_mtx2, v).reshape(num_sketches, sketched_dim, bs), dim=1)
                f_cs3_w = fft(torch.matmul(cs_mtx3, w).reshape(num_sketches, sketched_dim, bs), dim=1)

                value = fast_contraction2_2d(f_ts_tensor, f_cs1_u * f_cs2_v * f_cs3_w) / sketched_dim
                ind = value > max_val
                max_val[ind] = value[ind]
                theta1[:, ind] = u[:, ind]
                theta2[:, ind] = v[:, ind]
                theta3[:, ind] = w[:, ind]

            u = theta1
            v = theta2
            w = theta3
        else:
            for t in range(para_t):
                f_cs1_U = fft(torch.matmul(cs_mtx1, U).reshape(num_sketches, sketched_dim, para_l, bs), dim=1)
                f_cs2_V = fft(torch.matmul(cs_mtx2, V).reshape(num_sketches, sketched_dim, para_l, bs), dim=1)
                f_cs3_W = fft(torch.matmul(cs_mtx3, W).reshape(num_sketches, sketched_dim, para_l, bs), dim=1)

                U = fast_contraction1_3d(f_ts_tensor, f_cs2_V, f_cs3_W, dim1, h1, s1, bs, num_sketches, device,
                                         sketched_dim, para_l)
                V = fast_contraction1_3d(f_ts_tensor, f_cs1_U, f_cs3_W, dim2, h2, s2, bs, num_sketches, device,
                                         sketched_dim, para_l)
                W = fast_contraction1_3d(f_ts_tensor, f_cs1_U, f_cs2_V, dim3, h3, s3, bs, num_sketches, device,
                                         sketched_dim, para_l)

                U = U / torch.norm(U, dim=0).unsqueeze(dim=0)
                V = V / torch.norm(V, dim=0).unsqueeze(dim=0)
                W = W / torch.norm(W, dim=0).unsqueeze(dim=0)

            f_cs1_U = fft(torch.matmul(cs_mtx1, U).reshape(num_sketches, sketched_dim, para_l, bs), dim=1)
            f_cs2_V = fft(torch.matmul(cs_mtx2, V).reshape(num_sketches, sketched_dim, para_l, bs), dim=1)
            f_cs3_W = fft(torch.matmul(cs_mtx3, W).reshape(num_sketches, sketched_dim, para_l, bs), dim=1)
            value = fast_contraction2_3d(f_ts_tensor, f_cs1_U * f_cs2_V * f_cs3_W) / sketched_dim
            ind = torch.argmax(value, dim=0)

            u = U.reshape(dim1, -1, bs)[:, ind, torch.arange(bs)]
            v = V.reshape(dim2, -1, bs)[:, ind, torch.arange(bs)]
            w = W.reshape(dim3, -1, bs)[:, ind, torch.arange(bs)]

        # Do another T round of power iteration
        for t in range(para_t):
            f_cs1_u = fft(torch.matmul(cs_mtx1, u).reshape(num_sketches, sketched_dim, bs), dim=1)
            f_cs2_v = fft(torch.matmul(cs_mtx2, v).reshape(num_sketches, sketched_dim, bs), dim=1)
            f_cs3_w = fft(torch.matmul(cs_mtx3, w).reshape(num_sketches, sketched_dim, bs), dim=1)

            u = fast_contraction1_2d(f_ts_tensor, f_cs2_v, f_cs3_w, dim1, h1, s1, bs, num_sketches, device, sketched_dim)
            v = fast_contraction1_2d(f_ts_tensor, f_cs1_u, f_cs3_w, dim2, h2, s2, bs, num_sketches, device, sketched_dim)
            w = fast_contraction1_2d(f_ts_tensor, f_cs1_u, f_cs2_v, dim3, h3, s3, bs, num_sketches, device, sketched_dim)

            u = u / torch.norm(u, dim=0).unsqueeze(dim=0)
            v = v / torch.norm(v, dim=0).unsqueeze(dim=0)
            w = w / torch.norm(w, dim=0).unsqueeze(dim=0)

        f_cs1_u = fft(torch.matmul(cs_mtx1, u).reshape(num_sketches, sketched_dim, bs), dim=1)
        f_cs2_v = fft(torch.matmul(cs_mtx2, v).reshape(num_sketches, sketched_dim, bs), dim=1)
        f_cs3_w = fft(torch.matmul(cs_mtx3, w).reshape(num_sketches, sketched_dim, bs), dim=1)

        res = f_cs1_u * f_cs2_v * f_cs3_w

        lamb = fast_contraction2_2d(f_ts_tensor, res) / sketched_dim
        T_approx = T_approx + lamb.unsqueeze(dim=1).unsqueeze(dim=2).unsqueeze(dim=3) * u.unsqueeze(
            dim=1).unsqueeze(dim=2) * v.unsqueeze(dim=0).unsqueeze(dim=2) * w.unsqueeze(dim=0).unsqueeze(dim=1)
        f_ts_tensor = f_ts_tensor - lamb.unsqueeze(dim=1).unsqueeze(dim=2) * res
    return T_approx.permute([3, 0, 1, 2])


class TS_RTPM_Net(nn.Module):

    def __init__(self, args, device, data_loader=None, is_Train=True):
        super().__init__()

        self.dim1 = args.dim1
        self.dim2 = args.dim2
        self.dim3 = args.dim3
        self.dim = args.dim1 * args.dim2 * args.dim3
        self.num_sketches = args.num_sketches
        self.hash_len = args.hash_len
        self.model_type = args.model_type
        self.model_name = args.model_name
        self.sketched_dim = args.hash_len if self.model_type == "TS" else args.hash_len * 3 - 2
        self.device = device
        self.para_l = args.para_l
        self.para_t = args.para_t
        self.rank = args.rank

        save_dir = os.path.join(args.rltdir, args.data, args.dataname, "param.dat")

        if self.model_name == "load":
            sketch_para = torch.load(save_dir)
            h1 = sketch_para[0]
            h2 = sketch_para[1]
            h3 = sketch_para[2]
            s1 = sketch_para[3].detach()
            s2 = sketch_para[4].detach()
            s3 = sketch_para[5].detach()
            U = sketch_para[6].detach()
            V = sketch_para[7].detach()
            W = sketch_para[8].detach()
        else:
            if args.S_init_method == "pm1":
                s1 = 2 * torch.round(torch.rand(self.num_sketches, self.dim1, device=device)) - 1
                s2 = 2 * torch.round(torch.rand(self.num_sketches, self.dim2, device=device)) - 1
                s3 = 2 * torch.round(torch.rand(self.num_sketches, self.dim3, device=device)) - 1
            elif args.S_init_method == 'gaussian':
                s1 = torch.from_numpy(np.random.normal(size=[self.num_sketches, self.dim1]).astype("float32")).to(
                    device)
                s2 = torch.from_numpy(np.random.normal(size=[self.num_sketches, self.dim2]).astype("float32")).to(
                    device)
                s3 = torch.from_numpy(np.random.normal(size=[self.num_sketches, self.dim3]).astype("float32")).to(
                    device)
            if self.model_name != "svd":
                U = torch.randn(args.rank, self.dim1, args.para_l, device=device)
                V = torch.randn(args.rank, self.dim2, args.para_l, device=device)
                W = torch.randn(args.rank, self.dim3, args.para_l, device=device)
            if is_Train and (self.model_name in ["GI", "GII"]):
                start = time.time()
                if self.model_name == "GI":
                    h1, h2, h3 = greedy1(data_loader, args, s1, s2, s3, U, V, W,
                                         n_early_factor=1, num_bins_sample=args.num_bins_sample,
                                         weird=False, greedy_learn_portion=args.greedy_learn_portion)
                else:
                    h1, h2, h3 = greedy2(data_loader, args, s1, s2, s3, U, V, W, num_exp=1,
                                         weird=False, num_candidate=args.num_candidate)
                print('greedy initialization time=', time.time() - start)
            else:
                h1 = torch.randint(self.hash_len, [self.num_sketches, self.dim1], device=device, dtype=torch.int64)
                h2 = torch.randint(self.hash_len, [self.num_sketches, self.dim2], device=device, dtype=torch.int64)
                h3 = torch.randint(self.hash_len, [self.num_sketches, self.dim3], device=device, dtype=torch.int64)

        # torch.save([h1, h2, h3, s1, s2, s3, U, V, W], save_dir)

        ind = torch.zeros(2, self.num_sketches * self.dim, device=device, dtype=torch.int64)
        ind1 = torch.arange(self.num_sketches, device=device).reshape(-1, 1).repeat(1, self.dim).flatten() * \
               self.sketched_dim
        if self.model_type == "TS":
            ind[0] = ((h1.unsqueeze(dim=2).unsqueeze(dim=3) + h2.unsqueeze(dim=1).unsqueeze(dim=3)
                       + h3.unsqueeze(dim=1).unsqueeze(dim=2)) % self.sketched_dim).flatten() + ind1
        else:
            ind[0] = ((h1.unsqueeze(dim=2).unsqueeze(dim=3) + h2.unsqueeze(dim=1).unsqueeze(dim=3)
                       + h3.unsqueeze(dim=1).unsqueeze(dim=2))).flatten() + ind1

        ind[1] = ((torch.arange(self.dim3, device=device) * self.dim1 * self.dim2).unsqueeze(0).unsqueeze(1) + (
                torch.arange(self.dim2, device=device) * self.dim1).unsqueeze(0).unsqueeze(2) +
                  torch.arange(self.dim1, device=device).unsqueeze(1).unsqueeze(2)).flatten().repeat(self.num_sketches)
        S = s1.unsqueeze(dim=2).unsqueeze(dim=3) * s2.unsqueeze(dim=1).unsqueeze(dim=3) * s3.unsqueeze(
            dim=1).unsqueeze(dim=2)
        H = torch.sparse_coo_tensor(indices=ind, values=S.flatten(),
                                    size=[self.num_sketches * self.sketched_dim, self.dim], device=device)

        del ind, S
        self.H = H

        h1 = h1.flatten()
        h2 = h2.flatten()
        h3 = h3.flatten()

        s1 = s1.flatten()
        s2 = s2.flatten()
        s3 = s3.flatten()

        self.h1 = h1
        self.h2 = h2
        self.h3 = h3

        self.s1 = nn.Parameter(s1)
        self.s2 = nn.Parameter(s2)
        self.s3 = nn.Parameter(s3)

        if self.model_name in [None, "minus", "plus"]:
            self.U = U
            self.V = V
            self.W = W
        elif self.model_name in ["star", "GI", "GII"]:
            self.U = nn.Parameter(U, requires_grad=True)
            self.V = nn.Parameter(V, requires_grad=True)
            self.W = nn.Parameter(W, requires_grad=True)

        ind = torch.zeros(2, self.dim1 * self.num_sketches, device=device, dtype=torch.int64)
        ind1 = torch.arange(self.num_sketches, device=device).reshape(-1, 1).repeat(1,
                                                                                    self.dim1).flatten() * self.sketched_dim
        ind[0] = h1 + ind1
        ind[1] = torch.arange(self.dim1).repeat(self.num_sketches)
        cs_mtx1 = torch.sparse_coo_tensor(indices=ind, values=s1,
                                          size=[self.num_sketches * self.sketched_dim, self.dim1], device=device)

        ind = torch.zeros(2, self.dim2 * self.num_sketches, device=device, dtype=torch.int64)
        ind1 = torch.arange(self.num_sketches, device=device).reshape(-1, 1).repeat(1,
                                                                                    self.dim2).flatten() * self.sketched_dim
        ind[0] = h2 + ind1
        ind[1] = torch.arange(self.dim2).repeat(self.num_sketches)
        cs_mtx2 = torch.sparse_coo_tensor(indices=ind, values=s2,
                                          size=[self.num_sketches * self.sketched_dim, self.dim2], device=device)

        ind = torch.zeros(2, self.dim3 * self.num_sketches, device=device, dtype=torch.int64)
        ind1 = torch.arange(self.num_sketches, device=device).reshape(-1, 1).repeat(1,
                                                                                    self.dim3).flatten() * self.sketched_dim
        ind[0] = h3 + ind1
        ind[1] = torch.arange(self.dim3).repeat(self.num_sketches)
        cs_mtx3 = torch.sparse_coo_tensor(indices=ind, values=s3,
                                          size=[self.num_sketches * self.sketched_dim, self.dim3], device=device)

        self.cs_mtx1 = cs_mtx1
        self.cs_mtx2 = cs_mtx2
        self.cs_mtx3 = cs_mtx3

    def fast_contraction1_3d(self, tensor1, tensor2, tensor3, dim, h, s, bs):
        tensor1 = torch.real(ifft(tensor1.unsqueeze(dim=2) * torch.conj(tensor2) * torch.conj(tensor3), dim=1))
        ind = torch.arange(self.num_sketches, device=self.device).reshape(-1, 1).repeat(1,
                                                                                        dim).flatten() * self.sketched_dim
        tensor2 = s.unsqueeze(dim=1).unsqueeze(dim=2) * tensor1.reshape(-1, self.para_l, bs)[h + ind]
        return torch.quantile(tensor2.reshape(self.num_sketches, dim, -1, bs), q=0.5, dim=0).reshape(dim, -1)

    def fast_contraction1_2d(self, tensor1, tensor2, tensor3, dim, h, s, bs):
        tensor1 = torch.real(ifft(tensor1 * torch.conj(tensor2) * torch.conj(tensor3), dim=1))
        ind = torch.arange(self.num_sketches, device=self.device).reshape(-1, 1).repeat(1, dim).flatten() * self.sketched_dim
        tensor2 = s.unsqueeze(dim=1) * tensor1.reshape(-1, bs)[h + ind]
        return torch.quantile(tensor2.reshape(self.num_sketches, dim, bs), q=0.5, dim=0)

    def forward(self, tensor, bs):
        f_ts_tensor = torch.matmul(self.H, tensor.permute([3, 2, 1, 0]).reshape(-1, bs)).reshape(self.num_sketches, -1,
                                                                                                 bs)
        f_ts_tensor = fft(f_ts_tensor, dim=1)

        T_approx = torch.zeros(self.dim1, self.dim2, self.dim3, bs, device=self.device)

        for r in range(self.rank):
            # print('Round:', r)
            if self.model_name == "svd":
                theta = torch.randn(1, self.para_l, self.dim3, device=self.device).repeat(bs, 1, 1)
                T_I1_I2_theta = torch.sum(tensor.unsqueeze(1) * theta.unsqueeze(2).unsqueeze(3), dim=4)
                U_, S_, Vh_ = torch.linalg.svd(T_I1_I2_theta, full_matrices=False)
                U = U_[:, :, :, 0]
                V = Vh_[:, :, 0]
                W = torch.sum(tensor.unsqueeze(1) * U.unsqueeze(3).unsqueeze(4) * V.unsqueeze(2).unsqueeze(4),
                              dim=(2, 3))
                U = U.permute([0, 2, 1]).reshape(self.dim1, self.para_l * bs)
                V = V.permute([0, 2, 1]).reshape(self.dim2, self.para_l * bs)
                W = W.permute([0, 2, 1]).reshape(self.dim3, self.para_l * bs)
            else:
                U = self.U[r].repeat(1, bs)
                V = self.V[r].repeat(1, bs)
                W = self.W[r].repeat(1, bs)
            if self.model_name == 'minus':
                max_val = -torch.ones(bs, device=self.device) * torch.inf
                theta1 = torch.zeros(self.dim1, bs, device=self.device)
                theta2 = torch.zeros(self.dim2, bs, device=self.device)
                theta3 = torch.zeros(self.dim3, bs, device=self.device)
                for tau in range(self.para_l):
                    u = self.U[r, :, tau].unsqueeze(dim=1).repeat(1, bs)
                    v = self.V[r, :, tau].unsqueeze(dim=1).repeat(1, bs)
                    w = self.W[r, :, tau].unsqueeze(dim=1).repeat(1, bs)
                    for t in range(self.para_t):
                        f_cs1_u = fft(torch.matmul(self.cs_mtx1, u).reshape(self.num_sketches, self.sketched_dim, bs),
                                      dim=1)
                        f_cs2_v = fft(torch.matmul(self.cs_mtx2, v).reshape(self.num_sketches, self.sketched_dim, bs),
                                      dim=1)
                        f_cs3_w = fft(torch.matmul(self.cs_mtx3, w).reshape(self.num_sketches, self.sketched_dim, bs),
                                      dim=1)

                        u = self.fast_contraction1_2d(f_ts_tensor, f_cs2_v, f_cs3_w, self.dim1, self.h1, self.s1, bs)
                        v = self.fast_contraction1_2d(f_ts_tensor, f_cs1_u, f_cs3_w, self.dim2, self.h2, self.s2, bs)
                        w = self.fast_contraction1_2d(f_ts_tensor, f_cs1_u, f_cs2_v, self.dim3, self.h3, self.s3, bs)
                        u = u / torch.norm(u, dim=0).unsqueeze(dim=0)
                        v = v / torch.norm(v, dim=0).unsqueeze(dim=0)
                        w = w / torch.norm(w, dim=0).unsqueeze(dim=0)

                    f_cs1_u = fft(torch.matmul(self.cs_mtx1, u).reshape(self.num_sketches, self.sketched_dim, bs),
                                  dim=1)
                    f_cs2_v = fft(torch.matmul(self.cs_mtx2, v).reshape(self.num_sketches, self.sketched_dim, bs),
                                  dim=1)
                    f_cs3_w = fft(torch.matmul(self.cs_mtx3, w).reshape(self.num_sketches, self.sketched_dim, bs),
                                  dim=1)

                    value = fast_contraction2_2d(f_ts_tensor, f_cs1_u * f_cs2_v * f_cs3_w) / self.sketched_dim
                    ind = value > max_val
                    max_val[ind] = value[ind]
                    theta1[:, ind] = u[:, ind]
                    theta2[:, ind] = v[:, ind]
                    theta3[:, ind] = w[:, ind]

                u = theta1
                v = theta2
                w = theta3
            else:
                for t in range(self.para_t):
                    f_cs1_U = fft(torch.matmul(self.cs_mtx1, U).reshape(self.num_sketches, self.sketched_dim, self.para_l, bs), dim=1)
                    f_cs2_V = fft(torch.matmul(self.cs_mtx2, V).reshape(self.num_sketches, self.sketched_dim, self.para_l, bs), dim=1)
                    f_cs3_W = fft(torch.matmul(self.cs_mtx3, W).reshape(self.num_sketches, self.sketched_dim, self.para_l, bs), dim=1)

                    U = self.fast_contraction1_3d(f_ts_tensor, f_cs2_V, f_cs3_W, self.dim1, self.h1, self.s1, bs)
                    V = self.fast_contraction1_3d(f_ts_tensor, f_cs1_U, f_cs3_W, self.dim2, self.h2, self.s2, bs)
                    W = self.fast_contraction1_3d(f_ts_tensor, f_cs1_U, f_cs2_V, self.dim3, self.h3, self.s3, bs)

                    U = U / torch.norm(U, dim=0).unsqueeze(dim=0)
                    V = V / torch.norm(V, dim=0).unsqueeze(dim=0)
                    W = W / torch.norm(W, dim=0).unsqueeze(dim=0)

                f_cs1_U = fft(torch.matmul(self.cs_mtx1, U).reshape(self.num_sketches, self.sketched_dim, self.para_l, bs),
                              dim=1)
                f_cs2_V = fft(torch.matmul(self.cs_mtx2, V).reshape(self.num_sketches, self.sketched_dim, self.para_l, bs),
                              dim=1)
                f_cs3_W = fft(torch.matmul(self.cs_mtx3, W).reshape(self.num_sketches, self.sketched_dim, self.para_l, bs),
                              dim=1)
                value = fast_contraction2_3d(f_ts_tensor, f_cs1_U * f_cs2_V * f_cs3_W) / self.sketched_dim
                ind = torch.argmax(value, dim=0)

                u = U.reshape(self.dim1, -1, bs)[:, ind, torch.arange(bs)]
                v = V.reshape(self.dim2, -1, bs)[:, ind, torch.arange(bs)]
                w = W.reshape(self.dim3, -1, bs)[:, ind, torch.arange(bs)]

            # Do another T round of power iteration
            for t in range(self.para_t):
                f_cs1_u = fft(torch.matmul(self.cs_mtx1, u).reshape(self.num_sketches, self.sketched_dim, bs), dim=1)
                f_cs2_v = fft(torch.matmul(self.cs_mtx2, v).reshape(self.num_sketches, self.sketched_dim, bs), dim=1)
                f_cs3_w = fft(torch.matmul(self.cs_mtx3, w).reshape(self.num_sketches, self.sketched_dim, bs), dim=1)

                u = self.fast_contraction1_2d(f_ts_tensor, f_cs2_v, f_cs3_w, self.dim1, self.h1, self.s1, bs)
                v = self.fast_contraction1_2d(f_ts_tensor, f_cs1_u, f_cs3_w, self.dim2, self.h2, self.s2, bs)
                w = self.fast_contraction1_2d(f_ts_tensor, f_cs1_u, f_cs2_v, self.dim3, self.h3, self.s3, bs)

                u = u / torch.norm(u, dim=0).unsqueeze(dim=0)
                v = v / torch.norm(v, dim=0).unsqueeze(dim=0)
                w = w / torch.norm(w, dim=0).unsqueeze(dim=0)

            f_cs1_u = fft(torch.matmul(self.cs_mtx1, u).reshape(self.num_sketches, self.sketched_dim, bs), dim=1)
            f_cs2_v = fft(torch.matmul(self.cs_mtx2, v).reshape(self.num_sketches, self.sketched_dim, bs), dim=1)
            f_cs3_w = fft(torch.matmul(self.cs_mtx3, w).reshape(self.num_sketches, self.sketched_dim, bs), dim=1)

            res = f_cs1_u * f_cs2_v * f_cs3_w

            lamb = fast_contraction2_2d(f_ts_tensor, res) / self.sketched_dim
            T_r = lamb.unsqueeze(dim=0).unsqueeze(dim=1).unsqueeze(dim=2) * u.unsqueeze(
                dim=1).unsqueeze(dim=2) * v.unsqueeze(dim=0).unsqueeze(dim=2) * w.unsqueeze(dim=0).unsqueeze(dim=1)
            T_approx = T_approx + T_r
            tensor = tensor - T_r.permute([3, 0, 1, 2])
            f_ts_tensor = f_ts_tensor - lamb.unsqueeze(dim=0).unsqueeze(dim=1) * res

        return T_approx.permute([3, 0, 1, 2])
