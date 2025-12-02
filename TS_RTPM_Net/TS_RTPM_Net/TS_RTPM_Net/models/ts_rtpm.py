import time

import torch
from torch import nn
from torch.fft import fft, ifft
import os
from models.plain_rtpm import TuvI
# from memory_profiler import profile


def fast_contraction2(tensor1, tensor2):
    return torch.quantile(torch.sum(torch.real(tensor1 * torch.conj(tensor2)), dim=1), q=0.5, dim=0)


def fast_contraction1(tensor1, tensor2, tensor3, dim, h, s, num_sketches, device):
    tensor1 = torch.real(ifft(tensor1 * torch.conj(tensor2) * torch.conj(tensor3), dim=1))
    ind = torch.arange(num_sketches, device=device).reshape(-1, 1).repeat(1, dim).flatten() * tensor1.size()[1]
    tensor2 = s * tensor1.flatten()[h + ind]
    return torch.quantile(tensor2.reshape(num_sketches, dim), q=0.5, dim=0)


# @profile
def ts_rtpm(args, tensor, device, dense_mul=True, initial_vectors_type='random'):
    dim1 = args.dim1
    dim2 = args.dim2
    dim3 = args.dim3
    num_sketches = args.num_sketches
    sketched_dim = args.hash_len
    para_l = args.para_l
    para_t = args.para_t
    rank = args.rank

    h1 = torch.randint(sketched_dim, [num_sketches, dim1], device=device, dtype=torch.int64)
    h2 = torch.randint(sketched_dim, [num_sketches, dim2], device=device, dtype=torch.int64)
    h3 = torch.randint(sketched_dim, [num_sketches, dim3], device=device, dtype=torch.int64)
    s1 = 2 * torch.round(torch.rand(num_sketches, dim1, device=device)) - 1
    s2 = 2 * torch.round(torch.rand(num_sketches, dim2, device=device)) - 1
    s3 = 2 * torch.round(torch.rand(num_sketches, dim3, device=device)) - 1

    if dense_mul:
        start = time.time()
        H = torch.zeros(num_sketches, sketched_dim, dim1 * dim2 * dim3, device=device)
        for d in range(num_sketches):
            for i in range(dim1):
                for j in range(dim2):
                    for k in range(dim3):
                        H[d, (h1[d, i] + h2[d, j] + h3[
                            d, k]) % sketched_dim, k * dim1 * dim2 + j * dim1 + i] = s1[d, i] * s2[
                            d, j] * s3[d, k]

        print('TS construction: ', time.time() - start)
        start = time.time()
        f_sketched_input = torch.matmul(H, tensor.permute([2, 1, 0]).reshape(-1, 1)).reshape(num_sketches, -1)
        print('TS compution:', time.time() - start)
    else:
        start = time.time()
        f_sketched_input = torch.zeros(num_sketches, sketched_dim, device=device)
        for d in range(num_sketches):
            for i in range(dim1):
                for j in range(dim2):
                    for k in range(dim3):
                        f_sketched_input[d, (h1[d, i] + h2[d, j] + h3[d, k]) % sketched_dim] += s1[d, i] * s2[d, j] * s3[d, k] * tensor[i, j, k]

        print('TS computation:', time.time() - start)

    h1 = h1.flatten()
    h2 = h2.flatten()
    h3 = h3.flatten()

    s1 = s1.flatten()
    s2 = s2.flatten()
    s3 = s3.flatten()

    cs_mtx1 = torch.zeros(sketched_dim, dim1 * num_sketches, device=device)
    cs_mtx2 = torch.zeros(sketched_dim, dim2 * num_sketches, device=device)
    cs_mtx3 = torch.zeros(sketched_dim, dim3 * num_sketches, device=device)

    cs_mtx1[h1, torch.arange(dim1 * num_sketches)] = s1
    cs_mtx1 = torch.stack(cs_mtx1.split(dim1, dim=1))

    cs_mtx2[h2, torch.arange(dim2 * num_sketches)] = s2
    cs_mtx2 = torch.stack(cs_mtx2.split(dim2, dim=1))

    cs_mtx3[h3, torch.arange(dim3 * num_sketches)] = s3
    cs_mtx3 = torch.stack(cs_mtx3.split(dim3, dim=1))

    f_sketched_input = fft(f_sketched_input, dim=1)

    T_approx = torch.zeros(dim1, dim2, dim3, device=device)

    for r in range(rank):
        print('Round:', r, end="")
        max_val = float('-inf')
        for tau in range(para_l):
            print(".", end="")
            if initial_vectors_type == "random":
                u = torch.randn(dim1, device=device)
                v = torch.randn(dim2, device=device)
                w = torch.randn(dim3, device=device)
            else:
                theta = torch.randn(dim3, device=device)
                T_I1_I2_theta = torch.sum(tensor * theta.unsqueeze(0).unsqueeze(1), dim=2)
                U, S, Vh = torch.linalg.svd(T_I1_I2_theta, full_matrices=False)
                u = U[:, 0]
                v = Vh[0]
                w = TuvI(tensor, u, v)
            for t in range(para_t):
                f_cs1_u = fft(torch.matmul(cs_mtx1, u), dim=1)
                f_cs2_v = fft(torch.matmul(cs_mtx2, v), dim=1)
                f_cs3_w = fft(torch.matmul(cs_mtx3, w), dim=1)
                u = fast_contraction1(f_sketched_input, f_cs2_v, f_cs3_w, dim1, h1, s1, num_sketches, device)
                v = fast_contraction1(f_sketched_input, f_cs1_u, f_cs3_w, dim2, h2, s2, num_sketches, device)
                w = fast_contraction1(f_sketched_input, f_cs1_u, f_cs2_v, dim3, h3, s3, num_sketches, device)
                u = u / torch.norm(u)
                v = v / torch.norm(v)
                w = w / torch.norm(w)
            f_cs1_u = fft(torch.matmul(cs_mtx1, u), dim=1)
            f_cs2_v = fft(torch.matmul(cs_mtx2, v), dim=1)
            f_cs3_w = fft(torch.matmul(cs_mtx3, w), dim=1)

            value = fast_contraction2(f_sketched_input, f_cs1_u * f_cs2_v * f_cs3_w) / sketched_dim
            if value > max_val:
                max_val = value
                temp_theta1 = u
                temp_theta2 = v
                temp_theta3 = w

        u = temp_theta1
        v = temp_theta2
        w = temp_theta3

        del temp_theta1, temp_theta2, temp_theta3
        # Do another T round of power iteration
        for t in range(para_t):
            f_cs1_u = fft(torch.matmul(cs_mtx1, u), dim=1)
            f_cs2_v = fft(torch.matmul(cs_mtx2, v), dim=1)
            f_cs3_w = fft(torch.matmul(cs_mtx3, w), dim=1)
            u = fast_contraction1(f_sketched_input, f_cs2_v, f_cs3_w, dim1, h1, s1, num_sketches, device)
            v = fast_contraction1(f_sketched_input, f_cs1_u, f_cs3_w, dim2, h2, s2, num_sketches, device)
            w = fast_contraction1(f_sketched_input, f_cs1_u, f_cs2_v, dim3, h3, s3, num_sketches, device)
            u = u / torch.norm(u)
            v = v / torch.norm(v)
            w = w / torch.norm(w)

        f_cs1_u = fft(torch.matmul(cs_mtx1, u), dim=1)
        f_cs2_v = fft(torch.matmul(cs_mtx2, v), dim=1)
        f_cs3_w = fft(torch.matmul(cs_mtx3, w), dim=1)
        res = f_cs1_u * f_cs2_v * f_cs3_w

        lamb = fast_contraction2(f_sketched_input, res) / sketched_dim
        T_approx = T_approx + lamb * torch.tensordot(torch.ger(u, v), w, dims=0)

        # deflation
        f_sketched_input = f_sketched_input - lamb * res
        del res
        print('')

    return T_approx


class TS_RTPM(nn.Module):
    """
    unfold RTPM algorithm into neural network
    """
    def __init__(self, args, device):
        super().__init__()

        self.dim1 = args.dim1
        self.dim2 = args.dim2
        self.dim3 = args.dim3
        self.dim = args.dim1 * args.dim2 * args.dim3
        self.num_sketches = args.num_sketches
        self.sketched_dim = args.hash_len
        self.device = device
        self.para_l = args.para_l
        self.para_t = args.para_t
        self.rank = args.rank

        h1 = torch.randint(self.sketched_dim, [self.num_sketches, self.dim1], device=device, dtype=torch.int64)
        h2 = torch.randint(self.sketched_dim, [self.num_sketches, self.dim2], device=device, dtype=torch.int64)
        h3 = torch.randint(self.sketched_dim, [self.num_sketches, self.dim3], device=device, dtype=torch.int64)
        s1 = 2 * torch.round(torch.rand(self.num_sketches, self.dim1, device=device)) - 1
        s2 = 2 * torch.round(torch.rand(self.num_sketches, self.dim2, device=device)) - 1
        s3 = 2 * torch.round(torch.rand(self.num_sketches, self.dim3, device=device)) - 1

        U = torch.randn(args.rank, self.dim1, args.para_l, device=device)
        V = torch.randn(args.rank, self.dim2, args.para_l, device=device)
        W = torch.randn(args.rank, self.dim3, args.para_l, device=device)

        save_dir = os.path.join(args.rltdir, args.data, args.dataname, 'param.dat')
        torch.save([h1, h2, h3, s1, s2, s3, U, V, W], save_dir)

        self.U = U
        self.V = V
        self.W = W

        H = torch.zeros(self.num_sketches, self.sketched_dim, self.dim1 * self.dim2 * self.dim3, device=device)
        for d in range(self.num_sketches):
            for i in range(self.dim1):
                for j in range(self.dim2):
                    for k in range(self.dim3):
                        H[d, (h1[d, i] + h2[d, j] + h3[d, k]) % self.sketched_dim, k * self.dim1 * self.dim2 + j * self.dim1 + i] = s1[d, i] * s2[d, j] * s3[d, k]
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

        self.s1 = s1
        self.s2 = s2
        self.s3 = s3

        cs_mtx1 = torch.zeros(self.sketched_dim, self.dim1 * self.num_sketches, device=device)
        cs_mtx2 = torch.zeros(self.sketched_dim, self.dim2 * self.num_sketches, device=device)
        cs_mtx3 = torch.zeros(self.sketched_dim, self.dim3 * self.num_sketches, device=device)

        cs_mtx1[h1, torch.arange(self.dim1 * self.num_sketches)] = s1
        cs_mtx1 = torch.stack(cs_mtx1.split(self.dim1, dim=1))

        cs_mtx2[h2, torch.arange(self.dim2 * self.num_sketches)] = s2
        cs_mtx2 = torch.stack(cs_mtx2.split(self.dim2, dim=1))

        cs_mtx3[h3, torch.arange(self.dim3 * self.num_sketches)] = s3
        cs_mtx3 = torch.stack(cs_mtx3.split(self.dim3, dim=1))

        self.cs_mtx1 = cs_mtx1
        self.cs_mtx2 = cs_mtx2
        self.cs_mtx3 = cs_mtx3

    def fast_contraction1_2d(self, tensor1, tensor2, tensor3, dim, h, s, num_sketches):
        tensor1 = torch.real(ifft(tensor1 * torch.conj(tensor2) * torch.conj(tensor3), dim=1))
        ind = torch.arange(num_sketches, device=self.device).reshape(-1, 1).repeat(1, dim).flatten() * tensor1.size()[1]
        tensor2 = s * tensor1.flatten()[h + ind]
        return torch.quantile(tensor2.reshape(num_sketches, dim), q=0.5, dim=0)

    def forward(self, tensor):
        if tensor.shape[0] == 1:
            tensor = tensor.squeeze(0)
        f_sketched_input = torch.matmul(self.H, tensor.permute([2, 1, 0]).reshape(-1, 1)).reshape(self.num_sketches, -1)
        f_sketched_input = fft(f_sketched_input, dim=1)

        T_approx = torch.zeros(self.dim1, self.dim2, self.dim3, device=self.device)

        for r in range(self.rank):
            max_val = float('-inf')
            for tau in range(self.para_l):
                # u = torch.randn(self.dim1, device=self.device)
                # v = torch.randn(self.dim2, device=self.device)
                # w = torch.randn(self.dim3, device=self.device)
                u = self.U[r, :, tau]
                v = self.V[r, :, tau]
                w = self.W[r, :, tau]
                for t in range(self.para_t):
                    f_cs1_u = fft(torch.matmul(self.cs_mtx1, u), dim=1)
                    f_cs2_v = fft(torch.matmul(self.cs_mtx2, v), dim=1)
                    f_cs3_w = fft(torch.matmul(self.cs_mtx3, w), dim=1)
                    u = self.fast_contraction1_2d(f_sketched_input, f_cs2_v, f_cs3_w, self.dim1, self.h1, self.s1, self.num_sketches)
                    v = self.fast_contraction1_2d(f_sketched_input, f_cs1_u, f_cs3_w, self.dim2, self.h2, self.s2, self.num_sketches)
                    w = self.fast_contraction1_2d(f_sketched_input, f_cs1_u, f_cs2_v, self.dim3, self.h3, self.s3, self.num_sketches)
                    u = u / torch.norm(u)
                    v = v / torch.norm(v)
                    w = w / torch.norm(w)
                f_cs1_u = fft(torch.matmul(self.cs_mtx1, u), dim=1)
                f_cs2_v = fft(torch.matmul(self.cs_mtx2, v), dim=1)
                f_cs3_w = fft(torch.matmul(self.cs_mtx3, w), dim=1)

                value = fast_contraction2(f_sketched_input, f_cs1_u * f_cs2_v * f_cs3_w) / self.sketched_dim
                if value > max_val:
                    max_val = value
                    temp_theta1 = u
                    temp_theta2 = v
                    temp_theta3 = w

            u = temp_theta1
            v = temp_theta2
            w = temp_theta3

            del temp_theta1, temp_theta2, temp_theta3
            # Do another T round of power iteration
            for t in range(self.para_t):
                f_cs1_u = fft(torch.matmul(self.cs_mtx1, u), dim=1)
                f_cs2_v = fft(torch.matmul(self.cs_mtx2, v), dim=1)
                f_cs3_w = fft(torch.matmul(self.cs_mtx3, w), dim=1)
                u = self.fast_contraction1_2d(f_sketched_input, f_cs2_v, f_cs3_w, self.dim1, self.h1, self.s1, self.num_sketches)
                v = self.fast_contraction1_2d(f_sketched_input, f_cs1_u, f_cs3_w, self.dim2, self.h2, self.s2, self.num_sketches)
                w = self.fast_contraction1_2d(f_sketched_input, f_cs1_u, f_cs2_v, self.dim3, self.h3, self.s3, self.num_sketches)
                u = u / torch.norm(u)
                v = v / torch.norm(v)
                w = w / torch.norm(w)

            f_cs1_u = fft(torch.matmul(self.cs_mtx1, u), dim=1)
            f_cs2_v = fft(torch.matmul(self.cs_mtx2, v), dim=1)
            f_cs3_w = fft(torch.matmul(self.cs_mtx3, w), dim=1)
            res = f_cs1_u * f_cs2_v * f_cs3_w

            lamb = fast_contraction2(f_sketched_input, res) / self.sketched_dim
            T_approx = T_approx + lamb * torch.tensordot(torch.ger(u, v), w, dims=0)

            # deflation
            f_sketched_input = f_sketched_input - lamb * res
            del res

        return T_approx
