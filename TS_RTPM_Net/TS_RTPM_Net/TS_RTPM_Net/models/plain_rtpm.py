from torch import nn
from common.global_variables import *


def TIvw(T, v, w):
    dim1, dim2, dim3 = T.shape
    ret = torch.zeros(dim1, device=device)
    for i in range(dim1):
        for j in range(dim2):
            for k in range(dim3):
                ret[i] += T[i, j, k] * v[j] * w[k]
    return ret


def TuIw(T, u, w):
    dim1, dim2, dim3 = T.shape
    ret = torch.zeros(dim2, device=device)
    for i in range(dim1):
        for j in range(dim2):
            for k in range(dim3):
                ret[j] += T[i, j, k] * u[i] * w[k]
    return ret


def TuvI(T, u, v):
    dim1, dim2, dim3 = T.shape
    ret = torch.zeros(dim3, device=device)
    for i in range(dim1):
        for j in range(dim2):
            for k in range(dim3):
                ret[k] += T[i, j, k] * u[i] * v[j]
    return ret


def Tuvw(T, u, v, w):
    dim1, dim2, dim3 = T.shape
    ret = torch.tensor(0., device=device)
    for i in range(dim1):
        for j in range(dim2):
            for k in range(dim3):
                ret += T[i, j, k] * u[i] * v[j] * w[k]
    return ret


# @profile
def plain_asym_RTPM(args, T_true):
    dim1 = args.dim1
    dim2 = args.dim2
    dim3 = args.dim3
    para_l = args.para_l
    para_t = args.para_t
    rank = args.rank

    T = T_true.clone()
    T_approx = torch.zeros(dim1, dim2, dim3, device=device)

    for r in range(rank):
        max_val = float('-inf')
        for tao in range(para_l):
            u = torch.randn(dim1, device=device)
            v = torch.randn(dim2, device=device)
            w = torch.randn(dim3, device=device)
            for t in range(para_t):
                u = TIvw(T, v, w)
                v = TuIw(T, u, w)
                w = TuvI(T, u, v)
                u /= torch.norm(u)
                v /= torch.norm(v)
                w /= torch.norm(w)
            value = Tuvw(T, u, v, w)
            if value > max_val:
                max_val = value
                theta1 = u
                theta2 = v
                theta3 = w

        # Do another T round of update
        for t in range(para_t):
            theta1 = TIvw(T, theta2, theta3)
            theta2 = TuIw(T, theta1, theta3)
            theta3 = TuvI(T, theta1, theta2)
            theta1 /= torch.norm(theta1)
            theta2 /= torch.norm(theta2)
            theta3 /= torch.norm(theta3)

        # compute the eigenvalue
        lamb = Tuvw(T, theta1, theta2, theta3)

        # compute the deflated tensor
        temp = theta1.unsqueeze(1).unsqueeze(2) * theta2.unsqueeze(0).unsqueeze(2) * theta3.unsqueeze(0).unsqueeze(1)
        T -= lamb * temp
        T_approx += lamb * temp

    return T_approx


class RTPM(nn.Module):
    """
    plain RTPM
    """
    def __init__(self, args, device):
        super().__init__()

        self.dim1 = args.dim1
        self.dim2 = args.dim2
        self.dim3 = args.dim3
        self.device = device
        self.para_l = args.para_l
        self.para_t = args.para_t
        self.rank = args.rank

    def TIvw(self, tensor, v, w):
        ret = torch.zeros(self.dim1, device=self.device)
        for i in range(self.dim1):
            for j in range(self.dim2):
                for k in range(self.dim3):
                    ret[i] = ret[i] + tensor[i, j, k] * v[j] * w[k]
        return ret

    def TuIw(self, tensor, u, w):
        ret = torch.zeros(self.dim2, device=self.device)
        for i in range(self.dim1):
            for j in range(self.dim2):
                for k in range(self.dim3):
                    ret[j] = ret[j] + tensor[i, j, k] * u[i] * w[k]
        return ret

    def TuvI(self, tensor, u, v):
        ret = torch.zeros(self.dim3, device=self.device)
        for i in range(self.dim1):
            for j in range(self.dim2):
                for k in range(self.dim3):
                    ret[k] = ret[k] + tensor[i, j, k] * u[i] * v[j]
        return ret

    def forward(self, tensor):
        theta1 = None
        theta2 = None
        theta3 = None
        T_approx = torch.zeros(self.dim1, self.dim2, self.dim3, device=self.device)
        for r in range(self.rank):
            bestval = -torch.inf
            for tau in range(self.para_l):
                u = torch.randn(self.dim1, device=self.device)
                v = torch.randn(self.dim2, device=self.device)
                w = torch.randn(self.dim3, device=self.device)
                for t in range(self.para_t):
                    u = self.TIvw(tensor, v, w)
                    v = self.TuIw(tensor, u, w)
                    w = self.TuvI(tensor, u, v)
                    u = u / torch.norm(u)
                    v = v / torch.norm(v)
                    w = w / torch.norm(w)
                value = 0
                for i in range(self.dim1):
                    for j in range(self.dim2):
                        for k in range(self.dim3):
                            value = value + tensor[i, j, k] * u[i] * v[j] * w[k]

                if value > bestval:
                    bestval = value
                    theta1 = u
                    theta2 = v
                    theta3 = w

            # Do another round of power iteration
            for t in range(self.para_t):
                theta1 = self.TIvw(tensor, theta2, theta3)
                theta2 = self.TuIw(tensor, theta1, theta3)
                theta3 = self.TuvI(tensor, theta1, theta2)
                theta1 = theta1 / torch.norm(theta1)
                theta2 = theta2 / torch.norm(theta2)
                theta3 = theta3 / torch.norm(theta3)
            lamb = 0
            uvw = torch.zeros(self.dim1, self.dim2, self.dim3, device=self.device)
            for i in range(self.dim1):
                for j in range(self.dim2):
                    for k in range(self.dim3):
                        uvw[i, j, k] = theta1[i] * theta2[j] * theta3[k]
                        lamb = lamb + tensor[i, j, k] * uvw[i, j, k]
            tensor = tensor - lamb * uvw
            T_approx = T_approx + lamb * uvw
        return T_approx
