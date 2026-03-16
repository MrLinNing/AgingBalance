
import torch
import os
from torch.autograd import Function

import math


def adjust_optimizer(optimizer, epoch, config):
    __optimizers = {
    'SGD': torch.optim.SGD,
    'ASGD': torch.optim.ASGD,
    'Adam': torch.optim.Adam,
    'Adamax': torch.optim.Adamax,
    'Adagrad': torch.optim.Adagrad,
    'Adadelta': torch.optim.Adadelta,
    'Rprop': torch.optim.Rprop,
    'RMSprop': torch.optim.RMSprop
    }
    """Reconfigures the optimizer according to epoch and config dict"""
    def modify_optimizer(optimizer, setting):
        if 'optimizer' in setting:
            optimizer = __optimizers[setting['optimizer']](
                optimizer.param_groups)
        for param_group in optimizer.param_groups:
            for key in param_group.keys():
                if key in setting:
                    param_group[key] = setting[key]
        return optimizer

    for e in range(epoch + 1):  # run over all epochs - sticky setting
        if e in config:
            # print('e is',e)
            # print('config[e] is', config[e])
            optimizer = modify_optimizer(optimizer, config[e])

    return optimizer

def save_checkpoint(state, is_best, save_path='.', filename='checkpoint.pth.tar', save_all=False):
    if not os.path.isdir(save_path):
        os.makedirs(save_path)
    filename = os.path.join(save_path, filename)
    torch.save(state, filename)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


def gen_mask(w, rate):
    lenth = len(w.flatten())
    #     print(lenth)
    data = torch.randperm(lenth, dtype=torch.double)
    data2d = data.reshape(w.shape[0], w.shape[1])
    #     print(data2d)
    index = int(lenth * rate)
    #     print(index)

    mask_sparse = torch.where(data2d > index, 0., data2d)
    #     print(mask_sparse)
    mask_sparse = torch.where(mask_sparse > 0, 1., mask_sparse)
    #     print(mask_sparse)

    return mask_sparse


def gen_convmask(w, rate):
    lenth = len(w.flatten())
    #     print(lenth)
    data = torch.randperm(lenth, dtype=torch.double)
    data2d = data.reshape(w.shape[0], w.shape[1], w.shape[2], w.shape[3])
    #     print(data2d)
    index = int(lenth * rate)
    #     print(index)

    mask_sparse = torch.where(data2d > index, 0., data2d)
    #     print(mask_sparse)
    mask_sparse = torch.where(mask_sparse > 0, 1., mask_sparse)
    #     print(mask_sparse)

    return mask_sparse


def BitoVo(bw):
    out = torch.zeros_like(bw)
    for i in range(bw.shape[0]):
        for j in range(bw.shape[1]):
            if bw[i][j ]==1:  # 1->0.0094
                out[i][j] =  0.0094

            elif bw[i][j ]==-1:  # -1 -> -0.0094
                out[i][j] = -0.0094

    return out


### for NBTI
def BitInvert(bw ,mask_sparse):

    '''
    bw : binary weights

    mask_sparse: aging mask, mask ==1 is aged cell

    '''
    ms = mask_sparse
    bwt = bw

    print('Weight shape is' ,bwt.shape)
    print('Mask shape is' ,ms.shape)

    assert ms.shape[0] == bwt.shape[0]
    assert ms.shape[1] == bwt.shape[1]




    out = bwt.clone()
    tm = ms.clone()
    for i in range(bwt.shape[0]):
        for j in range(bwt.shape[1]):
            if ms[i][j ]== 1:
                out[i][j] = - 1* out[i][j]
                tm[i][j ] =0
            else:
                tm[i][j ] =1


    return out ,tm


def _sample_std(dist='gaussian', device='cpu'):
    """
    生成近似零均值、单位尺度的随机量 z
    """
    if dist == 'gaussian':
        z = torch.randn(1, device=device)

    elif dist == 'lognormal':
        sigma_l = 0.4
        mu_l = -0.5 * sigma_l * sigma_l
        x = torch.exp(mu_l + sigma_l * torch.randn(1, device=device))
        var_l = (math.exp(sigma_l**2) - 1.0) * math.exp(2 * mu_l + sigma_l**2)
        z = (x - 1.0) / math.sqrt(var_l + 1e-12)

    elif dist == 'weibull':
        k = 2.0
        lam = 1.0 / math.gamma(1.0 + 1.0 / k)  # 使均值约1
        u = torch.rand(1, device=device).clamp_(1e-6, 1 - 1e-6)
        x = lam * (-torch.log(1 - u)) ** (1.0 / k)
        var_w = lam**2 * (math.gamma(1.0 + 2.0 / k) - math.gamma(1.0 + 1.0 / k)**2)
        z = (x - 1.0) / math.sqrt(var_w + 1e-12)

    else:
        raise ValueError(f'Unknown dist: {dist}')

    return z


def _sample_bounded(dist, mean, std, low, high, device='cpu'):
    z = _sample_std(dist=dist, device=device)
    x = mean + std * z
    return torch.clamp(x, min=low, max=high)


def BitInvertConv(bw, mask_sparse, dist='gaussian', p_mean=0.5, p_std=0.2):
    """
    NBTI:
    - aged cell (mask==1): 按分布采样翻转概率 p，然后以 p 的概率翻转 bit
    - 返回 out 和 tm（保持你原先语义：aged位置 tm=0）
    """
    ms = mask_sparse
    bwt = bw

    print('Weight shape is', bwt.shape)
    print('Mask shape is', ms.shape)

    assert ms.shape == bwt.shape

    out = bwt.clone()
    tm = ms.clone()
    device = bwt.device

    for i in range(bwt.shape[0]):
        for j in range(bwt.shape[1]):
            for x in range(bwt.shape[2]):
                for y in range(bwt.shape[3]):
                    if ms[i][j][x][y] == 1:
                        # 分布化的翻转概率（0~1）
                        p_flip = _sample_bounded(
                            dist=dist,
                            mean=p_mean, std=p_std,
                            low=0.0, high=1.0,
                            device=device
                        )
                        if torch.rand(1, device=device) < p_flip:
                            out[i][j][x][y] = -1 * out[i][j][x][y]
                        tm[i][j][x][y] = 0
                    else:
                        tm[i][j][x][y] = 1

    return out, tm


def BitMapConv(bw, mask_sparse, dist='gaussian'):
    """
    HCI:
    - aged cell (mask==1): 从分布采样电压幅值 [0.0054, 0.0094]
    """
    ms = mask_sparse
    bwt = bw

    print('Weight shape is', bwt.shape)
    print('Mask shape is', ms.shape)

    assert ms.shape == bwt.shape

    vmin, vmax = 0.0054, 0.0094
    mean = (vmin + vmax) / 2
    std = (vmax - vmin) / 2

    out = bwt.clone()
    device = bwt.device

    for i in range(bwt.shape[0]):
        for j in range(bwt.shape[1]):
            for m in range(bwt.shape[2]):
                for n in range(bwt.shape[3]):
                    if ms[i][j][m][n] == 1 and bw[i][j][m][n] == 1:
                        sample = _sample_bounded(dist, mean, std, vmin, vmax, device=device)
                        out[i][j][m][n] = sample
                    elif ms[i][j][m][n] == 1 and bw[i][j][m][n] == -1:
                        sample = _sample_bounded(dist, mean, std, vmin, vmax, device=device)
                        out[i][j][m][n] = -sample
                    elif ms[i][j][m][n] == 0 and bw[i][j][m][n] == 1:
                        out[i][j][m][n] = vmax
                    else:
                        out[i][j][m][n] = -vmax

    return out

# def BitInvertConv(bw, mask_sparse):
#     '''
#     bw : binary weights

#     mask_sparse: aging mask, mask ==1 is aged cell

#     '''
#     ms = mask_sparse
#     bwt = bw

#     print('Weight shape is', bwt.shape)
#     print('Mask shape is', ms.shape)

#     assert ms.shape[0] == bwt.shape[0]
#     assert ms.shape[1] == bwt.shape[1]
#     assert ms.shape[2] == bwt.shape[2]
#     assert ms.shape[3] == bwt.shape[3]

#     out = bwt.clone()
#     tm = ms.clone()
#     for i in range(bwt.shape[0]):
#         for j in range(bwt.shape[1]):
#             for x in range(bwt.shape[2]):
#                 for y in range(bwt.shape[3]):
#                     if ms[i][j][x][y] == 1.0:
#                         out[i][j][x][y] = -1 * out[i][j][x][y]
#                         tm[i][j][x][y] = 0
#                     else:
#                         tm[i][j][x][y] = 1
#     return out, tm


### for HCI
def BitMap(bw ,mask_sparse):

    '''
    bw : binary weights

    mask_sparse: aging mask, mask ==1 is aged cell

    '''
    ms = mask_sparse
    bwt = bw

    print('Weight shape is' ,bwt.shape)
    print('Mask shape is' ,ms.shape)

    assert ms.shape[0] == bwt.shape[0]
    assert ms.shape[1] == bwt.shape[1]

    out = bwt.clone()
    #     tm = ms.clone()
    for i in range(bwt.shape[0]):
        for j in range(bwt.shape[1]):
            if ms[i][j ]==1 and bw[i][j ]==1:
                out[i][j] = 0.0054
            elif ms[i][j ]==1 and bw[i][j ]==-1:
                out[i][j] = -0.0054
            elif ms[i][j ]== 0 and bw[i][j ]==1:
                out[i][j] = 0.0094
            else:
                out[i][j ]= -0.0094


    return out

# for part HCI
def AgePart(mask_sparse ,age_v):

    '''

    mask_sparse: aging mask, mask ==1 is aged cell
    age_v: 0-age_v column cells aged

    '''
    ms = mask_sparse.t()
    #     print('Mask shape is',ms.shape)
    assert age_v<= ms.shape[1]

    out = ms.clone()
    #     tm = ms.clone()
    for i in range(ms.shape[0]):
        for j in range(age_v ,ms.shape[1]):
            out[i][j] = 0

    return out.t()


# for part CONV HCI
def AgePartConv(mask_sparse, age_v):
    '''

    mask_sparse: aging mask, mask ==1 is aged cell
    age_v: 0-age_v column cells aged

    '''
    ms = mask_sparse
    #     print('Mask shape is',ms.shape)
    assert age_v <= ms.shape[0]

    out = ms.clone()
    #     tm = ms.clone()
    for i in range(age_v, ms.shape[0]):
        for j in range(ms.shape[1]):
            for z in range(ms.shape[2]):
                for k in range(ms.shape[3]):
                    out[i][j][z][k] = 0

    return out


# ### for Conv HCI
# def BitMapConv(bw, mask_sparse):
#     '''
#     bw : binary weights

#     mask_sparse: aging mask, mask ==1 is aged cell

#     '''
#     ms = mask_sparse
#     bwt = bw

#     print('Weight shape is', bwt.shape)
#     print('Mask shape is', ms.shape)

#     assert ms.shape[0] == bwt.shape[0]
#     assert ms.shape[1] == bwt.shape[1]
#     assert ms.shape[2] == bwt.shape[2]
#     assert ms.shape[3] == bwt.shape[3]

#     mean = (0.0054 + 0.0094) / 2
#     std = (0.0094 - 0.0054) / 2

    

#     out = bwt.clone()
#     #     tm = ms.clone()
#     for i in range(bwt.shape[0]):
#         for j in range(bwt.shape[1]):
#             for m in range(bwt.shape[2]):
#                 for n in range(bwt.shape[3]):
#                     if ms[i][j][m][n] == 1 and bw[i][j][m][n] == 1:
#                         sample = torch.randn(1) * std + mean
#                         sample = torch.clamp(sample, min=0.0054, max=0.0094)
#                         out[i][j][m][n] = sample
#                     elif ms[i][j][m][n] == 1 and bw[i][j][m][n] == -1:
#                         sample = torch.randn(1) * std + mean
#                         sample = torch.clamp(sample, min=0.0054, max=0.0094)
#                         out[i][j][m][n] = -sample
#                     elif ms[i][j][m][n] == 0 and bw[i][j][m][n] == 1:
#                         out[i][j][m][n] = 0.0094
#                     else:
#                         out[i][j][m][n] = -0.0094

#     return out


class BinaryQuantizeN(Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        out = torch.sign(input)
        out[out.eq(0)] = 1
        return out

    @staticmethod
    def backward(ctx, grad_output):
        input = ctx.saved_tensors
        grad_input = grad_output
        grad_input[input[0].gt(1)] = 0
        grad_input[input[0].lt(-1)] = 0
        return grad_input
