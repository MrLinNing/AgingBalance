import torch
from torch.autograd import Function
import torch.nn.functional as F
import torch.nn as nn
import math


# Binarized to '+1' and '-1'
class BinaryQuantize(Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        out = torch.sign(input)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        input = ctx.saved_tensors
        grad_input = grad_output
        grad_input[input[0].gt(1)] = 0
        grad_input[input[0].lt(-1)] = 0
        return grad_input

class BinaryQuantizeN(Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        out = torch.sign(input)
        out[out.eq(0)]=1
        return out

    @staticmethod
    def backward(ctx, grad_output):
        input = ctx.saved_tensors
        grad_input = grad_output
        grad_input[input[0].gt(1)] = 0
        grad_input[input[0].lt(-1)] = 0
        return grad_input

# Binarized to '+1' and '0'
class BinaryQuantizeZ(Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        out = torch.sign(input)
        out[out.lt(0)] = 0
        return out

    @staticmethod
    def backward(ctx, grad_output):
        input = ctx.saved_tensors
        grad_input = grad_output.clone()
        grad_input[input[0].gt(1)] = 0
        grad_input[input[0].lt(-1)] = 0
        return grad_input




class BiLinear(torch.nn.Linear):
    def __init__(self, in_features, out_features, bias=False, binary_act=True, alpha=1.0):
        super(BiLinear, self).__init__(in_features, out_features, bias=False)
        self.binary_act = binary_act
        self.output_ = None
        self.have_bias = bias

    def forward(self, input):
        bw = self.weight
        ba = input
        bw = BinaryQuantize().apply(bw)
        if self.binary_act:
            ba = BinaryQuantizeZ().apply(ba)
        #         print('BW is',bw)
        #         print('BA is',ba)
        if self.have_bias == True:
            output = F.linear(ba, bw, self.bias)
        else:
            #             print('dose not have bias')
            output = F.linear(ba, bw)
        self.output_ = output
        return output



class vggBiConv2d(torch.nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1,
                 bias=True, padding_mode='zeros'):
        super(vggBiConv2d, self).__init__(
            in_channels, out_channels, kernel_size, stride, padding, dilation,
            groups, bias, padding_mode)

    def forward(self, input):
        ba = input

        if input.size(1) != 3:
            ba = BinaryQuantizeZ().apply(ba)

        bw = self.weight
        bw = BinaryQuantize().apply(bw)
        #         ba = BinaryQuantizeZ().apply(ba)

        if self.padding_mode == 'circular':
            expanded_padding = ((self.padding[0] + 1) // 2, self.padding[0] // 2)
            return F.conv2d(F.pad(ba, expanded_padding, mode='circular'),
                            bw, self.bias, self.stride,
                            _single(0), self.dilation, self.groups)
        return F.conv2d(ba, bw, self.bias, self.stride,
                        self.padding, self.dilation, self.groups)

class BiConv2d(torch.nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1,
                 bias=True, binary_act=True, padding_mode='zeros'):
        super(BiConv2d, self).__init__(
            in_channels, out_channels, kernel_size, stride, padding, dilation,
            groups, bias, padding_mode)
        
        self.binary_act = binary_act


    def forward(self, input):
        ba = input

        # if input.size(1) != 3:
        if self.binary_act:
            ba = BinaryQuantizeZ().apply(ba)

        bw = self.weight
        bw = BinaryQuantize().apply(bw)
        #         ba = BinaryQuantizeZ().apply(ba)

        if self.padding_mode == 'circular':
            expanded_padding = ((self.padding[0] + 1) // 2, self.padding[0] // 2)
            return F.conv2d(F.pad(ba, expanded_padding, mode='circular'),
                            bw, self.bias, self.stride,
                            _single(0), self.dilation, self.groups)
        return F.conv2d(ba, bw, self.bias, self.stride,
                        self.padding, self.dilation, self.groups)

class AGLinear(torch.nn.Linear):
    def __init__(self, in_features, out_features, bias=False, binary_act=True, alpha = 1.0):
        super(AGLinear, self).__init__(in_features, out_features, bias=False)
        self.binary_act = binary_act
        self.output_ = None
        self.have_bias = bias

    def forward(self, input):
        bw = self.weight
        ba = input

        if self.binary_act:
            ba = BinaryQuantizeZ().apply(ba)

        if self.have_bias==True:
            output = F.linear(ba, bw, self.bias)
        else:

            output = F.linear(ba, bw)
        self.output_ = output
        return output

class AGConv2d(torch.nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1,  binary_act=True,
                 bias=False, padding_mode='zeros'):
        super(AGConv2d, self).__init__(
            in_channels, out_channels, kernel_size, stride, padding, dilation,

            groups, bias, padding_mode)
        
        self.binary_act = binary_act

    def forward(self, input):
        ba = input

        if self.binary_act:
            ba = BinaryQuantizeZ().apply(ba)

        bw = self.weight


        if self.padding_mode == 'circular':
            expanded_padding = ((self.padding[0] + 1) // 2, self.padding[0] // 2)
            return F.conv2d(F.pad(ba, expanded_padding, mode='circular'),
                            bw, self.bias, self.stride,
                            _single(0), self.dilation, self.groups)
        return F.conv2d(ba, bw, self.bias, self.stride,self.padding, self.dilation, self.groups)

## In-situ Training FC layer
class TILinear(nn.Linear):
    def __init__(self, in_features, out_features, sparsity=0.5, bias=False, binary_act=True, train_mask=256):
        super(TILinear, self).__init__(in_features, out_features, bias=False)
        self.binary_act = binary_act
        self.output_ = None
        self.have_bias = bias
        self.sparsity = sparsity

        self.scores = nn.Parameter(torch.Tensor(self.weight), requires_grad=True)
        nn.init.kaiming_uniform_(self.scores, a=math.sqrt(5))

        self.train_mask = nn.Parameter(train_mask, requires_grad=False)

        self.weight.requires_grad = False

    def forward(self, input):

        scores = self.scores * self.train_mask
        mask = BinaryQuantizeN().apply(scores)

        ba = input

        bw = self.weight
        bw = bw * mask

        bw = bw.to(torch.float32)
        #         print(bw.dtype)

        if self.binary_act:
            ba = BinaryQuantizeZ().apply(ba)
        if self.have_bias == True:

            output = F.linear(ba, bw, self.bias)
        else:
            #             print('dose not have bias')
            output = F.linear(ba, bw)
        self.output_ = output
        return output


# In-situ Training Conv2D layer
class TIConv2d(torch.nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1,
                 bias=False, padding_mode='zeros', binary_act=True, train_mask=torch.tensor(256)):
        super(TIConv2d, self).__init__(
            in_channels, out_channels, kernel_size, stride, padding, dilation,
            groups, bias, padding_mode)

        self.binary_act = binary_act
        self.output_ = None
        self.have_bias = bias
        self.sparsity = 0.5

        self.scores = nn.Parameter(torch.Tensor(self.weight), requires_grad=True)
        nn.init.kaiming_uniform_(self.scores, a=math.sqrt(5))
        train_mask = torch.empty_like(self.scores)
        self.train_mask = nn.Parameter(train_mask, requires_grad=False)
        self.weight.requires_grad = False

    def forward(self, input):
        scores = self.scores * self.train_mask
        mask = BinaryQuantizeN().apply(scores)

        ba = input

        if self.binary_act:
            ba = BinaryQuantizeZ().apply(ba)

        bw = self.weight
        bw = bw * mask

        bw = bw.to(torch.float32)

        #         if self.binary_act:
        #             ba = BinaryQuantizeZ().apply(ba)

        output = F.conv2d(ba, bw, self.bias, self.stride, self.padding, self.dilation, self.groups)

        #         bw = BinaryQuantize().apply(bw)
        # ba = BinaryQuantize().apply(ba)

        return output


# Score-based Training Function
class FlipMask(Function):
    @staticmethod
    def forward(ctx, scores, train_mask, k):
        # top k%
        max_score = torch.max(scores)
        scores = torch.where(train_mask == 0.0, max_score, scores)
        out = scores.clone()

        train_k = torch.count_nonzero(train_mask)

        _, idx = scores.flatten().sort()

        j = int(k * scores.numel())
        if j <= train_k:
            # flat_out and out access the same memory.
            flat_out = out.flatten()
            flat_out[idx[:j]] = -1  # FlIP
            flat_out[idx[j:]] = 1
        else:
            train_p = train_k / scores.numel()
            print('Super the max trained weights, the max is', train_p)
            assert j <= train_k

        return out

    @staticmethod
    def backward(ctx, g):

        return g, None, None

## Score-based Training FC layer
class MSLinear(nn.Linear):
    def __init__(self, in_features, out_features, sparsity, bias=False, binary_act=True, train_mask=256):
        super(MSLinear, self).__init__(in_features, out_features, bias=False)
        self.binary_act = binary_act
        self.output_ = None
        self.have_bias = bias
        self.sparsity = sparsity

        self.scores = nn.Parameter(torch.Tensor(self.weight), requires_grad=True)
        nn.init.kaiming_uniform_(self.scores, a=math.sqrt(5))

        self.train_mask = nn.Parameter(train_mask, requires_grad=False)

        self.weight.requires_grad = False

    def forward(self, input):
        #         scores = self.scores*self.train_mask
        mask = FlipMask.apply(self.scores, self.train_mask, self.sparsity)
        ba = input
        bw = self.weight
        bw = bw * mask
        bw = bw.to(torch.float32)
        if self.binary_act:
            ba = BinaryQuantizeZ().apply(ba)
        if self.have_bias == True:
            output = F.linear(ba, bw, self.bias)
        else:
            #             print('dose not have bias')
            output = F.linear(ba, bw)
        self.output_ = output
        return output


## Score-based Training Conv2D layer
class MSConv2d(torch.nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1,
                 bias=False, padding_mode='zeros', binary_act=True, sparsity=0.5, train_mask=torch.tensor(256)):
        super(MSConv2d, self).__init__(
            in_channels, out_channels, kernel_size, stride, padding, dilation,
            groups, bias, padding_mode)

        self.binary_act = binary_act
        self.output_ = None
        self.have_bias = bias

        self.sparsity = sparsity
        self.scores = nn.Parameter(torch.Tensor(self.weight), requires_grad=True)
        nn.init.kaiming_uniform_(self.scores, a=math.sqrt(5))
        self.train_mask = nn.Parameter(train_mask, requires_grad=False)

        self.weight.requires_grad = False

    def forward(self, input):
        mask = FlipMask.apply(self.scores, self.train_mask, self.sparsity)

        ba = input

        if self.binary_act:
            ba = BinaryQuantizeZ().apply(ba)
            # ba = BinaryQuantize().apply(ba)

        bw = self.weight
        bw = bw * mask

        bw = bw.to(torch.float32)

        output = F.conv2d(ba, bw, self.bias, self.stride, self.padding, self.dilation, self.groups)

        return output


# various_layer.py 末尾附近加
# various_layer.py 末尾（或合适位置）：

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, r: int = 8, alpha: float = 8.0, bias: bool = True):
        """
        base_linear: 已经加载好权重的 nn.Linear（比如 thbnn.Linear_2）
        r: LoRA 的秩
        alpha: LoRA scaling 因子
        """
        super(LoRALinear, self).__init__()

        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features

        # 冻结原始权重，作为基线 W0
        self.weight = nn.Parameter(base_linear.weight.data.clone(), requires_grad=False)
        if bias and base_linear.bias is not None:
            self.bias = nn.Parameter(base_linear.bias.data.clone(), requires_grad=False)
        else:
            self.bias = None

        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        # 注意这里的形状：
        # A: (in_features, r)
        # B: (out_features, r)
        self.A = nn.Parameter(torch.zeros(self.in_features, r))
        self.B = nn.Parameter(torch.zeros(self.out_features, r))

        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)

    def forward(self, x):
        # 基线输出：y0 = x @ W0^T
        base_out = F.linear(x, self.weight, self.bias)

        # LoRA 低秩补偿: Δy = x @ A @ B^T
        # h = x @ A  → F.linear(x, A.t())，其中 A.t(): (r, in_features)，weight.t() = A
        h = F.linear(x, self.A.t())           # (N, in_features) → (N, r)
        # Δy = h @ B^T → F.linear(h, B)，其中 B: (out_features, r)，weight.t() = B^T
        delta = F.linear(h, self.B) * self.scaling   # (N, out_features)

        return base_out + delta

# ===== Score-based BiLinear for Swin =====
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ScoreBiLinear(nn.Linear):
    """
    BiLinear 的 score-based 版本：
    - 冻结原始 weight
    - 训练 score 参数
    - 用 train_mask 约束可训练位置
    - 支持两种mask方式：
        mask_mode='flip'  -> 与 MSConv/MSLinear 一致，走 FlipMask(top-k)
        mask_mode='binary'-> BinaryQuantizeN(score * train_mask)
    """
    def __init__(self, in_features, out_features, bias=False,
                 binary_act=True, sparsity=0.1, mask_mode="flip"):
        super().__init__(in_features, out_features, bias=bias)

        self.binary_act = binary_act
        self.sparsity = float(sparsity)
        self.mask_mode = mask_mode
        self.output_ = None

        # 可训练 score
        self.score = nn.Parameter(torch.empty_like(self.weight), requires_grad=True)
        nn.init.kaiming_uniform_(self.score, a=math.sqrt(5))

        # 不训练的可训练位掩码（1=可更新, 0=锁死）
        self.train_mask = nn.Parameter(torch.ones_like(self.weight), requires_grad=False)

        # 冻结权重（关键）
        self.weight.requires_grad = False
        if self.bias is not None:
            self.bias.requires_grad = False

    def set_train_mask(self, mask: torch.Tensor):
        with torch.no_grad():
            self.train_mask.data.copy_(mask.to(self.train_mask.device, self.train_mask.dtype))

    def forward(self, input):
        ba = input

        # 与 BiLinear 保持一致：权重先二值化
        bw = BinaryQuantize().apply(self.weight)

        # 激活二值化
        if self.binary_act:
            ba = BinaryQuantizeZ().apply(ba)

        # score -> mask
        if self.mask_mode == "flip":
            # 与 MSConv2d/MSLinear 一致：FlipMask(scores, train_mask, sparsity)
            mask = FlipMask.apply(self.score, self.train_mask, self.sparsity)
        else:
            # 简化版：train_mask 约束 + 符号化
            mask = BinaryQuantizeN().apply(self.score * self.train_mask)

        bw = bw * mask
        out = F.linear(ba, bw, self.bias)
        self.output_ = out
        return out


@torch.no_grad()
def _copy_linear_weight_bias(dst: nn.Linear, src: nn.Linear):
    dst.weight.data.copy_(src.weight.data)
    if (dst.bias is not None) and (src.bias is not None):
        dst.bias.data.copy_(src.bias.data)


def replace_bilinear_with_score(model: nn.Module, sparsity=0.1, mask_mode="flip"):
    """
    递归把模型里的 BiLinear 替换为 ScoreBiLinear（模块名不变）
    用于：先load原ckpt，再转换到score-based恢复训练。
    """
    for name, child in list(model.named_children()):
        if isinstance(child, BiLinear):
            new_m = ScoreBiLinear(
                in_features=child.in_features,
                out_features=child.out_features,
                bias=(child.bias is not None),
                binary_act=getattr(child, "binary_act", True),
                sparsity=sparsity,
                mask_mode=mask_mode,
            ).to(child.weight.device)

            _copy_linear_weight_bias(new_m, child)
            setattr(model, name, new_m)
        else:
            replace_bilinear_with_score(child, sparsity=sparsity, mask_mode=mask_mode)
    return model


@torch.no_grad()
def set_score_bilinear_train_masks(model: nn.Module, mask_dict: dict):
    """
    按模块名把老化mask写进 ScoreBiLinear.train_mask
    mask_dict 的 key 用你原来 apply_aging_to_bilinear 返回的模块名。
    """
    for name, m in model.named_modules():
        if isinstance(m, ScoreBiLinear) and (name in mask_dict):
            mask = mask_dict[name].to(m.weight.device, m.weight.dtype)
            m.set_train_mask(mask)
