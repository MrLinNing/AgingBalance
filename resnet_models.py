from __future__ import print_function
import argparse
import torch
from torch.autograd import Function
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from various_layer import BiConv2d, AGConv2d, TIConv2d
from various_layer import MSConv2d


from various_layer import LoRALinear  # 刚刚新加的

class LoRAResNet18(nn.Module):
    def __init__(self, aged_model, r=8, alpha=8.0):
        super(LoRAResNet18, self).__init__()
        # 拷贝结构和参数引用
        self.Conv2d_1 = aged_model.Conv2d_1
        self.BN1 = aged_model.BN1
        self.layer1 = aged_model.layer1
        self.layer2 = aged_model.layer2
        self.layer3 = aged_model.layer3
        self.layer4 = aged_model.layer4

        # 用 LoRALinear 替换原来的 Linear_2
        self.Linear_2 = LoRALinear(aged_model.Linear_2, r=r, alpha=alpha, bias=True)
        self.BN2 = aged_model.BN2
        self.softmax = aged_model.softmax

    def forward(self, x):
        out = F.relu(self.BN1(self.Conv2d_1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        out = self.Linear_2(out)
        out = self.BN2(out)
        out = self.softmax(out)
        return out


class BinBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BinBasicBlock, self).__init__()
        self.BinConv2d_1 = BiConv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.BN1 = nn.BatchNorm2d(planes)
        self.BinConv2d_2 = BiConv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.BN2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            layers = []
            layers.append(
                ("BinConv2d_3", BiConv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False)))
            layers.append(("BN_3", nn.BatchNorm2d(self.expansion * planes)))
            layer_ord = OrderedDict(layers)
            self.shortcut = nn.Sequential(layer_ord)

    def forward(self, x):
        out = F.relu(self.BN1(self.BinConv2d_1(x)))
        out = self.BN2(self.BinConv2d_2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class BinResNet(nn.Module):
    # class BinResNet(BaseModel):
    def __init__(self, block, num_blocks, num_classes=10):
        super(BinResNet, self).__init__()
        self.in_planes = 64

        self.Conv2d_1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.BN1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        self.Linear_2 = nn.Linear(512 * block.expansion, num_classes)
        self.BN2 = nn.BatchNorm1d(num_classes)
        self.softmax = nn.LogSoftmax(dim=1)
        self.regime = {
            0: {'optimizer': 'Adam', 'betas': (0.9, 0.999), 'lr': 5e-3},
            17: {'lr': 1e-3},
            24: {'lr': 5e-4},
            30: {'lr': 1e-4},
            37: {'lr': 5e-5},
            45: {'lr': 1e-5}
        }

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.BN1(self.Conv2d_1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        out = self.Linear_2(out)
        out = self.BN2(out)
        out = self.softmax(out)
        return out


def BinResNet18():
    return BinResNet(BinBasicBlock, [2, 2, 2, 2])


##### HCI aging evaluation ######


class DIV_Trunc_layer(torch.nn.Module):
    def __init__(self,deta_v=0.0094):
        super(DIV_Trunc_layer, self).__init__()

        self.deta_voltage = deta_v

    def forward(self, input):
        # out = DIV_Trunc().apply(input)
        out = input / self.deta_voltage
        return out


## ADC for RRAM chip
class DIV_Trunc(Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
#         out = torch.sign(input)
        out = torch.div(input, 0.0094, rounding_mode='trunc')
        return out

    @staticmethod
    def backward(ctx, grad_output):
        # input = ctx.saved_tensors
        grad_input = grad_output
#         grad_input[input[0].gt(1)] = 0
#         grad_input[input[0].lt(-1)] = 0
        return grad_input

class AGBinBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(AGBinBasicBlock, self).__init__()
        self.BinConv2d_1 = AGConv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.BN1 = nn.BatchNorm2d(planes)
        self.BinConv2d_2 = AGConv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.BN2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        self.deta_voltage = 0.0094

        if stride != 1 or in_planes != self.expansion * planes:
            layers = []
            layers.append(
                ("BinConv2d_3", AGConv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False)))
            layers.append(("DIV_Layer", DIV_Trunc_layer(self.deta_voltage)))
            layers.append(("BN_3", nn.BatchNorm2d(self.expansion * planes)))
            layer_ord = OrderedDict(layers)
            self.shortcut = nn.Sequential(layer_ord)

    def forward(self, x):
        x1 = self.BinConv2d_1(x)
        # x1 = DIV_Trunc().apply(x1)
        x1 = x1 / self.deta_voltage
        out = F.relu(self.BN1(x1))

        out = self.BinConv2d_2(out)
        # out = DIV_Trunc().apply(out)
        out = out/ self.deta_voltage
        out = self.BN2(out)

        out += self.shortcut(x)

        out = F.relu(out)
        return out




class AGBinResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super(AGBinResNet, self).__init__()
        self.in_planes = 64

        self.Conv2d_1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.BN1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.Linear_2 = nn.Linear(512 * block.expansion, num_classes)
        self.BN2 = nn.BatchNorm1d(num_classes)
        self.softmax = nn.LogSoftmax(dim=1)
        self.regime = {
            0: {'optimizer': 'Adam', 'betas': (0.9, 0.999), 'lr': 5e-3},
            17: {'lr': 1e-3},
            24: {'lr': 5e-4},
            30: {'lr': 1e-4},
            37: {'lr': 5e-5},
            45: {'lr': 1e-5}
        }

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.BN1(self.Conv2d_1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        out = self.Linear_2(out)
        out = self.BN2(out)
        out = self.softmax(out)
        return out


def AGBinResNet18():
    return AGBinResNet(AGBinBasicBlock, [2, 2, 2, 2])



## In-situ Training
class MIBinBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(MIBinBasicBlock, self).__init__()
        self.BinConv2d_1 = TIConv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.BinConv2d_1.weight.requires_grad = False
        self.BN1 = nn.BatchNorm2d(planes)
        self.BinConv2d_2 = TIConv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.BinConv2d_2.weight.requires_grad = False
        self.BN2 = nn.BatchNorm2d(planes)
        self.deta_voltage = 0.0094   ### deta voltage

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            layers = []
            layers.append(
                ("BinConv2d_3", TIConv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False)))
            layers.append(("DIV_Layer", DIV_Trunc_layer(self.deta_voltage)))
            layers.append(("BN_3", nn.BatchNorm2d(self.expansion * planes)))
            layer_ord = OrderedDict(layers)
            self.shortcut = nn.Sequential(layer_ord)

    def forward(self, x):
        x1 = self.BinConv2d_1(x)
        # x1 = DIV_Trunc().apply(x1)
        x1 = x1 / self.deta_voltage
        out = F.relu(self.BN1(x1))


        out = self.BinConv2d_2(out)
        # out = DIV_Trunc().apply(out)
        out = out / self.deta_voltage
        out = self.BN2(out)

        out += self.shortcut(x)
        out = F.relu(out)
        return out


class MIBinResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super(MIBinResNet, self).__init__()
        self.in_planes = 64

        self.Conv2d_1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.Conv2d_1.weight.requires_grad = False

        self.BN1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        self.Linear_2 = nn.Linear(512 * block.expansion, num_classes)
        self.Linear_2.weight.requires_grad = False
        self.Linear_2.bias.requires_grad = False

        self.BN2 = nn.BatchNorm1d(num_classes)
        self.softmax = nn.LogSoftmax(dim=1)
        self.regime = {
            0: {'optimizer': 'Adam', 'betas': (0.9, 0.999), 'lr': 5e-3},
            17: {'lr': 1e-3},
            24: {'lr': 5e-4},
            30: {'lr': 1e-4},
            37: {'lr': 5e-5},
            45: {'lr': 1e-5}
        }


    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.BN1(self.Conv2d_1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        out = self.Linear_2(out)
        out = self.BN2(out)
        out = self.softmax(out)
        return out


def MIBinResNet18():
    return MIBinResNet(MIBinBasicBlock, [2, 2, 2, 2])


# Score-based training
class MSBinBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(MSBinBasicBlock, self).__init__()
        self.BinConv2d_1 = MSConv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.BinConv2d_1.weight.requires_grad = False
        self.BN1 = nn.BatchNorm2d(planes)
        self.BinConv2d_2 = MSConv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.BinConv2d_2.weight.requires_grad = False
        self.BN2 = nn.BatchNorm2d(planes)
        self.deta_voltage = 0.0094  ### deta voltage

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            layers = []
            layers.append(
                ("BinConv2d_3", MSConv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False)))
            layers.append(("DIV_Layer", DIV_Trunc_layer(self.deta_voltage)))
            layers.append(("BN_3", nn.BatchNorm2d(self.expansion * planes)))
            layer_ord = OrderedDict(layers)
            self.shortcut = nn.Sequential(layer_ord)

    def forward(self, x):
        x1 = self.BinConv2d_1(x)
        # x1 = DIV_Trunc().apply(x1)
        x1 = x1 / self.deta_voltage
        out = F.relu(self.BN1(x1))

        out = self.BinConv2d_2(out)
        # out = DIV_Trunc().apply(out)
        out = out / self.deta_voltage
        out = self.BN2(out)

        out += self.shortcut(x)
        out = F.relu(out)
        return out




class MSBinResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super(MSBinResNet, self).__init__()
        self.in_planes = 64

        self.Conv2d_1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.Conv2d_1.weight.requires_grad = False

        self.BN1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        self.Linear_2 = nn.Linear(512 * block.expansion, num_classes)
        self.Linear_2.weight.requires_grad = False
        self.Linear_2.bias.requires_grad = False

        self.BN2 = nn.BatchNorm1d(num_classes)
        self.softmax = nn.LogSoftmax(dim=1)
        self.regime = {
            0: {'optimizer': 'Adam', 'betas': (0.9, 0.999), 'lr': 5e-3},
            17: {'lr': 1e-3},
            24: {'lr': 5e-4},
            30: {'lr': 1e-4},
            37: {'lr': 5e-5},
            45: {'lr': 1e-5}
        }


    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.BN1(self.Conv2d_1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        out = self.Linear_2(out)
        out = self.BN2(out)
        out = self.softmax(out)
        return out

def MSBinResNet18():
    return MSBinResNet(MSBinBasicBlock, [2, 2, 2, 2])