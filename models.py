import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from various_layer import BiLinear, BiConv2d, AGLinear,AGConv2d,vggBiConv2d
from various_layer import TILinear,TIConv2d,MSLinear,MSConv2d
from collections import OrderedDict
from einops import rearrange, repeat
from torch import nn, einsum
import numpy as np

class BiVGG(nn.Module):
    def __init__(self, vgg_name):
        super(BiVGG, self).__init__()
        self.infl_ratio = 1

        # BiConv2d = BinConv2d
        # self.features = nn.Sequential(
        self.conv1 = vggBiConv2d(3, 128 * self.infl_ratio, kernel_size=3)
        self.bn1 = nn.BatchNorm2d(128 * self.infl_ratio)
        self.act1 = nn.Hardtanh(inplace=True)
        # self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = vggBiConv2d(128 * self.infl_ratio, 128 * self.infl_ratio, kernel_size=3)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bn2 = nn.BatchNorm2d(128 * self.infl_ratio)
        self.act2 = nn.Hardtanh(inplace=True)

        self.conv3 = vggBiConv2d(128 * self.infl_ratio, 256 * self.infl_ratio, kernel_size=3)
        self.bn3 = nn.BatchNorm2d(256 * self.infl_ratio)
        self.act3 = nn.Hardtanh(inplace=True)

        self.conv4 = vggBiConv2d(256 * self.infl_ratio, 256 * self.infl_ratio, kernel_size=3)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bn4 = nn.BatchNorm2d(256 * self.infl_ratio)
        self.act4 = nn.Hardtanh(inplace=True)

        self.conv5 = vggBiConv2d(256 * self.infl_ratio, 512 * self.infl_ratio, kernel_size=3, padding=0)
        self.bn5 = nn.BatchNorm2d(512 * self.infl_ratio)
        self.act5 = nn.Hardtanh(inplace=True)

        self.conv_out = vggBiConv2d(512 * self.infl_ratio, 512, kernel_size=3, padding=0)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bn = nn.BatchNorm2d(512)
        self.act = nn.Hardtanh(inplace=True)

        self.classifier = nn.Sequential(
            BiLinear(512 * 1 * 1, 1024),
            nn.BatchNorm1d(1024),
            nn.Hardtanh(inplace=True),
            # nn.Dropout(0.5),
            BiLinear(1024, 1024),
            nn.BatchNorm1d(1024),
            nn.Hardtanh(inplace=True),
            # nn.Dropout(0.5),
            # BiLinear(1024, 10,True), #Full Presicision
            BiLinear(1024, 10),
            nn.LogSoftmax(dim=1)
        )

        self.regime = {
            0: {'optimizer': 'Adam', 'betas': (0.9, 0.999), 'lr': 5e-3},
            40: {'lr': 1e-3},
            80: {'lr': 5e-4},
            100: {'lr': 1e-4},
            120: {'lr': 5e-5},
            140: {'lr': 1e-5}
        }

    def forward(self, x):
        x = self.act1(self.bn1(self.conv1(x)))  # [128, 128, 30, 30]
        x = self.act2(self.bn2(self.pool2(self.conv2(x))))
        x = self.act3(self.bn3(self.conv3(x)))
        x = self.act4(self.bn4(self.pool4(self.conv4(x))))
        x = self.act5(self.bn5(self.conv5(x)))
        # x = self.act5(self.conv5(x))
        x = self.conv_out(x)
        # x = self.pool(x)
        x = self.bn(x)
        x = self.act(x)
        x = x.view(-1, 512 * 1 * 1)
        x = self.classifier(x)

        return x


#BNN ResNet basicblock
class BinBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BinBasicBlock, self).__init__()
        self.BinConv2d_1 = BiConv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.BN1 = nn.BatchNorm2d(planes)
        self.BinConv2d_2 = BiConv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.BN2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            layers = []
            layers.append(("BinConv2d_3",BiConv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False)))
            layers.append(("BN_3",nn.BatchNorm2d(self.expansion*planes)))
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
        self.Linear_2 = nn.Linear(512*block.expansion, num_classes)
        self.BN2 = nn.BatchNorm1d(num_classes)
        self.softmax = nn.LogSoftmax(dim=1)
        self.regime = {
            0: {'optimizer': 'Adam', 'betas': (0.9, 0.999),'lr': 5e-3},
            17: {'lr': 1e-3},
            24: {'lr': 5e-4},
            30: {'lr': 1e-4},
            37: {'lr': 5e-5},
            45: {'lr': 1e-5}
        }

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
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
    return BinResNet(BinBasicBlock, [2,2,2,2])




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
        input = ctx.saved_tensors
        grad_input = grad_output
#         grad_input[input[0].gt(1)] = 0
#         grad_input[input[0].lt(-1)] = 0
        return grad_input

# Evaluation the accuracy HCI aging
class AGVGG_HCI(nn.Module):
    def __init__(self):
        super(AGVGG_HCI, self).__init__()
        self.infl_ratio = 1
        self.deta_voltage = 0.0094

        # BiConv2d = BinConv2d
        # self.features = nn.Sequential(
        self.conv1 = AGConv2d(3, 128 * self.infl_ratio, kernel_size=3)
        self.bn1 = nn.BatchNorm2d(128 * self.infl_ratio)
        self.act1 = nn.Hardtanh(inplace=True)
        # self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = AGConv2d(128 * self.infl_ratio, 128 * self.infl_ratio, kernel_size=3)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bn2 = nn.BatchNorm2d(128 * self.infl_ratio)
        self.act2 = nn.Hardtanh(inplace=True)

        self.conv3 = AGConv2d(128 * self.infl_ratio, 256 * self.infl_ratio, kernel_size=3)
        self.bn3 = nn.BatchNorm2d(256 * self.infl_ratio)
        self.act3 = nn.Hardtanh(inplace=True)

        self.conv4 = AGConv2d(256 * self.infl_ratio, 256 * self.infl_ratio, kernel_size=3)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bn4 = nn.BatchNorm2d(256 * self.infl_ratio)
        self.act4 = nn.Hardtanh(inplace=True)

        self.conv5 = AGConv2d(256 * self.infl_ratio, 512 * self.infl_ratio, kernel_size=3, padding=0)
        self.bn5 = nn.BatchNorm2d(512 * self.infl_ratio)
        self.act5 = nn.Hardtanh(inplace=True)

        self.conv_out = AGConv2d(512 * self.infl_ratio, 512, kernel_size=3, padding=0)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bn = nn.BatchNorm2d(512)
        self.act = nn.Hardtanh(inplace=True)

        self.fc1 = AGLinear(512 * 1 * 1, 1024)
        self.fbn1 = nn.BatchNorm1d(1024)
        self.fact1 = nn.Hardtanh(inplace=True)

        self.fc2 = AGLinear(1024, 1024)
        self.fbn2 = nn.BatchNorm1d(1024)
        self.fact2 = nn.Hardtanh(inplace=True)

        self.fc3 = AGLinear(1024, 10)
        self.logsoft = nn.LogSoftmax(dim=1)

    def forward(self, x):
        ## conv1
        x = self.conv1(x)
        x=x/self.deta_voltage
        # x = DIV_Trunc().apply(x)
        x = self.act1(self.bn1(x))  # [128, 128, 30, 30]

        ## conv2
        x = self.conv2(x)
        x = x / self.deta_voltage
        #         x=x/0.0094
        # x = DIV_Trunc().apply(x)
        x = self.act2(self.bn2(self.pool2(x)))

        ## conv3
        x = self.conv3(x)
        x = x / self.deta_voltage
        #         x=x/0.0094
        # x = DIV_Trunc().apply(x)
        x = self.act3(self.bn3(x))

        ## conv4
        x = self.conv4(x)
        x = x / self.deta_voltage
        #         x=x/0.0094
        # x = DIV_Trunc().apply(x)
        x = self.act4(self.bn4(self.pool4(x)))

        ## conv5
        x = self.conv5(x)
        x = x / self.deta_voltage
        #         x=x/0.0094
        # x = DIV_Trunc().apply(x)
        x = self.act5(self.bn5(x))

        ## conv6
        x = self.conv_out(x)
        x = x / self.deta_voltage
        #         x=x/0.0094
        # x = DIV_Trunc().apply(x)
        # x = self.pool(x)
        x = self.bn(x)
        x = self.act(x)

        ## flatten
        x = x.view(-1, 512 * 1 * 1)
        #         print(x.shape)

        ## fc1
        x = self.fc1(x)
        x = x / self.deta_voltage
        #         x=x/0.0094
        # x = DIV_Trunc().apply(x)
        x = self.fbn1(x)
        x = self.fact1(x)

        ## fc2
        x = self.fc2(x)
        x = x / self.deta_voltage
        #         x=x/0.0094
        # x = DIV_Trunc().apply(x)
        x = self.fbn2(x)
        x = self.fact2(x)

        ##fc3
        x = self.fc3(x)
        x = x / self.deta_voltage
        #         x=x/0.0094
        # x = DIV_Trunc().apply(x)
        x = self.logsoft(x)
        return x


# In-situ Training
class ITVGG_HCI(nn.Module):
    def __init__(self, tm):
        super(ITVGG_HCI, self).__init__()

        self.tm1 = tm[0]
        self.tm2 = tm[1]
        self.tm3 = tm[2]
        self.tm4 = tm[3]
        self.tm5 = tm[4]
        self.tm6 = tm[5]
        self.tm7 = tm[6]
        self.tm8 = tm[7]
        self.tm9 = tm[8]

        self.infl_ratio = 1
        self.deta_voltage = 0.0094

        # BiConv2d = BinConv2d
        # self.features = nn.Sequential(
        self.conv1 = TIConv2d(3, 128 * self.infl_ratio, kernel_size=3, train_mask=self.tm1)
        self.bn1 = nn.BatchNorm2d(128 * self.infl_ratio)
        self.act1 = nn.Hardtanh(inplace=True)
        # self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = TIConv2d(128 * self.infl_ratio, 128 * self.infl_ratio, kernel_size=3, train_mask=self.tm2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bn2 = nn.BatchNorm2d(128 * self.infl_ratio)
        self.act2 = nn.Hardtanh(inplace=True)

        self.conv3 = TIConv2d(128 * self.infl_ratio, 256 * self.infl_ratio, kernel_size=3, train_mask=self.tm3)
        self.bn3 = nn.BatchNorm2d(256 * self.infl_ratio)
        self.act3 = nn.Hardtanh(inplace=True)

        self.conv4 = TIConv2d(256 * self.infl_ratio, 256 * self.infl_ratio, kernel_size=3, train_mask=self.tm4)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bn4 = nn.BatchNorm2d(256 * self.infl_ratio)
        self.act4 = nn.Hardtanh(inplace=True)

        self.conv5 = TIConv2d(256 * self.infl_ratio, 512 * self.infl_ratio, kernel_size=3, padding=0,
                              train_mask=self.tm5)
        self.bn5 = nn.BatchNorm2d(512 * self.infl_ratio)
        self.act5 = nn.Hardtanh(inplace=True)

        self.conv_out = TIConv2d(512 * self.infl_ratio, 512, kernel_size=3, padding=0, train_mask=self.tm6)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bn = nn.BatchNorm2d(512)
        self.act = nn.Hardtanh(inplace=True)

        self.fc1 = TILinear(512 * 1 * 1, 1024, train_mask=self.tm7)
        self.fbn1 = nn.BatchNorm1d(1024)
        self.fact1 = nn.Hardtanh(inplace=True)

        self.fc2 = TILinear(1024, 1024, train_mask=self.tm8)
        self.fbn2 = nn.BatchNorm1d(1024)
        self.fact2 = nn.Hardtanh(inplace=True)

        self.fc3 = TILinear(1024, 10, train_mask=self.tm9)
        self.logsoft = nn.LogSoftmax(dim=1)

    def forward(self, x):
        ## conv1
        x = self.conv1(x)
        # x = DIV_Trunc().apply(x)
        x = x / self.deta_voltage
        x = self.act1(self.bn1(x))  # [128, 128, 30, 30]

        ## conv2
        x = self.conv2(x)
        # x = DIV_Trunc().apply(x)
        x = x / self.deta_voltage
        x = self.act2(self.bn2(self.pool2(x)))

        ## conv3
        x = self.conv3(x)
        # x = DIV_Trunc().apply(x)
        x = x / self.deta_voltage
        x = self.act3(self.bn3(x))

        ## conv4
        x = self.conv4(x)
        # x = DIV_Trunc().apply(x)
        x = x / self.deta_voltage
        x = self.act4(self.bn4(self.pool4(x)))

        ## conv5
        x = self.conv5(x)
        # x = DIV_Trunc().apply(x)
        x = x / self.deta_voltage
        x = self.act5(self.bn5(x))

        ## conv6
        x = self.conv_out(x)
        # x = DIV_Trunc().apply(x)
        x = x / self.deta_voltage
        x = self.bn(x)
        x = self.act(x)

        ## flatten
        x = x.view(-1, 512 * 1 * 1)
        #         print(x.shape)

        ## fc1
        x = self.fc1(x)
        # x = DIV_Trunc().apply(x)
        x = x / self.deta_voltage
        x = self.fbn1(x)
        x = self.fact1(x)

        ## fc2
        x = self.fc2(x)
        # x = DIV_Trunc().apply(x)
        x = x / self.deta_voltage
        x = self.fbn2(x)
        x = self.fact2(x)

        ##fc3
        x = self.fc3(x)
        # x = DIV_Trunc().apply(x)
        x = x / self.deta_voltage
        x = self.logsoft(x)
        return x


# Score-based Training
class MSVGG_HCI(nn.Module):
    def __init__(self, sp, tm):
        super(MSVGG_HCI, self).__init__()

        self.tm1 = tm[0]
        self.tm2 = tm[1]
        self.tm3 = tm[2]
        self.tm4 = tm[3]
        self.tm5 = tm[4]
        self.tm6 = tm[5]
        self.tm7 = tm[6]
        self.tm8 = tm[7]
        self.tm9 = tm[8]

        self.sp = sp

        self.infl_ratio = 1
        self.deta_voltage = 0.0094

        # BiConv2d = BinConv2d
        # self.features = nn.Sequential(
        self.conv1 = MSConv2d(3, 128 * self.infl_ratio, kernel_size=3, sparsity=self.sp, train_mask=self.tm1)
        self.bn1 = nn.BatchNorm2d(128 * self.infl_ratio)
        self.act1 = nn.Hardtanh(inplace=True)
        # self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = MSConv2d(128 * self.infl_ratio, 128 * self.infl_ratio, kernel_size=3, sparsity=self.sp,
                              train_mask=self.tm2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bn2 = nn.BatchNorm2d(128 * self.infl_ratio)
        self.act2 = nn.Hardtanh(inplace=True)

        self.conv3 = MSConv2d(128 * self.infl_ratio, 256 * self.infl_ratio, kernel_size=3, sparsity=self.sp,
                              train_mask=self.tm3)
        self.bn3 = nn.BatchNorm2d(256 * self.infl_ratio)
        self.act3 = nn.Hardtanh(inplace=True)

        self.conv4 = MSConv2d(256 * self.infl_ratio, 256 * self.infl_ratio, kernel_size=3, sparsity=self.sp,
                              train_mask=self.tm4)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bn4 = nn.BatchNorm2d(256 * self.infl_ratio)
        self.act4 = nn.Hardtanh(inplace=True)

        self.conv5 = MSConv2d(256 * self.infl_ratio, 512 * self.infl_ratio, kernel_size=3, padding=0, sparsity=self.sp,
                              train_mask=self.tm5)
        self.bn5 = nn.BatchNorm2d(512 * self.infl_ratio)
        self.act5 = nn.Hardtanh(inplace=True)

        self.conv_out = MSConv2d(512 * self.infl_ratio, 512, kernel_size=3, padding=0, sparsity=self.sp,
                                 train_mask=self.tm6)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bn = nn.BatchNorm2d(512)
        self.act = nn.Hardtanh(inplace=True)

        self.fc1 = MSLinear(512 * 1 * 1, 1024, sparsity=self.sp, train_mask=self.tm7)
        self.fbn1 = nn.BatchNorm1d(1024)
        self.fact1 = nn.Hardtanh(inplace=True)

        self.fc2 = MSLinear(1024, 1024, sparsity=self.sp, train_mask=self.tm8)
        self.fbn2 = nn.BatchNorm1d(1024)
        self.fact2 = nn.Hardtanh(inplace=True)

        self.fc3 = MSLinear(1024, 10, sparsity=self.sp, train_mask=self.tm9)
        self.logsoft = nn.LogSoftmax(dim=1)

    def forward(self, x):
        ## conv1
        x = self.conv1(x)
        # x = DIV_Trunc().apply(x)
        x = x / self.deta_voltage
        x = self.act1(self.bn1(x))  # [128, 128, 30, 30]

        ## conv2
        x = self.conv2(x)
        # x = DIV_Trunc().apply(x)
        x = x / self.deta_voltage
        x = self.act2(self.bn2(self.pool2(x)))

        ## conv3
        x = self.conv3(x)
        # x = DIV_Trunc().apply(x)
        x = x / self.deta_voltage
        x = self.act3(self.bn3(x))

        ## conv4
        x = self.conv4(x)
        # x = DIV_Trunc().apply(x)
        x = x / self.deta_voltage
        x = self.act4(self.bn4(self.pool4(x)))

        ## conv5
        x = self.conv5(x)
        # x = DIV_Trunc().apply(x)
        x = x / self.deta_voltage
        x = self.act5(self.bn5(x))

        ## conv6
        x = self.conv_out(x)
        # x = DIV_Trunc().apply(x)
        x = x / self.deta_voltage
        x = self.bn(x)
        x = self.act(x)

        ## flatten
        x = x.view(-1, 512 * 1 * 1)
        #         print(x.shape)

        ## fc1
        x = self.fc1(x)
        # x = DIV_Trunc().apply(x)
        x = x / self.deta_voltage
        x = self.fbn1(x)
        x = self.fact1(x)

        ## fc2
        x = self.fc2(x)
        # x = DIV_Trunc().apply(x)
        x = x / self.deta_voltage
        x = self.fbn2(x)
        x = self.fact2(x)

        ##fc3
        x = self.fc3(x)
        # x = DIV_Trunc().apply(x)
        x = x / self.deta_voltage
        x = self.logsoft(x)
        return x
    


#BNN ResNet basicblock
class BinBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BinBasicBlock, self).__init__()
        self.BinConv2d_1 = BiConv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.BN1 = nn.BatchNorm2d(planes)
        self.BinConv2d_2 = BiConv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.BN2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            layers = []
            layers.append(("BinConv2d_3",BiConv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False)))
            layers.append(("BN_3",nn.BatchNorm2d(self.expansion*planes)))
            layer_ord = OrderedDict(layers)
            self.shortcut = nn.Sequential(layer_ord)

    def forward(self, x):
        out = F.relu(self.BN1(self.BinConv2d_1(x)))
        out = self.BN2(self.BinConv2d_2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class BinResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super(BinResNet, self).__init__()
        self.in_planes = 64

        self.Conv2d_1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.BN1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.Linear_2 = nn.Linear(512*block.expansion, num_classes)
        self.BN2 = nn.BatchNorm1d(num_classes)
        self.softmax = nn.LogSoftmax(dim=1)
        self.regime = {
            0: {'optimizer': 'Adam', 'betas': (0.9, 0.999),'lr': 5e-3},
            17: {'lr': 1e-3},
            24: {'lr': 5e-4},
            30: {'lr': 1e-4},
            37: {'lr': 5e-5},
            45: {'lr': 1e-5}
        }

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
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
    return BinResNet(BinBasicBlock, [2,2,2,2])



