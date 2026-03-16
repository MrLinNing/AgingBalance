import argparse
from torchvision import datasets, transforms
from torch.autograd import Variable
import time
import torch.nn as nn
import os
import torch
from various_layer import BinaryQuantize
import torch.optim as optim
from utils import gen_convmask,AgePartConv,BitInvertConv,BitMapConv
import pandas as pd
from datetime import date, datetime
from resnet_models import BinResNet18, AGBinResNet18, MSBinResNet18
import numpy as np
import random

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


os.environ['CUDA_VISIBLE_DEVICES'] = '0'


def parse_args():
    parser = argparse.ArgumentParser()


    parser.add_argument('--ar_h', type=float, default=0.0, metavar='A',
                        help='hci aging ratio')
    parser.add_argument('--ar_n', type=float, default=0.0, metavar='A',
                        help='nbti aging ratio')
    parser.add_argument('--ac', type=float, default=0.9, metavar='AC',
                        help='aging column')
    parser.add_argument('--sp', type=float, default=0.1, metavar='SP',
                        help='sparsity')
    parser.add_argument('--devoltage', type=float, default=0.0094, metavar='LR',
                        help='deta voltage of single cell')
    parser.add_argument('--lr', type=float, default=0.0001, metavar='LR',
                        help='learning rate')
    parser.add_argument('--epochs', type=int, default=100, metavar='E')
    parser.add_argument('--al', type=int, default=10, metavar='L')

    args = parser.parse_args()
    return args



options = parse_args()
print(options)
setup_seed(10)

options_epochs = options.epochs
options_ar = options.ar_h  ## hci aging ratio

ac = options.ac

a_l = options.al
lr = options.lr

ar_n = options.ar_n  # nbti aging ratio


epochs = options_epochs
ar = options_ar

sp = options.sp

dv = options.devoltage

oriacc = []
ageacc = []

SAVE_DIR = 'HCI-Score-ResNet18'

t = datetime.fromtimestamp(time.time())
t = datetime.strftime(t, '%Y%m%d%H%MS')
SAVE_DIR = os.path.join(SAVE_DIR,f'Epochs{epochs}_detavoltage{dv}_AingColumn{ac}_hciAgingRate{ar}_nbtiAgingRate{ar_n}_AgingLayer{a_l}_learningrate{lr}_sparsity{sp}_{t}')

if not os.path.isdir(SAVE_DIR):
    os.makedirs(SAVE_DIR)
    names = os.path.join(SAVE_DIR, 'checkpoint')

dtype = torch.cuda.FloatTensor  # Uncomment this to run on GPU
device = torch.device("cuda:0")  # Uncomment this to run on GPU
torch.backends.cudnn.benchmark = True  # Uncomment this to run on GPU
best_prec1 = 0



print('==> Preparing data..')
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

trainset = datasets.CIFAR10(
    root='./data', train=True, download=True, transform=transform_train)
train_loader = torch.utils.data.DataLoader(
    trainset, batch_size=128, shuffle=True, num_workers=1)

testset = datasets.CIFAR10(
    root='./data', train=False, download=True, transform=transform_test)
test_loader = torch.utils.data.DataLoader(
    testset, batch_size=1000, shuffle=False, num_workers=1)

criterion = nn.CrossEntropyLoss().to(device)


def train(model, device, train_loader, optimizer, criterion, epoch):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):

        data, target = data.to(device), target.to(device)
        data, target = Variable(data), Variable(target)
        optimizer.zero_grad()
        output = model(data)

        loss = criterion(output, target)

        if epoch == 40:
            optimizer.param_groups[0]['lr'] = optimizer.param_groups[0]['lr'] * 0.1

        optimizer.zero_grad()
        loss.backward(retain_graph=True)
        optimizer.step()

        if batch_idx % 50 == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset),
                       100. * batch_idx / len(train_loader), loss.item()))


def test(smodel):
    smodel.eval()
    test_loss = 0
    correct = 0

    acc = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.cuda(), target.cuda()
            data, target = Variable(data), Variable(target)
            output = smodel(data)
            test_loss += criterion(output, target).item()  # sum up batch loss
            pred = output.data.max(1, keepdim=True)[1]  # get the index of the max log-probability
            correct += pred.eq(target.data.view_as(pred)).cpu().sum()

    test_loss /= len(test_loader.dataset)
    print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.3f}%)\n'.format(
        test_loss, correct, len(test_loader.dataset),
        100. * correct / len(test_loader.dataset)))
    acc = 100. * correct / len(test_loader.dataset)
    return acc


OR = BinResNet18()
# if args_cuda:
# #     torch.cuda.set_device(3)
#     model.cuda()
OR.cuda()
PATH = './ResNet_CheckPoint/BResNet18.pth'
checkpoint = torch.load(PATH)
OR.load_state_dict(checkpoint['state_dict'])

test_acc = checkpoint['best_prec1']
print(test_acc)
print('=====begin analyse acc==============')
print('original accuracy of BNN model is')
oracc = test(OR)
oriacc.append(oracc)

## collect params
## BN layer
bn = []
i = 0
for name, module in OR.named_modules():

    if 'BN' in name:
        #         print(name)
        #         print(module)
        bn_i = module
        bn.append(bn_i)
        i = i + 1
print(i)
## Conv Layer
cv = []
j = 0
for name, module in OR.named_modules():

    #     print(name)

    if 'BinConv2d' in name:
        #         print(name)
        #         print(module)
        bw = BinaryQuantize().apply(module.weight)
        #         print(bw.shape)
        cv.append(bw)
        j = j + 1

print(j)

thbnn = AGBinResNet18()
# thbnn = BiVGG('VGG11')
thbnn.cuda()
# print(thbnn)

## assign params

j = 0
# k=0
for name, module in thbnn.named_modules():

    if 'BinConv2d' in name:
        module.weight = torch.nn.Parameter(dv  * cv[j], requires_grad=False)
        j = j + 1

## BN layer

thbnn.BN1 = bn[0]
thbnn.layer1[0].BN1 = bn[1]
thbnn.layer1[0].BN2 = bn[2]
thbnn.layer1[1].BN1 = bn[3]
thbnn.layer1[1].BN2 = bn[4]
thbnn.layer2[0].BN1 = bn[5]
thbnn.layer2[0].BN2 = bn[6]
thbnn.layer2[0].shortcut.BN_3 = bn[7]

thbnn.layer2[1].BN1 = bn[8]
thbnn.layer2[1].BN2 = bn[9]
thbnn.layer3[0].BN1 = bn[10]
thbnn.layer3[0].BN2 = bn[11]
thbnn.layer3[0].shortcut.BN_3 = bn[12]

thbnn.layer3[1].BN1 = bn[13]
thbnn.layer3[1].BN2 = bn[14]
thbnn.layer4[0].BN1 = bn[15]
thbnn.layer4[0].BN2 = bn[16]
thbnn.layer4[0].shortcut.BN_3 = bn[17]

thbnn.layer4[1].BN1 = bn[18]
thbnn.layer4[1].BN2 = bn[19]

thbnn.BN2 = bn[20]

thbnn.Conv2d_1.weight = torch.nn.Parameter(OR.Conv2d_1.weight, requires_grad=False)
thbnn.Linear_2.weight = torch.nn.Parameter(OR.Linear_2.weight, requires_grad=False)
thbnn.Linear_2.bias = torch.nn.Parameter(OR.Linear_2.bias, requires_grad=False)

print('=====ACC on Unaged SRAM ==============')
oracc = test(thbnn)

## Aging
print('=====ACC on Aged SRAM ==============')
## ## collect params of original model
## BN layer

bn = []
i = 0
for name, module in OR.named_modules():

    if 'BN' in name:
        #         print(name)
        #         print(module)
        bn_i = module
        bn.append(bn_i)
        i = i + 1
print(i)

## Conv Layer
cv = []
j = 0
for name, module in OR.named_modules():

    #     print(name)

    if 'BinConv2d' in name:
        #         print(name)
        #         print(module)
        bw = BinaryQuantize().apply(module.weight)
        #         print(bw.shape)
        cv.append(bw)
        j = j + 1

print(j)


## generate nbti aging cell
mn_list = []
for i in range(len(cv)):
    if i > a_l:
        #         print(cv[i])
        m_t = torch.zeros_like(cv[i])
    #         print(m_t)
    else:

        m_t = gen_convmask(cv[i], ar_n)
    mn_list.append(m_t)

## generate HCI aging cell
m_list = []
for i in range(len(cv)):
    if i > a_l:
        #         print(cv[i])
        m_t = torch.zeros_like(cv[i])
    #         print(m_t)
    else:

        m_t = gen_convmask(cv[i], ar)
    m_list.append(m_t)

## Partially aged
mm_list = []

for i in range(len(cv)):

    if i > a_l:
        mm_t = m_list[i]

    else:
        mm_t = AgePartConv(m_list[i], int(ac * cv[i].shape[0]))

    mm_list.append(mm_t)

## generate new weights and tm matrix
bv_list = []
tm_list = []

for i in range(len(cv)):

    print('i is', i)

    bwi = cv[i]
    mi = m_list[i]
    mi_n = mn_list[i]

    if i > a_l:

        tmi = torch.ones_like(cv[i]) ## can train for all params
        bvi = dv * cv[i]  ## no aging:  dv=0.0094 v
    else:

        bwi_n,tmi = BitInvertConv(bwi,mi_n)   ## nbti effect


        # tmi = torch.ones_like(cv[i])  ## can train for all params
        bvi = BitMapConv(bwi_n, mi)  ##  aging mapping

    bv_list.append(bvi.cuda())
    tm_list.append(tmi.cuda())

thbnn = AGBinResNet18()
# thbnn = BiVGG('VGG11')
thbnn.cuda()

## assign params of Conv layer

j = 0
# k=0
for name, module in thbnn.named_modules():

    if 'BinConv2d' in name:
        module.weight = torch.nn.Parameter(bv_list[j], requires_grad=False)
        j = j + 1

## assign params of BN layer


thbnn.BN1 = bn[0]
thbnn.layer1[0].BN1 = bn[1]
thbnn.layer1[0].BN2 = bn[2]
thbnn.layer1[1].BN1 = bn[3]
thbnn.layer1[1].BN2 = bn[4]
thbnn.layer2[0].BN1 = bn[5]
thbnn.layer2[0].BN2 = bn[6]
thbnn.layer2[0].shortcut.BN_3 = bn[7]

thbnn.layer2[1].BN1 = bn[8]
thbnn.layer2[1].BN2 = bn[9]
thbnn.layer3[0].BN1 = bn[10]
thbnn.layer3[0].BN2 = bn[11]
thbnn.layer3[0].shortcut.BN_3 = bn[12]

thbnn.layer3[1].BN1 = bn[13]
thbnn.layer3[1].BN2 = bn[14]
thbnn.layer4[0].BN1 = bn[15]
thbnn.layer4[0].BN2 = bn[16]
thbnn.layer4[0].shortcut.BN_3 = bn[17]

thbnn.layer4[1].BN1 = bn[18]
thbnn.layer4[1].BN2 = bn[19]

thbnn.BN2 = bn[20]


## assign params for other layer
thbnn.Conv2d_1.weight = torch.nn.Parameter(OR.Conv2d_1.weight, requires_grad=False)
thbnn.Linear_2.weight = torch.nn.Parameter(OR.Linear_2.weight, requires_grad=False)
thbnn.Linear_2.bias = torch.nn.Parameter(OR.Linear_2.bias, requires_grad=False)

print('Aged accuracy of BNN model is')
agacc = test(thbnn)
ageacc.append(agacc)

tInn = MSBinResNet18()
tInn.cuda()

## assign params of Conv layer

j = 0
# k=0
for name, module in tInn.named_modules():

    if 'BinConv2d' in name:
        print('j is', j)

        module.weight = torch.nn.Parameter(bv_list[j], requires_grad=False)
        module.train_mask = torch.nn.Parameter(tm_list[j], requires_grad=False)
        module.sparsity = sp

        j = j + 1

print(j)

## assign params of BN layer

tInn.BN1 = bn[0]
tInn.layer1[0].BN1 = bn[1]
tInn.layer1[0].BN2 = bn[2]
tInn.layer1[1].BN1 = bn[3]
tInn.layer1[1].BN2 = bn[4]
tInn.layer2[0].BN1 = bn[5]
tInn.layer2[0].BN2 = bn[6]
tInn.layer2[0].shortcut.BN_3 = bn[7]

tInn.layer2[1].BN1 = bn[8]
tInn.layer2[1].BN2 = bn[9]
tInn.layer3[0].BN1 = bn[10]
tInn.layer3[0].BN2 = bn[11]
tInn.layer3[0].shortcut.BN_3 = bn[12]

tInn.layer3[1].BN1 = bn[13]
tInn.layer3[1].BN2 = bn[14]
tInn.layer4[0].BN1 = bn[15]
tInn.layer4[0].BN2 = bn[16]
tInn.layer4[0].shortcut.BN_3 = bn[17]

tInn.layer4[1].BN1 = bn[18]
tInn.layer4[1].BN2 = bn[19]

tInn.BN2 = bn[20]

## assign params for other layer
tInn.Conv2d_1.weight = torch.nn.Parameter(OR.Conv2d_1.weight, requires_grad=False)
tInn.Linear_2.weight = torch.nn.Parameter(OR.Linear_2.weight, requires_grad=False)
tInn.Linear_2.bias = torch.nn.Parameter(OR.Linear_2.bias, requires_grad=False)

print('=====Score-based training ==============')
criterion = nn.CrossEntropyLoss().to(device)
optimizer = optim.Adam([p for p in tInn.parameters() if p.requires_grad], lr=lr)

best_acc = 0
acc_hist = []

for epoch in range(1, epochs + 1):

    train(tInn, device, train_loader, optimizer, criterion, epoch)
    acc = test(tInn)
    acc_hist.append(acc)
    #     scheduler.step()

    if best_acc <= acc:
        best_acc = acc
        print(acc)
        print('Saving..')
        state = {
            'net': tInn.state_dict(),
            'acc': acc,
            'epoch': epoch,
            'Tracc_record': acc_hist,
            'orignal acc': oriacc,
            'aging': ageacc,
            'tm': tm_list,
            'bv': bv_list
        }

        torch.save(state, f'{names}.t7')

print('Best acc is ', best_acc)
print('acc_records are ', acc_hist)

