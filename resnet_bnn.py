from __future__ import print_function
from models import *
import torch.optim as optim
from utils import *
from collections import Counter
import pandas as pd
import torch
import torchvision
from torchvision import transforms
import random
import numpy as np

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

setup_seed(10)


dtype = torch.cuda.FloatTensor  # Uncomment this to run on GPU
device = torch.device("cuda:0")  # Uncomment this to run on GPU
start_epoch = 1
epochs = 101
torch.backends.cudnn.benchmark = True  # Uncomment this to run on GPU

# Accuracy
def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res = []
        for k in topk:
            correct_k = correct[:k].contiguous().view(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res

def train(train_loader, model, criterion, optimizer, epoch):
    # switch to train mode
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')
    progress = ProgressMeter(
        len(train_loader),
        [losses, top1, top5],
        prefix="Epoch: [{}]".format(epoch))
    model.train()
    add_param = []
    for i, (images, target) in enumerate(train_loader):

        # compute output
        output = model(images.type(dtype))
        # print(f'output.shape {output.shape}')
        # print(f'target.shape {target.shape}')
        loss = criterion(output, target.to(device))

        # measure accuracy and record loss
        acc1, acc5 = accuracy(output, target.to(device), topk=(1, 5))
        losses.update(loss.detach().item(), images.size(0))
        top1.update(acc1[0], images.size(0))
        top5.update(acc5[0], images.size(0))
        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        # if i % 100 == 0:
            # progress.display(i)
    print("epoch : {}, accuray: {},Loss : {} ".format(epoch, top1.avg, losses.avg))
    import numpy as np
    add_param.append(epoch)
    add_param.append(losses.avg)
    add_param.append((top1.avg).tolist())
    add_param.append((top5.avg).tolist())
    trainframe.loc[epoch] = add_param


def validate(val_loader, model, criterion, epoch):
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')
    progress = ProgressMeter(
        len(val_loader),
        [losses, top1, top5],
        prefix='Test: ')
    # switch to evaluate mode
    model.eval()

    with torch.no_grad():
        add_param = []
        add_param.append(epoch)
        for i, (images, target) in enumerate(val_loader):
            # compute output
            output = model(images.type(dtype))
            loss = criterion(output, target.to(device))

            # measure accuracy and record loss
            acc1, acc5 = accuracy(output, target.to(device), topk=(1, 5))
            losses.update(loss.detach().item(), images.size(0))
            top1.update(acc1[0], images.size(0))
            top5.update(acc5[0], images.size(0))
            # if i % 100 == 0:
            #     progress.display(i)
        add_param.append(losses.avg)
        add_param.append((top1.avg).tolist())
        add_param.append((top5.avg).tolist())
        testframe.loc[epoch] = add_param
        print("Test epoch : {}, accuray: {},Loss : {} ".format(epoch, top1.avg, losses.avg))
        return top1.avg






# trainframe = pd.DataFrame(columns =['epoch','loss','accuracy1','accuracy5','fc1P1','fc1N1','fc2P1','fc2N1','fc3P1','fc3N1','fc4P1','fc4N1'])
trainframe = pd.DataFrame(columns=['epoch', 'loss', 'accuracy1', 'accuracy5'])
testframe = pd.DataFrame(columns=['epoch', 'loss', 'accuracy1', 'accuracy5'])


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

trainset = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=True, transform=transform_train)
train_loader = torch.utils.data.DataLoader(
    trainset, batch_size=128, shuffle=True, num_workers=1)

testset = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=True, transform=transform_test)
test_loader = torch.utils.data.DataLoader(
    testset, batch_size=1000, shuffle=False, num_workers=1)


model = BinResNet18()
criterion = nn.CrossEntropyLoss()
criterion.type(dtype)
model.type(dtype)


best_prec1 = 0
lr = 0.01
momentum = 0.9
weight_decay = 1e-4
optimizer = optim.Adam(model.parameters(),lr = lr)
# optimizer = torch.optim.SGD(model.parameters(), lr=lr)
regime = getattr(model, 'regime', {0: {'optimizer': optimizer,
                                       'lr': lr,
                                       'momentum': momentum,
                                       'weight_decay': weight_decay}})

name = 'BResNet18.pth'
for epoch in range(start_epoch, epochs):
    optimizer = adjust_optimizer(optimizer, epoch, regime)
    train(train_loader, model, criterion, optimizer, epoch)
    acc1 = validate(test_loader, model, criterion, epoch)
    is_best = acc1 > best_prec1
    best_prec1 = max(acc1, best_prec1)

    if is_best:
        save_checkpoint({
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'best_prec1': best_prec1,
        }, is_best, save_path="ResNet_CheckPoint", filename=name)
        print(lr)
        trainframe.to_excel("ResNet_CheckPoint/BNN_Cifar10_train_regime_new.xlsx")
        testframe.to_excel("ResNet_CheckPoint/BNN_Cifar10_test_regime_new.xlsx")

print(trainframe, testframe)