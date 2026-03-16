#!/bin/bash


## nbit

python -u score_based_train.py --ar_n 0.5 --ar_h 0 --al 10 --ac 0.9 --sp 0.05 | tee -a score_train_resnet.log

# hci
python -u score_based_train.py --ar_n 0.0 --ar_h 0.5 --al 17 --ac 0.9 --sp 0.05 | tee -a score_train_resnet.log















