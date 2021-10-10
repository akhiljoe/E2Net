#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep 22 02:14:32 2021

@author: Akhil Joe
"""
import torch.nn as nn
import torch.nn.functional as F
import torch
import math

# import EfficientNet
import aspp
from separableconv import SeparableConv2d 
from eff_utils import get_same_padding_conv2d
import EfficientNetLite


class RT(nn.Module):
    
    def __init__(self, n_classes=19,PRETRAINED_WEIGHTS=".", pretrained=True,model_name='efficientnet_lite0',feature_channels=1280):
        
        super(RT, self).__init__()
        print("LiteSeg-"+model_name+"...")
        # self._global_params = global_params
        # image_size = global_params.image_size
        image_size = 224
        Conv2d = get_same_padding_conv2d(image_size=image_size)
        self._conv_stem_low_1 = Conv2d(3, 3, kernel_size=3, stride=2, bias=False)
        self._conv_stem_low_2 = Conv2d(3, 24, kernel_size=3, stride=2, bias=False)

        # self.eff_features=EfficientNet.EfficientNet.from_name('efficientnet-b0')
        self.efflite_features=EfficientNetLite.build_efficientnet_lite(model_name, 19)
        
        # if pretrained:
        #     state_dict = torch.load(PRETRAINED_WEIGHTS)
        #     self.mobile_features.load_state_dict(state_dict)
        
        rates = [1, 3, 6, 9]



        # optimizing initial layers

        self.initial_conv2d = nn.Conv2d(3, 13, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False)
        self.initial_maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)
        self.initial_batchnorm = nn.BatchNorm2d(16, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        self.initial_conv2d_2 = nn.Conv2d(16, 24, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False)
        
        #reduce overfitting
        self.dropout = nn.Dropout2d(0.25)

        
        self.aspp1 = aspp.ASPP(feature_channels, 96, rate=rates[0])
        self.aspp2 = aspp.ASPP(feature_channels, 96, rate=rates[1])
        self.aspp3 = aspp.ASPP(feature_channels, 96, rate=rates[2])
        self.aspp4 = aspp.ASPP(feature_channels, 96, rate=rates[3])


        # self.aspp1 = aspp.ASPP(1408, 96, rate=rates[0])
        # self.aspp2 = aspp.ASPP(1408, 96, rate=rates[1])
        # self.aspp3 = aspp.ASPP(1408, 96, rate=rates[2])
        # self.aspp4 = aspp.ASPP(1408, 96, rate=rates[3])

        self.relu = nn.ReLU() #version 3
        # self.elu = nn.ELU()    #version 3
        self.global_avg_pool = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)),
                                             nn.Conv2d(feature_channels, 96, 1, stride=1, bias=False),
                                             nn.BatchNorm2d(96), #version 3
                                             nn.ReLU()) #version 3
                                            #  nn.ELU()) #version 3
        #self.conv1 = nn.Conv2d(480+1280, 96, 1, bias=False)
        self.conv1 =SeparableConv2d(480+feature_channels,96,1)
        self.bn1 = nn.BatchNorm2d(96)

        #adopt [1x1, 48] for channel reduction.
        #self.conv2 = nn.Conv2d(24, 32, 1, bias=False)
        #self.bn2 = nn.BatchNorm2d(32)
    
        self.last_conv = nn.Sequential(#nn.Conv2d(24+96, 96, kernel_size=3, stride=1, padding=1, bias=False),
                                       SeparableConv2d(24+96,96,3,1,1),
                                       nn.BatchNorm2d(96), # version 3
                                       nn.ReLU(), #version 3
                                    #    nn.ELU(), #version 3
                                       #nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1, bias=False),
                                       SeparableConv2d(96,96,3,1,1),
                                       nn.BatchNorm2d(96), #version 3
                                       nn.ReLU(), #version 3
                                    #    nn.ELU(), #version 3
                                       nn.Conv2d(96, n_classes, kernel_size=1, stride=1))
        
    def forward(self, input):
        
        # x, low_level_features = self.eff_features(input)
        # print("input size: ",input.size())

        # optimizing initial layers
        main_branch = self.initial_conv2d(input)
        # print("main_branch size: ",main_branch.size())
        ext_branch = self.initial_maxpool(input)
        # print("\n")
        # print("ext_branch size:",ext_branch.size())
        low_level_features = torch.cat((main_branch,ext_branch), dim=1)
        # print("low_level_features after concat size:",low_level_features.size())
        # print("\n")
        low_level_features = self.initial_batchnorm(low_level_features)
        low_level_features = self.relu(low_level_features)
        low_level_features = self.initial_conv2d_2(low_level_features)
        
        #reduce overfitting
        low_level_features = self.dropout(low_level_features)
        

        # low_level_features = self._conv_stem_low_2(self._conv_stem_low_1(input)) #version 4
        x = self.efflite_features(input)
        # print("size of x: ",x.size())
        # print("shape of low level features: ",low_level_features.size())
        x1 = self.aspp1(x)
        x2 = self.aspp2(x)
        x3 = self.aspp3(x)
        x4 = self.aspp4(x)
        x5 = self.global_avg_pool(x)
        x5 = F.interpolate(x5, size=x4.size()[2:], mode='bilinear', align_corners=True)

        x = torch.cat((x,x1, x2, x3, x4, x5), dim=1)
        x = self.dropout(x)
        #print('after aspp cat',x.size())
        x = self.conv1(x)
        x = self.bn1(x) #version 3
        x = self.relu(x) #version 3
        # x = self.elu(x) #version 3
        x = F.interpolate(x, size=(int(math.ceil(input.size()[-2]/4)),
                                int(math.ceil(input.size()[-1]/4))), mode='bilinear', align_corners=True)
       # ablation=torch.max(low_level_features, 1)[1]
        #print('after con on aspp output',x.size())

        ##comment to remove low feature
        #low_level_features = self.conv2(low_level_features)
        #low_level_features = self.bn2(low_level_features)
        #low_level_features = self.relu(low_level_features)
        #print("low",low_level_features.size())
        
        x = torch.cat((x, low_level_features), dim=1)
        x = self.dropout(x)
        #print('after cat low feature with output of aspp',x.size())

        x = self.last_conv(x)
        x = F.interpolate(x, size=input.size()[2:], mode='bilinear', align_corners=True)

        return x#,ablation

    def freeze_bn(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    def __init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
