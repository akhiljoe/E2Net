#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jan 13 12:00:52 2019

@author: Taha Emara  @email: taha@emaraic.com
"""
import torch 

import liteseg_mobilenet as mobilenet
import liteseg_efficientnet as efficientnet
import liteseg_mobilenetv3 as mobilenetv3
import liteseg_efficientnetlite as efficientnetlite

class LiteSeg():
    
        
    def build(backbone_network,modelpath,is_train=True,model_name='efficientnet-b0',feature_channels=1280):
                
        if backbone_network.lower() == 'mobilenet':
            net = mobilenet.RT(n_classes=19,pretrained=is_train)
        elif backbone_network.lower() == 'efficientnet':
            net = efficientnet.RT(n_classes=19,pretrained=is_train,model_name=model_name,feature_channels=feature_channels)
        elif backbone_network.lower() == 'mobilenetv3':
            net = mobilenetv3.RT(n_classes=19,pretrained=is_train,model_name=model_name,feature_channels=feature_channels)
        elif backbone_network.lower() == 'efficientnetlite':
            net = efficientnetlite.RT(n_classes=19,pretrained=is_train,model_name=model_name,feature_channels=feature_channels)
        else:
            raise NotImplementedError
            
        if modelpath is not None:
            net.load_state_dict(torch.load(modelpath))
            
        print("Using LiteSeg with",backbone_network)
        return net
        
            
    
