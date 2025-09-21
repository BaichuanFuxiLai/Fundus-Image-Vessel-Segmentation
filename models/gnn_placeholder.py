# models/gnn_placeholder.py
# GNN 通常用于概率图的后处理或结构化修正，这里给出占位接口
import torch
import torch.nn as nn
from models.unet import UNet

class SimpleRefineNN(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base = base_model
        # 后处理小网络：把概率和原图融合再细化
        self.refine = nn.Sequential(
            nn.Conv2d(4, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1)
        )
    def forward(self, x):
        prob = self.base(x)
        inp = torch.cat([x, prob], dim=1)
        out = torch.sigmoid(self.refine(inp))
        return out

def get_gnn_like_refiner(in_ch=3, out_ch=1):
    base = UNet(in_ch=in_ch, out_ch=1, base_c=32)
    return SimpleRefineNN(base)