# models/transformer_placeholder.py
# 这是一个占位文件，说明如何接入 Transformer（例如 TransUNet）
# 真实工程中建议使用成熟实现（如 timm / segformer / TransUNet repo）
# 这里仅给出接口示例：get_model(name) 可以返回 UNet / Transformer / GNN
import torch
from .unet import UNet

def get_transformer_model(in_ch=3, out_ch=1):
    # TODO: 把真实的 Transformer 模型实现或引入第三方库
    # 目前返回一个小的 UNet 作为占位，训练流程一致
    return UNet(in_ch=in_ch, out_ch=out_ch, base_c=32)