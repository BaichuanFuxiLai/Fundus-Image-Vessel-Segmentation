# utils/laplacian.py
# 拉普拉斯金字塔分解与保存工具
import cv2
import numpy as np
import os

def laplacian_pyramid(img_rgb, levels=3):
    # img_rgb: HxWx3 float in [0,1]
    gp = [img_rgb]
    for i in range(levels):
        down = cv2.pyrDown((gp[-1]*255).astype('uint8'))
        down = down.astype('float32')/255.0
        gp.append(down)
    lp = []
    for i in range(levels):
        size = (gp[i].shape[1], gp[i].shape[0])
        up = cv2.pyrUp((gp[i+1]*255).astype('uint8'), dstsize=size).astype('float32')/255.0
        lap = gp[i] - up
        lp.append(lap)
    lp.append(gp[-1])
    return lp

def save_pyramid_layers(lp_list, out_dir, prefix='lap'):
    os.makedirs(out_dir, exist_ok=True)
    for i, layer in enumerate(lp_list):
        mn, mx = float(np.min(layer)), float(np.max(layer))
        norm = ((layer - mn) / (mx - mn + 1e-12) * 255.0).astype('uint8')
        save_path = os.path.join(out_dir, f'{prefix}_level_{i}.png')
        # cv2 expects BGR
        cv2.imwrite(save_path, cv2.cvtColor(norm, cv2.COLOR_RGB2BGR))