# main.py
# CLI: train / eval / lap
import os
import argparse
from glob import glob
import numpy as np
import torch
from torch.utils.data import DataLoader, SubsetRandomSampler
from models.unet import UNet
from models.transformer_placeholder import get_transformer_model
from models.gnn_placeholder import get_gnn_like_refiner
from utils.dataset import FundusVesselDataset
from utils.metrics import evaluate_predictions
from utils.laplacian import laplacian_pyramid, save_pyramid_layers
from tqdm import tqdm
import cv2
import json


def bce_dice_loss(pred, target, eps=1e-7):
    bce = torch.nn.functional.binary_cross_entropy(pred, target)
    # dice
    num = 2 * (pred * target).sum(dim=(1, 2, 3)) + eps
    den = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps
    dice = 1 - (num / den)
    return bce + dice.mean()


def train_one_epoch(model, loader, optim, device):
    model.train()
    total_loss = 0.0
    for imgs, masks, rois, _ in tqdm(loader, desc='train'):
        imgs = imgs.to(device)
        masks = masks.to(device)
        optim.zero_grad()
        preds = model(imgs)
        loss = bce_dice_loss(preds, masks)
        loss.backward()
        optim.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def run_eval(model, loader, device, save_preds=None, save_roc=None):
    model.eval()
    all_y = []
    all_prob = []
    filenames = []
    with torch.no_grad():
        for imgs, masks, rois, names in tqdm(loader, desc='eval'):
            imgs = imgs.to(device)
            preds = model(imgs)
            preds_np = preds.cpu().numpy()
            masks_np = masks.numpy()
            rois_np = rois.numpy()
            B = preds_np.shape[0]
            for i in range(B):
                roi = rois_np[i, 0]
                y = masks_np[i, 0]
                prob = preds_np[i, 0]
                roi_inds = roi.flatten() > 0.5
                all_y.append(y.flatten()[roi_inds])
                all_prob.append(prob.flatten()[roi_inds])
                if save_preds is not None:
                    pimg = (prob * 255).astype('uint8')
                    os.makedirs(save_preds, exist_ok=True)
                    cv2.imwrite(os.path.join(save_preds, names[i]), pimg)
                filenames.append(names[i])
    y_true = np.concatenate(all_y)
    y_prob = np.concatenate(all_prob)
    metrics = evaluate_predictions(y_true, y_prob, threshold=0.5, save_roc=save_roc)
    return metrics


def get_model_by_name(name):
    if name.lower() == 'unet':
        return UNet(in_ch=3, out_ch=1, base_c=32)
    elif name.lower() == 'transformer':
        return get_transformer_model(in_ch=3, out_ch=1)
    elif name.lower() == 'gnn':
        return get_gnn_like_refiner(in_ch=3, out_ch=1)
    else:
        raise ValueError('unknown model name')


def prepare_loaders(dataset_name, data_root, resize=(512, 512), batch_size=4):
    if dataset_name.upper() == 'DRIVE':
        # 适应你提供的 DRIVE 数据集结构
        train_images_dir = os.path.join(data_root, 'DRIVE', 'training', 'images')
        train_masks_dir = os.path.join(data_root, 'DRIVE', 'training', '1st_manual')
        val_images_dir = os.path.join(data_root, 'DRIVE', 'test', 'images')
        val_masks_dir = os.path.join(data_root, 'DRIVE', 'test', 'mask')
        roi_dir = None  # 你的结构中没有ROI文件夹

        if not os.path.exists(train_images_dir) or not os.path.exists(val_images_dir):
            raise FileNotFoundError('DRIVE dataset directories not found. Please check your data structure.')

        train_ds = FundusVesselDataset(train_images_dir, train_masks_dir, roi_dir=roi_dir, resize=resize, augment=True)
        val_ds = FundusVesselDataset(val_images_dir, val_masks_dir, roi_dir=roi_dir, resize=resize, augment=False)

        # DRIVE数据集的训练/测试集数量较少，通常使用所有图像作为训练集，所有测试图像作为验证集
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2)

    elif dataset_name.upper() == 'CHASE':
        # 适应你提供的 CHASEDB1 数据集结构
        chase_root = os.path.join(data_root, 'CHASEDB1')
        train_images_dir = os.path.join(chase_root, 'training', 'images')
        train_masks_dir = os.path.join(chase_root, 'training', '1st_manual')
        val_images_dir = os.path.join(chase_root, 'test', 'images')
        val_masks_dir = os.path.join(chase_root, 'test', '1st_manual')

        if not os.path.exists(train_images_dir) or not os.path.exists(val_images_dir):
            raise FileNotFoundError('CHASEDB1 dataset directories not found. Please check your data structure.')

        train_ds = FundusVesselDataset(train_images_dir, train_masks_dir, resize=resize, augment=True)
        val_ds = FundusVesselDataset(val_images_dir, val_masks_dir, resize=resize, augment=False)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2)

    else:
        raise ValueError('Unknown dataset name. Supported datasets are DRIVE and CHASE.')

    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['train', 'eval', 'lap'], default='train')
    parser.add_argument('--dataset', choices=['DRIVE', 'CHASE'], default='DRIVE')
    parser.add_argument('--data_root', default='data')
    parser.add_argument('--exp_dir', default='experiments')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--model', type=str, default='unet')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--save_preds', default=None)

    # 修改：新增了对批量处理的支持
    parser.add_argument('--lap_image', default=None, help='Path to a single image for Laplacian decomposition')
    parser.add_argument('--lap_dir', default=None,
                        help='Path to a directory of images for batch Laplacian decomposition')

    args = parser.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.exp_dir, exist_ok=True)
    print('Device:', device)

    # 修改：支持批量处理拉普拉斯分解
    if args.mode == 'lap':
        if not args.lap_image and not args.lap_dir and not args.dataset:
            raise ValueError('Please provide --lap_image, --lap_dir, or --dataset for lap mode.')

        images_to_process = []
        output_dir_base = ''

        if args.lap_image:
            images_to_process = [args.lap_image]
            output_dir_base = os.path.join(args.exp_dir,
                                           'laplacian_' + os.path.splitext(os.path.basename(args.lap_image))[0])
        elif args.lap_dir:
            images_to_process = sorted(glob(os.path.join(args.lap_dir, '*')))
            if not images_to_process:
                raise FileNotFoundError(f"No images found in the specified directory: {args.lap_dir}")
            output_dir_base = os.path.join(args.exp_dir, 'laplacian_batch')
        elif args.dataset:
            # 根据数据集自动确定路径
            if args.dataset.upper() == 'DRIVE':
                lap_images_dir = os.path.join(args.data_root, 'DRIVE', 'test', 'images')
                output_dir_base = os.path.join(args.exp_dir, 'laplacian_DRIVE_test')
            elif args.dataset.upper() == 'CHASE':
                lap_images_dir = os.path.join(args.data_root, 'CHASEDB1', 'test', 'images')
                output_dir_base = os.path.join(args.exp_dir, 'laplacian_CHASE_test')
            else:
                raise ValueError(f"Unsupported dataset for Laplacian decomposition: {args.dataset}")

            images_to_process = sorted(glob(os.path.join(lap_images_dir, '*')))
            if not images_to_process:
                raise FileNotFoundError(f"No images found for dataset {args.dataset} at {lap_images_dir}")

        print(f"Processing {len(images_to_process)} images for Laplacian decomposition.")

        for image_path in images_to_process:
            try:
                img_name = os.path.splitext(os.path.basename(image_path))[0]
                img = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB).astype('float32') / 255.0
                lp = laplacian_pyramid(img, levels=3)
                outdir = os.path.join(output_dir_base, img_name)
                save_pyramid_layers(lp, outdir, prefix='lap')
                print(f"Saved Laplacian pyramid for {img_name} to {outdir}")
            except Exception as e:
                print(f"Error processing {image_path}: {e}")

        print('Laplacian decomposition finished.')
        return

    train_loader, val_loader = prepare_loaders(args.dataset, args.data_root, resize=(512, 512),
                                               batch_size=args.batch_size)

    model = get_model_by_name(args.model).to(device)

    if args.mode == 'train':
        optim = torch.optim.Adam(model.parameters(), lr=args.lr)
        best_auc = 0.0
        for epoch in range(args.epochs):
            loss = train_one_epoch(model, train_loader, optim, device)
            metrics = run_eval(model, val_loader, device, save_preds=None,
                               save_roc=os.path.join(args.exp_dir, f'roc_epoch_{epoch}.png'))
            print(f'Epoch {epoch}: loss={loss:.4f}  val_auc={metrics["AUC"]:.4f}  val_f1={metrics["F1"]:.4f}')
            if metrics['AUC'] > best_auc:
                best_auc = metrics['AUC']
                torch.save({'model': model.state_dict(), 'epoch': epoch}, os.path.join(args.exp_dir, 'best.pth'))
        print('Training finished. Best val AUC=', best_auc)
        return

    if args.mode == 'eval':
        assert args.checkpoint is not None, 'provide --checkpoint'
        ck = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ck['model'] if 'model' in ck else ck)
        metrics = run_eval(model, val_loader, device, save_preds=args.save_preds,
                           save_roc=os.path.join(args.exp_dir, 'roc_eval.png'))
        print('Evaluation results:')
        print(json.dumps(metrics, indent=2))
        return


if __name__ == '__main__':
    main()