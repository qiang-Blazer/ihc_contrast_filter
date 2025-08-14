import os
import numpy as np
import warnings
warnings.filterwarnings("ignore")
import torch
from torch.utils.data import Dataset, DataLoader
from models.Unet.nnUnet import UNet
from utils.utils import set_seed
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch.nn.functional as F
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
import matplotlib
import argparse
import cv2
import multiprocessing

matplotlib.use('Agg')
# 创建文件锁以确保多进程安全写入
file_lock = multiprocessing.Lock()

def transform(r_size=384):
    transform = A.Compose([
        A.Resize(r_size, r_size),
        A.Normalize(mean=0.5, std=0.25), # (x/255.0-mean)/std
        ToTensorV2() # transfer to tensor
        ], is_check_shapes=False)
    return transform

def compute_dice_coefficient(img1, img2):
    """Compute the Dice coefficient between two binary images."""
    intersection = np.logical_and(img1, img2).sum()
    sum_pixels = img1.sum() + img2.sum()
    if sum_pixels == 0:
        return 0.0
    # Dice coefficient = 2 * intersection / (sum of pixels)
    dice = 2.0 * intersection / sum_pixels
    return dice


class PathologyDataset(Dataset):
    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.transform = transform
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image = np.array(Image.open(self.image_paths[idx]).convert('RGB'))
        
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        
        return image, self.image_paths[idx]


def draw_mask_contours_on_image(mask, image):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    thumb_cv = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.drawContours(thumb_cv, contours, -1, (255, 0, 0), thickness=1)  
    thumb_cv = cv2.cvtColor(thumb_cv, cv2.COLOR_BGR2RGB)

    return thumb_cv


def process_sample(i, names, images, preds1, preds2, data_dir, output_dir):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(images[i])
    axes[0].set_title("Image")
    Image.fromarray(images[i]).save(os.path.join(data_dir, 'images', os.path.basename(names[i])))

    axes[1].imshow(draw_mask_contours_on_image(255*preds1[i], images[i]))
    axes[1].set_title("Pred_384")
    Image.fromarray(255*preds1[i]).save(os.path.join(data_dir, 'pred_masks', '384', os.path.basename(names[i])))

    axes[2].imshow(draw_mask_contours_on_image(255*preds2[i], images[i]))
    axes[2].set_title("Pred_512")
    Image.fromarray(255*preds2[i]).save(os.path.join(data_dir, 'pred_masks', '512', os.path.basename(names[i])))

    intersection = np.logical_and(preds1[i], preds2[i]).astype(np.uint8)
    axes[3].imshow(draw_mask_contours_on_image(255*intersection, images[i]))
    axes[3].set_title("Pred_Inter")
    Image.fromarray(255*intersection).save(os.path.join(data_dir, 'pred_masks', 'intersection', os.path.basename(names[i])))

    dice_score = compute_dice_coefficient(preds1[i], preds2[i])
    plt.suptitle(f"Dice: {dice_score:.3f}") 

    [ax.axis('off') for ax in axes]
    plt.tight_layout()
    
    buf = BytesIO()
    plt.savefig(buf, format='jpg', dpi=100, bbox_inches='tight')
    plt.close(fig)
    
    with open(os.path.join(output_dir, os.path.basename(names[i])), 'wb') as f:
        f.write(buf.getvalue())

    # 将 Dice 系数和文件名写入共享文件
    dice_file = os.path.join(data_dir, 'dice_scores.txt')
    with file_lock:  # 使用锁确保线程安全
        with open(dice_file, 'a') as f:
            f.write(f"{os.path.basename(names[i])},{dice_score:.3f}\n")

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cuda_id', type=str, default='0', help='Cuda id to use')
    parser.add_argument('--batch_size', type=int, default=16, help='Mini-batch size in training')
    parser.add_argument('--pin_mem', type=bool, default=True, help='Pin CPU memory in DataLoader')
    parser.add_argument('--num_workers', type=int, default=8, help='Thread numbers used in DataLoader')
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    parser.add_argument('--pretrained_dir', type=str, default="checkpoints", help='Directory to load pretrained checkpoints')
    parser.add_argument('--data_dir', type=str, default="Dataset/no_labeled_data", help='Base directory containing the data')
    parser.add_argument('--visualization_dir', type=str, default='Dataset/no_labeled_data/visualization', help='Directory to save visualization plots')
    return parser.parse_args()

def main():
    args = parse_args()
    set_seed(args.seed)
    
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.cuda_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load the model
    model_384 = UNet(n_channels=3, n_classes=2)
    model_384.to(device)
    model_384.load_state_dict(torch.load(os.path.join(args.pretrained_dir, "model_384.pth")))
    model_384.eval()
    
    model_512 = UNet(n_channels=3, n_classes=2)
    model_512.to(device)
    model_512.load_state_dict(torch.load(os.path.join(args.pretrained_dir, "model_512.pth")))
    model_512.eval()

    # Load image and mask paths
    image_dir = os.path.join(args.data_dir, 'images')
    image_names = os.listdir(image_dir)
    names = sorted(image_names)
    image_paths = [os.path.join(image_dir, name) for name in names]
    
    # Create DataLoader
    dataset1 = PathologyDataset(image_paths, transform=transform(384))
    dataloader1 = DataLoader(dataset1, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=args.pin_mem, shuffle=False)
    dataset2 = PathologyDataset(image_paths, transform=transform(512))
    dataloader2 = DataLoader(dataset2, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=args.pin_mem, shuffle=False)

    # dir to save 
    pred_384_dir = os.path.join(args.data_dir, 'pred_masks', '384')
    pred_512_dir = os.path.join(args.data_dir, 'pred_masks', '512')
    pred_inter_dir = os.path.join(args.data_dir, 'pred_masks', 'intersection')
    os.makedirs(pred_384_dir, exist_ok=True)
    os.makedirs(pred_512_dir, exist_ok=True)
    os.makedirs(pred_inter_dir, exist_ok=True)


    # Process batches from both dataloaders
    for (batch_images1, batch_names1), (batch_images2, batch_names2) in zip(
        tqdm(dataloader1, desc="Processing 384x384"), 
        tqdm(dataloader2, desc="Processing 512x512")):
        
        assert batch_names1 == batch_names2, f"Batch names mismatch: {batch_names1} vs {batch_names2}"
        # Move data to device
        batch_images1 = batch_images1.to(device)
        batch_images2 = batch_images2.to(device)
        
        with torch.no_grad():
            # Get predictions from both models
            pred_masks1 = torch.sigmoid(model_384(batch_images1))
            pred_masks2 = torch.sigmoid(model_512(batch_images2))
            
            # dice list of pred_masks1 and pred_masks2
            pred_masks2 = F.interpolate(pred_masks2, size=(384,384), mode='bilinear')
            # Prepare for visualization
            batch_images1 = (batch_images1.permute(0,2,3,1).cpu().numpy() * 0.25 + 0.5) * 255
            batch_images1 = batch_images1.astype(np.uint8)

            pred_masks1 = torch.argmax(pred_masks1, dim=1)
            pred_masks2 = torch.argmax(pred_masks2, dim=1)

            pred_masks1 = pred_masks1.cpu().numpy().astype(np.uint8)
            pred_masks2 = pred_masks2.cpu().numpy().astype(np.uint8)

        # 准备多进程参数
        num_processes = multiprocessing.cpu_count()
        with ProcessPoolExecutor(max_workers=num_processes) as executor:
            # 准备参数列表
            args_list = [(i, batch_names1, batch_images1, pred_masks1, pred_masks2, args.data_dir, args.visualization_dir) 
                        for i in range(len(batch_names1))]
            # 使用多进程处理
            list(tqdm(executor.map(process_sample_wrapper, args_list), total=len(args_list), desc="Processing samples"))


def process_sample_wrapper(args):
    """包装函数，用于适配ProcessPoolExecutor"""
    return process_sample(*args)


if __name__ == "__main__":
    main()