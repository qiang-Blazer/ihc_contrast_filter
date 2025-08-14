import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,auc
from scipy.spatial.distance import directed_hausdorff


def set_seed(seed=2022):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) 
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_runs_dir(result_name):
    run_times = len(os.listdir(result_name))+1
    result_dir = os.path.join(result_name,str(run_times))
    os.makedirs(result_dir,exist_ok=True)

    return result_dir


def save_args(args, result_dir):  
    args_dict = args.__dict__
    with open(os.path.join(result_dir,'args.txt'), 'w') as f:
        for key, value in args_dict.items():
            f.writelines(key + ' : ' + str(value) + '\n')
        f.close()


def get_auc_and_threshold(label,pred):
    fpr, tpr, thresholds = roc_curve(label, pred)
    roc_auc = auc(fpr, tpr)
    index = np.argmax(tpr-fpr)
    optimal_threshold = thresholds[index]
    
    return roc_auc,optimal_threshold


def get_roc_curve(ax, fpr, tpr, roc_auc, result_dir, metric='auc'):    
    ax.clear()
    ax.plot(fpr, tpr, color='#CC0033', lw=4, label=f'ROC curve (AUC = {roc_auc:.4f})') 
    ax.plot([0,1], [0,1], color='navy', lw=1.5, linestyle='--')
    ax.set_xlim(0,1)
    ax.set_ylim(0,1.05)
    ax.tick_params(labelsize=18)
    ax.set_xlabel('False Positive Rate',fontdict={'size':20},labelpad=12)
    ax.set_ylabel('True Positive Rate',fontdict={'size':20},labelpad=12)
    ax.set_title('ROC curve',fontdict={'size':22})
    ax.legend(loc="lower right",fontsize=20)
    plt.savefig(os.path.join(result_dir,f"roc-curve_{metric}.png"))


class FocalLossWithOHEM(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, ohem_ratio=0.7):
        super(FocalLossWithOHEM, self).__init__()
        self.alpha = alpha      # 平衡正负样本（类似类别权重）
        self.gamma = gamma      # 调节困难样本的聚焦程度（γ越大，越关注困难样本）
        self.ohem_ratio = ohem_ratio  # OHEM比例（选择前70%困难样本）

    def forward(self, pred, target):
        # Step 1: 计算Focal Loss（不进行reduction）
        bce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt = torch.exp(-bce_loss)  # pt = p if y=1, else 1-p
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss  # Focal Loss公式

        # Step 2: OHEM筛选困难样本
        if self.ohem_ratio < 1.0:
            # 展平所有像素的损失，选择最高的k%
            flat_loss = focal_loss.reshape(-1)
            k = int(self.ohem_ratio * flat_loss.numel())
            topk_loss, _ = torch.topk(flat_loss, k)
            final_loss = topk_loss.mean()  # 仅计算困难样本的平均损失
        else:
            final_loss = focal_loss.mean()  # 如果ohem_ratio=1，退化为普通Focal Loss

        return final_loss


def dice_score_and_iou(pred, target):
    smooth = 1e-5
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()
    dice = (2. * intersection + smooth) / (union + smooth)
    iou = (intersection + smooth) / (union - intersection + smooth)

    return dice, iou


def assd_and_hausdorff_distance(pred, true):
    # Handle 3D volumes by finding surface voxels
    pred_surface = np.stack(np.where(pred), axis=1)
    true_surface = np.stack(np.where(true), axis=1)
    
    if len(pred_surface) == 0 or len(true_surface) == 0:
        return 100,100
    
    # Calculate directed Hausdorff distances
    d1 = directed_hausdorff(pred_surface, true_surface)[0]
    d2 = directed_hausdorff(true_surface, pred_surface)[0]
    
    # Calculate average symmetric surface distance and Hausdorff distance
    assd = (d1 + d2) / 2
    hd = max(d1, d2)

    return assd, hd


def segmentation_metrics(preds, targets):
    # Ensure preds and targets are binary (0, 1)
    preds = (preds > 0.5).float().cpu().numpy()
    targets = targets.float().cpu().numpy()

    dice_scores = []
    iou_scores = []
    # assd_scores = []
    # hd_scores = []

    # Process each 3D volume in the batch
    for i in range(preds.shape[0]):
        pred = preds[i]  # [D,H,W]
        target = targets[i]  # [D,H,W]

        dice, iou = dice_score_and_iou(pred, target)
        # assd, hd = assd_and_hausdorff_distance(pred, target)
        
        dice_scores.append(dice)
        # iou_scores.append(iou)        
        # assd_scores.append(assd)
        # hd_scores.append(hd)

    return np.mean(dice_scores)#, np.mean(iou_scores), np.mean(assd_scores), np.mean(hd_scores)


def dice_metric(preds, targets):
    smooth = 1e-5
    preds = (preds > 0.5).float()  # Binarize
    intersection = (preds * targets).sum(dim=(1, 2))  # Sum over H,W
    union = preds.sum(dim=(1, 2)) + targets.sum(dim=(1, 2))
    dice_scores = (2. * intersection + smooth) / (union + smooth)
    return dice_scores.cpu().numpy().mean()



class DiceLoss(torch.nn.Module):
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, preds, targets):
        # Flatten the tensors
        preds = preds.contiguous().view(-1)
        targets = targets.contiguous().view(-1)
        
        # Calculate intersection and union
        intersection = (preds * targets).sum()
        dice = (2. * intersection + self.smooth) / (preds.sum() + targets.sum() + self.smooth)
        
        return 1 - dice



def proxy_topology_loss(prediction):
    """
    基于边界一致性的代理拓扑损失
    :param prediction: 模型输出的概率图 (D, H, W)
    :return: 损失值
    """
    # 计算相邻体素的差异
    diff_x = torch.abs(prediction[:, :, :, 1:, :] - prediction[:, :, :, :-1, :])
    diff_y = torch.abs(prediction[:, :, :, :, 1:] - prediction[:, :, :, :, :-1])
    diff_z = torch.abs(prediction[:, :, 1:, :, :] - prediction[:, :, :-1, :, :])
    
    # 计算平均差异
    loss = diff_x.mean() + diff_y.mean() + diff_z.mean()
    return loss
