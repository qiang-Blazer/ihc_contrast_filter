import os
from tqdm import tqdm
import argparse
import warnings
import time 
warnings.filterwarnings("ignore")
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from data.IHC import IHC
from models.Unet.nnUnet import UNet
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts
from utils.utils import set_seed, save_args, dice_metric, DiceLoss


def train():
    running_loss = 0.0
    running_metrics_bg = 0.0
    running_metrics_ihc = 0.0
    length = len(train_dataloader)
    model.train()  

    # 记录数据加载时间
    data_loading_time = 0.0
    forward_time = 0.0
    loss_calc_time = 0.0
    backward_time = 0.0
    
    for i, (images, masks) in enumerate(tqdm(train_dataloader)):
        start_time = time.time()
        optimizer.zero_grad()
        images = images.float().to(device)
        masks = masks.long().to(device)
        data_loading_time += time.time() - start_time
        
        # 前向传播
        start_time = time.time()
        pred_masks = model(images)
        forward_time += time.time() - start_time
        
        # 计算损失
        start_time = time.time()
        loss = criterion_ce(pred_masks, masks)
        masks = F.one_hot(masks, num_classes=2).permute(0,3,1,2).float()
        loss += criterion_dice(F.sigmoid(pred_masks), masks) 
        running_loss += loss.item()
        loss_calc_time += time.time() - start_time
        
        running_metrics_bg += dice_metric(F.sigmoid(pred_masks[:,0]), masks[:,0])
        running_metrics_ihc += dice_metric(F.sigmoid(pred_masks[:,1]), masks[:,1])

        # 反向传播
        start_time = time.time()
        loss.backward()
        optimizer.step()
        backward_time += time.time() - start_time
        
        # 只在第一个epoch输出时间信息
        if epoch == 1 and i == 0:
            print("\n------First Batch Time Analysis------")
            print(f"Data loading time: {data_loading_time:.4f}s")
            print(f"Forward pass time: {forward_time:.4f}s")
            print(f"Loss calculation time: {loss_calc_time:.4f}s")
            print(f"Backward pass time: {backward_time:.4f}s")
            print("------------------------------------\n")
    
    scheduler.step()

    return running_loss/length, running_metrics_bg/length, running_metrics_ihc/length

def val():
    running_loss = 0.0
    running_metrics_bg = 0.0
    running_metrics_ihc = 0.0
    length = len(val_dataloader)
    model.eval()  

    with torch.no_grad():
        for images, masks in tqdm(val_dataloader):
            images = images.float().to(device)
            masks = masks.long().to(device)
            pred_masks = model(images)

            loss = criterion_ce(pred_masks, masks)
            masks = F.one_hot(masks, num_classes=2).permute(0,3,1,2).float()
            loss += criterion_dice(F.sigmoid(pred_masks), masks) 
            running_loss += loss.item()

            running_metrics_bg += dice_metric(F.sigmoid(pred_masks[:,0]), masks[:,0])
            running_metrics_ihc += dice_metric(F.sigmoid(pred_masks[:,1]), masks[:,1])

    return running_loss/length, running_metrics_bg/length, running_metrics_ihc/length


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cuda_id', type=str, default='0', help='Cuda id to use')
    parser.add_argument('--epoch', type=int, default=100, help='Number of epochs') 
    parser.add_argument('--batch_size', type=int, default=128, help='Mini-batch size in training')
    parser.add_argument('--pin_mem', type=bool, default=True, help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU, but need more memory')
    parser.add_argument('--num_workers', type=int, default=8, help='Thread numbers used in DataLoader')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--data_dir', type=str, default="Dataset/train_data", help='Directory to load data')
    parser.add_argument('--r_size', type=int, default=384, choices=[384, 512], help='Resized frame height and width (384 or 512)')
    parser.add_argument('--lr', type=float, default=0.0001, help='Starting learning rate')
    parser.add_argument('--scheduler', type=str, default="cosineannealinglr", help='Scheduler used in training')
    parser.add_argument('--result_dir', type=str, default="runs/0", help='Directory to save results')
    parser.add_argument('--pretrained_dir', type=str, default="checkpoints", help='Directory to load pretrained checkpoints')

    args = parser.parse_args()
    args_dict = args.__dict__
    print("------Arguments------")
    for key, value in args_dict.items():
        print(key + ' : ' + str(value))
    set_seed(args.seed)

    #make dir to save results
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.cuda_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    #load the data
    start_time = time.time()
    train_dataset = IHC(train=True, data_dir = args.data_dir, r_size=args.r_size)
    val_dataset = IHC(train=False, data_dir = args.data_dir, r_size=args.r_size)
    dataset_load_time = time.time() - start_time
    
    start_time = time.time()
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, pin_memory=args.pin_mem, num_workers=args.num_workers)
    val_dataloader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, pin_memory=args.pin_mem, num_workers=args.num_workers)
    dataloader_time = time.time() - start_time
    
    #load the model
    start_time = time.time()
    model = UNet(n_channels=3, n_classes=2)
    model.to(device)
    model_load_time = time.time() - start_time
    
    if args.pretrained_dir is not None:
        start_time = time.time()
        model.load_state_dict(torch.load(os.path.join(args.pretrained_dir, f'model_{args.r_size}.pth')))
        pretrained_load_time = time.time() - start_time
    else:
        pretrained_load_time = 0.0

    print("\n------Initialization Time Analysis------")
    print(f"Dataset loading time: {dataset_load_time:.4f}s")
    print(f"Dataloader creation time: {dataloader_time:.4f}s")
    print(f"Model loading time: {model_load_time:.4f}s")
    if args.pretrained_dir is not None:
        print(f"Pretrained weights loading time: {pretrained_load_time:.4f}s")
    print("---------------------------------------\n")

    #criterion 
    criterion_ce = nn.CrossEntropyLoss(weight=torch.FloatTensor([0.5,1.0]).to(device))
    criterion_dice = DiceLoss()
    criterion_ce.to(device)
    criterion_dice.to(device)
    #optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.001)

    #scheduler
    if args.scheduler.lower() == "cosineannealinglr":
        scheduler = CosineAnnealingLR(optimizer, T_max=20) #drop to 0 at 20/60/100/140, restart at 40/80/120/160 
    elif args.scheduler.lower() == "cosineannealingwarmrestarts":
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=2, eta_min=0) #drop to 0 and restart at 20/60/140/300 
    else:
        raise ValueError(f"The argument --scheduler can not be {args.scheduler}")

    #train the model
    training_logs = ""
    print('------Training------')
    torch.autograd.set_detect_anomaly(True)

    result_dir = args.result_dir
    os.makedirs(result_dir,exist_ok=True)
    save_args(args, result_dir)
    best_metric = 0
    for epoch in range(1,args.epoch+1):
        loss,dice_bg,dice_ihc = train()
        log = f'Epoch: {epoch:03d}, [Train] Loss {loss:.4f}, Dice bg:{dice_bg:.4f}, ihc: {dice_ihc:.4f}'
        print(log)
        training_logs += log+"\n" 
        loss,dice_bg,dice_ihc = val()
        metric = (dice_bg + dice_ihc)/2
        if metric > best_metric:
            best_metric = metric
            torch.save(model.state_dict(), os.path.join(result_dir, f'model_{args.r_size}.pth'))
        log = f'Epoch: {epoch:03d}, [ Val ] Loss {loss:.4f}, Dice bg:{dice_bg:.4f}, ihc: {dice_ihc:.4f}'     
        print(log)
        training_logs += log+"\n" 

    with open(os.path.join(result_dir,'logs.txt'), 'w') as f:
        f.write(training_logs)
        f.close()