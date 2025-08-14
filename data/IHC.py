import os
import numpy as np
from PIL import Image
import cv2
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2


def transform(r_size=128,p=0.5):
    transform = A.Compose([
        A.CropAndPad(percent=(-0.2, 0.2), p=p, keep_size=False),
        A.Rotate(limit=10, p=p), 
        A.GridDistortion(border_mode= cv2.BORDER_CONSTANT, p=p),
        A.OpticalDistortion(distort_limit=0.5, shift_limit=0.5, border_mode= cv2.BORDER_CONSTANT, p=p),
        A.Affine(p=p),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, p=p),
        A.Resize(r_size, r_size),
        A.Normalize(mean=0.5, std=0.25), # (x/255.0-mean)/std
        ToTensorV2() # transfer to tensor
        ],is_check_shapes=False)
    return transform


class IHC(Dataset):
    def __init__(self, train=True, data_dir=None, r_size=128):
        self.train = train
        self.r_size = r_size
        assert data_dir is not None, "data_dir should be defined"
        root_dir = data_dir
        image_dir = os.path.join(root_dir,'images')
        mask_dir = os.path.join(root_dir,'masks')
        image_names = os.listdir(image_dir)
        mask_names = os.listdir(mask_dir)
        names = sorted(list(set(image_names) & set(mask_names)))

        self.image_paths = [os.path.join(image_dir, i) for i in names]
        self.mask_paths = [os.path.join(mask_dir, i) for i in names]

        if train==True:
            self.transform = transform(r_size,p=0.5)
            self.image_paths = self.image_paths[:int(len(names)*0.9)]
            self.mask_paths = self.mask_paths[:int(len(names)*0.9)]
        else:
            self.transform = transform(r_size,p=0)    
            self.image_paths = self.image_paths[int(len(names)*0.9):]
            self.mask_paths = self.mask_paths[int(len(names)*0.9):]


    def __len__(self):
        return len(self.image_paths)
    

    def __getitem__(self, idx):
        image = np.array(Image.open(self.image_paths[idx]).convert('RGB'))  # [H,W,C]
        mask = np.array(Image.open(self.mask_paths[idx]).convert('L')) > 0  # [H,W]
        mask = mask.astype(np.int32)  
        
        transformed = self.transform(image=image, mask=mask)

        return transformed['image'],transformed['mask']


if __name__ == '__main__':
    train_dataset = IHC(train=True, data_dir="../Dataset/train_data", r_size=128)
    train_dataloader = DataLoader(train_dataset, batch_size=128, shuffle=False, num_workers=8)

    print(len(train_dataset))
    for i in train_dataloader:
        print(i[0].shape, i[1].shape)
        print(i[0].mean(), i[0].std(), i[0].max(), i[0].min())

    print('---training ended, now validation---')

    val_dataset = IHC(train=False, data_dir="../Dataset/train_data", r_size=128)
    val_dataloader = DataLoader(val_dataset, batch_size=128, shuffle=False, num_workers=8)

    print(len(val_dataset))
    for i in val_dataloader:
        print(i[0].shape, i[1].shape)
        print(i[0].mean(), i[0].std(), i[0].max(), i[0].min())

