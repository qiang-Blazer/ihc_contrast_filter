import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels),
            nn.Conv2d(in_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size, stride, padding, groups=out_channels),
            nn.Conv2d(out_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class UpConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UpConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels * 4, kernel_size=3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(2)
        
    def forward(self, x):
        x = self.conv(x)
        return self.pixel_shuffle(x)

class UNet(nn.Module):
    def __init__(self, n_channels=1, n_classes=1, init_features=8):
        super(UNet, self).__init__()

        features = init_features
        self.encoder1 = ConvBlock(n_channels, features)
        self.encoder2 = ConvBlock(features, features * 2)
        self.encoder3 = ConvBlock(features * 2, features * 4)
        self.encoder4 = ConvBlock(features * 4, features * 8)
        self.encoder5 = ConvBlock(features * 8, features * 16)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottleneck = ConvBlock(features * 16, features * 32)

        self.upconv5 = UpConv(features * 32, features * 16)
        self.decoder5 = ConvBlock(features * 32, features * 16)
        self.upconv4 = UpConv(features * 16, features * 8)
        self.decoder4 = ConvBlock(features * 16, features * 8)
        self.upconv3 = UpConv(features * 8, features * 4)
        self.decoder3 = ConvBlock(features * 8, features * 4)
        self.upconv2 = UpConv(features * 4, features * 2)
        self.decoder2 = ConvBlock(features * 4, features * 2)
        self.upconv1 = UpConv(features * 2, features)
        self.decoder1 = ConvBlock(features * 2, features)

        self.final_conv = nn.Conv2d(features, n_classes, kernel_size=1)

    def forward(self, x):
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool(enc1))
        enc3 = self.encoder3(self.pool(enc2))
        enc4 = self.encoder4(self.pool(enc3))
        enc5 = self.encoder5(self.pool(enc4))

        bottleneck = self.bottleneck(self.pool(enc5))

        dec5 = self.upconv5(bottleneck)
        # 动态调整 dec5 的大小以匹配 enc5
        if dec5.shape[2:] != enc5.shape[2:]:
            dec5 = F.interpolate(dec5, size=enc5.shape[2:], mode='bilinear', align_corners=True)
        dec5 = torch.cat((dec5, enc5), dim=1)
        dec5 = self.decoder5(dec5)

        dec4 = self.upconv4(dec5)
        if dec4.shape[2:] != enc4.shape[2:]:
            dec4 = F.interpolate(dec4, size=enc4.shape[2:], mode='bilinear', align_corners=True)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(dec4)

        dec3 = self.upconv3(dec4)
        if dec3.shape[2:] != enc3.shape[2:]:
            dec3 = F.interpolate(dec3, size=enc3.shape[2:], mode='bilinear', align_corners=True)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)

        dec2 = self.upconv2(dec3)
        if dec2.shape[2:] != enc2.shape[2:]:
            dec2 = F.interpolate(dec2, size=enc2.shape[2:], mode='bilinear', align_corners=True)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)

        dec1 = self.upconv1(dec2)
        if dec1.shape[2:] != enc1.shape[2:]:
            dec1 = F.interpolate(dec1, size=enc1.shape[2:], mode='bilinear', align_corners=True)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)

        return self.final_conv(dec1)
