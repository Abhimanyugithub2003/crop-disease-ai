import torch, torch.nn as nn
def block(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
                                       nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True))
class UNet(nn.Module):
    """Small U-Net. Output channels: 0=leaf, 1=lesion (sigmoid)."""
    def __init__(self, c=(32, 64, 128, 256)):
        super().__init__()
        self.enc = nn.ModuleList([block(3 if i == 0 else c[i-1], c[i]) for i in range(len(c))])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i], c[i-1], 2, 2) for i in range(len(c)-1, 0, -1)])
        self.dec = nn.ModuleList([block(c[i], c[i-1]) for i in range(len(c)-1, 0, -1)])
        self.out = nn.Conv2d(c[0], 2, 1)
    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else self.pool(x)); skips.append(x)
        for up, dec, s in zip(self.up, self.dec, reversed(skips[:-1])):
            x = dec(torch.cat([up(x), s], 1))
        return self.out(x)
