import torch
from torch import nn

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())

class UNet(nn.Module):
    """Small four-level U-Net. Input sides must be divisible by 8. Returns logits."""
    def __init__(self, base=16):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.down = nn.ModuleList([block(i, o) for i, o in zip([1] + c[:-1], c)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[k], c[k - 1], 2, 2) for k in (3, 2, 1)])
        self.dec = nn.ModuleList([block(c[k - 1] * 2, c[k - 1]) for k in (3, 2, 1)])
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else nn.functional.max_pool2d(x, 2))
            skips.append(x)
        for up, dec, s in zip(self.up, self.dec, reversed(skips[:-1])):
            x = dec(torch.cat([up(x), s], 1))
        return self.out(x)
