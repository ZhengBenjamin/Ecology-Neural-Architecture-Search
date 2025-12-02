import torch
import torch.nn as nn

def conv3x3_bn(in_c: int, out_c: int) -> nn.Sequential:
    return nn.Sequential(
        nn.ReLU(),
        nn.Conv2d(in_c, out_c, 3, stride=1, padding=1, bias=False),
        nn.BatchNorm2d(out_c)
    )

def conv5x5_bn(in_c: int, out_c: int) -> nn.Sequential:
    return nn.Sequential(
        nn.ReLU(),
        nn.Conv2d(in_c, out_c, 5, stride=1, padding=2, bias=False),
        nn.BatchNorm2d(out_c)
    )

def skip_connect(in_c: int, out_c: int) -> nn.Sequential:
    if in_c == out_c:
        return nn.Identity()
    else:
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 1, bias=False),
            nn.BatchNorm2d(out_c)
        )
    
OPS = {
    'conv3x3': conv3x3_bn,
    'conv5x5': conv5x5_bn,
    'skip': skip_connect,
}