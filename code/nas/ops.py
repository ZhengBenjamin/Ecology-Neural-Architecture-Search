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

def sep_conv3x3_bn(in_c: int, out_c: int) -> nn.Sequential:
    """Separable convolution 3x3: depthwise + pointwise"""
    return nn.Sequential(
        nn.ReLU(),
        nn.Conv2d(in_c, in_c, 3, stride=1, padding=1, groups=in_c, bias=False),  # Depthwise
        nn.Conv2d(in_c, out_c, 1, bias=False),  # Pointwise
        nn.BatchNorm2d(out_c)
    )

def sep_conv5x5_bn(in_c: int, out_c: int) -> nn.Sequential:
    """Separable convolution 5x5: depthwise + pointwise"""
    return nn.Sequential(
        nn.ReLU(),
        nn.Conv2d(in_c, in_c, 5, stride=1, padding=2, groups=in_c, bias=False),  # Depthwise
        nn.Conv2d(in_c, out_c, 1, bias=False),  # Pointwise
        nn.BatchNorm2d(out_c)
    )

def avg_pool(in_c: int, out_c: int) -> nn.Sequential:
    """Average pooling 3x3 with channel adjustment if needed"""
    if in_c == out_c:
        return nn.Sequential(
            nn.AvgPool2d(3, stride=1, padding=1)
        )
    else:
        return nn.Sequential(
            nn.AvgPool2d(3, stride=1, padding=1),
            nn.Conv2d(in_c, out_c, 1, bias=False),
            nn.BatchNorm2d(out_c)
        )

def max_pool(in_c: int, out_c: int) -> nn.Sequential:
    """Max pooling 3x3 with channel adjustment if needed"""
    if in_c == out_c:
        return nn.Sequential(
            nn.MaxPool2d(3, stride=1, padding=1)
        )
    else:
        return nn.Sequential(
            nn.MaxPool2d(3, stride=1, padding=1),
            nn.Conv2d(in_c, out_c, 1, bias=False),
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
    'sep_conv3x3': sep_conv3x3_bn,
    'sep_conv5x5': sep_conv5x5_bn,
    'avg_pool': avg_pool,
    'max_pool': max_pool,
    'skip': skip_connect,
}