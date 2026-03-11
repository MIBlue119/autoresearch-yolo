"""
autoresearch-yolo: Training script.

THIS IS THE ONLY FILE THE AGENT MODIFIES.

Everything is fair game: model architecture, optimizer, hyperparameters,
loss function, augmentation settings, batch size, model size, etc.

The goal: get the highest val_map50_95 within the fixed time budget.

Run: uv run train.py
"""

import math
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.amp  # device-agnostic AMP (works on CUDA, MPS, CPU)
from tqdm import tqdm

# Add project root to path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import fixed harness
from prepare import (
    TIME_BUDGET, IMG_SIZE, NC,
    get_data_dict, create_train_dataloader, create_val_dataloader,
    evaluate_map, print_results, count_parameters,
    get_peak_vram_mb, reset_vram_tracking
)

# Import loss and utilities from fixed utils
from utils.loss_tal import ComputeLoss
from utils.torch_utils import (
    ModelEMA, de_parallel, select_device, smart_optimizer, time_sync
)
from utils.general import LOGGER, colorstr, make_divisible
from utils.tal.anchor_generator import make_anchors, dist2bbox


# ==============================================================================
# HYPERPARAMETERS — agent tunes these
# ==============================================================================

# Training
BATCH_SIZE = 16
EPOCHS = 300            # Max epochs (will stop at TIME_BUDGET anyway)
LR0 = 0.01             # Initial learning rate
LRF = 0.01             # Final LR factor (lr0 * lrf)
MOMENTUM = 0.937        # SGD momentum / Adam beta1
WEIGHT_DECAY = 0.0005   # Optimizer weight decay
WARMUP_EPOCHS = 3.0     # Warmup epochs (fractions ok)
WARMUP_MOMENTUM = 0.8   # Warmup initial momentum
WARMUP_BIAS_LR = 0.1    # Warmup initial bias lr
USE_AMP = True           # Automatic mixed precision

# Loss weights
BOX_GAIN = 7.5          # Box loss gain
CLS_GAIN = 0.5          # Classification loss gain
DFL_GAIN = 1.5          # DFL loss gain
CLS_PW = 1.0            # Classification BCELoss positive weight
FL_GAMMA = 0.0          # Focal loss gamma (0 = disabled)
LABEL_SMOOTHING = 0.0   # Label smoothing epsilon

# Augmentation (passed to prepare.py's dataloader)
AUG_HYP = {
    'hsv_h': 0.015,     # HSV-Hue augmentation (fraction)
    'hsv_s': 0.7,       # HSV-Saturation augmentation (fraction)
    'hsv_v': 0.4,       # HSV-Value augmentation (fraction)
    'degrees': 0.0,     # Rotation (+/- deg)
    'translate': 0.1,   # Translation (+/- fraction)
    'scale': 0.9,       # Scale (+/- gain)
    'shear': 0.0,       # Shear (+/- deg)
    'perspective': 0.0, # Perspective (+/- fraction)
    'flipud': 0.0,      # Flip up-down (probability)
    'fliplr': 0.5,      # Flip left-right (probability)
    'mosaic': 1.0,      # Mosaic (probability)
    'mixup': 0.15,      # MixUp (probability)
    'copy_paste': 0.0,  # Copy-paste (probability)
}

# Model EMA
USE_EMA = True
EMA_DECAY = 0.9999


# ==============================================================================
# MODEL BUILDING BLOCKS — agent can modify architecture
# ==============================================================================

def autopad(k, p=None, d=1):
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    """Standard convolution: conv + bn + activation."""
    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DFL(nn.Module):
    """Distribution Focal Loss module."""
    def __init__(self, c1=16):
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1

    def forward(self, x):
        b, c, a = x.shape
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)


class SP(nn.Module):
    """Spatial pooling layer."""
    def __init__(self, k=3, s=1):
        super().__init__()
        self.m = nn.MaxPool2d(kernel_size=k, stride=s, padding=k // 2)

    def forward(self, x):
        return self.m(x)


class RepConvN(nn.Module):
    """Rep-style convolution block."""
    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=3, s=1, p=1, g=1, d=1, act=True):
        super().__init__()
        self.conv1 = Conv(c1, c2, k, s, p=p, g=g, act=False)
        self.conv2 = Conv(c1, c2, 1, s, p=(p - k // 2), g=g, act=False)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.conv1(x) + self.conv2(x))


class RepNBottleneck(nn.Module):
    """Rep-style bottleneck."""
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = RepConvN(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class RepNCSP(nn.Module):
    """CSP Bottleneck with RepConv."""
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(*(RepNBottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class ADown(nn.Module):
    """Average-pooling downsampling."""
    def __init__(self, c1, c2):
        super().__init__()
        self.c = c2 // 2
        self.cv1 = Conv(c1 // 2, self.c, 3, 2, 1)
        self.cv2 = Conv(c1 // 2, self.c, 1, 1, 0)

    def forward(self, x):
        x = F.avg_pool2d(x, 2, 1, 0, False, True)
        x1, x2 = x.chunk(2, 1)
        x1 = self.cv1(x1)
        x2 = F.max_pool2d(x2, 3, 2, 1)
        x2 = self.cv2(x2)
        return torch.cat((x1, x2), 1)


class SPPELAN(nn.Module):
    """SPP-ELAN block."""
    def __init__(self, c1, c2, c3):
        super().__init__()
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = SP(5)
        self.cv3 = SP(5)
        self.cv4 = SP(5)
        self.cv5 = Conv(4 * c3, c2, 1, 1)

    def forward(self, x):
        y = [self.cv1(x)]
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3, self.cv4])
        return self.cv5(torch.cat(y, 1))


class RepNCSPELAN4(nn.Module):
    """CSP-ELAN block with RepConv."""
    def __init__(self, c1, c2, c3, c4, c5=1):
        super().__init__()
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = nn.Sequential(RepNCSP(c3 // 2, c4, c5), Conv(c4, c4, 3, 1))
        self.cv3 = nn.Sequential(RepNCSP(c4, c4, c5), Conv(c4, c4, 3, 1))
        self.cv4 = Conv(c3 + (2 * c4), c2, 1, 1)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3])
        return self.cv4(torch.cat(y, 1))


class DDetect(nn.Module):
    """Anchor-free detection head with DFL."""
    dynamic = False
    export = False
    shape = None
    anchors = torch.empty(0)
    strides = torch.empty(0)

    def __init__(self, nc=80, ch=()):
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = 16
        self.no = nc + self.reg_max * 4
        self.stride = torch.zeros(self.nl)

        c2 = make_divisible(max(ch[0] // 4, self.reg_max * 4, 16), 4)
        c3 = max(ch[0], min(self.nc * 2, 128))
        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3, g=4), nn.Conv2d(c2, 4 * self.reg_max, 1, groups=4))
            for x in ch
        )
        self.cv3 = nn.ModuleList(
            nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, self.nc, 1))
            for x in ch
        )
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

    def forward(self, x):
        shape = x[0].shape
        for i in range(self.nl):
            x[i] = torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1)
        if self.training:
            return x
        elif self.dynamic or self.shape != shape:
            self.anchors, self.strides = (x_.transpose(0, 1) for x_ in make_anchors(x, self.stride, 0.5))
            self.shape = shape

        box, cls = torch.cat([xi.view(shape[0], self.no, -1) for xi in x], 2).split(
            (self.reg_max * 4, self.nc), 1)
        dbox = dist2bbox(self.dfl(box), self.anchors.unsqueeze(0), xywh=True, dim=1) * self.strides
        y = torch.cat((dbox, cls.sigmoid()), 1)
        return y if self.export else (y, x)

    def bias_init(self):
        for a, b, s in zip(self.cv2, self.cv3, self.stride):
            a[-1].bias.data[:] = 1.0
            b[-1].bias.data[:self.nc] = math.log(5 / self.nc / (640 / s) ** 2)


# ==============================================================================
# GELAN-C MODEL — agent can restructure the full architecture
# ==============================================================================

class GELAN(nn.Module):
    """GELAN-C: GELAN architecture for object detection.

    Based on the gelan-c.yaml configuration.
    Agent is free to modify architecture, depths, widths, block types, etc.
    """

    def __init__(self, nc=NC):
        super().__init__()
        self.nc = nc

        # Backbone
        self.stem1 = Conv(3, 64, 3, 2)        # P1/2
        self.stem2 = Conv(64, 128, 3, 2)       # P2/4
        self.stage1 = RepNCSPELAN4(128, 256, 128, 64, 1)
        self.down1 = ADown(256, 256)            # P3/8
        self.stage2 = RepNCSPELAN4(256, 512, 256, 128, 1)
        self.down2 = ADown(512, 512)            # P4/16
        self.stage3 = RepNCSPELAN4(512, 512, 512, 256, 1)
        self.down3 = ADown(512, 512)            # P5/32
        self.stage4 = RepNCSPELAN4(512, 512, 512, 256, 1)

        # Head (FPN neck)
        self.spp = SPPELAN(512, 512, 256)

        self.up1 = nn.Upsample(scale_factor=2, mode='nearest')
        self.fpn1 = RepNCSPELAN4(1024, 512, 512, 256, 1)  # cat(spp_up, stage3)
        self.up2 = nn.Upsample(scale_factor=2, mode='nearest')
        self.fpn2 = RepNCSPELAN4(1024, 256, 256, 128, 1)  # cat(fpn1_up, stage2)

        self.pan_down1 = ADown(256, 256)
        self.pan1 = RepNCSPELAN4(768, 512, 512, 256, 1)    # cat(fpn2_down, fpn1)

        self.pan_down2 = ADown(512, 512)
        self.pan2 = RepNCSPELAN4(1024, 512, 512, 256, 1)   # cat(pan1_down, spp)

        # Detection head
        self.detect = DDetect(nc=nc, ch=(256, 512, 512))

        # For ComputeLoss compatibility
        self.hyp = {
            'box': BOX_GAIN, 'cls': CLS_GAIN, 'dfl': DFL_GAIN,
            'cls_pw': CLS_PW, 'fl_gamma': FL_GAMMA,
            'label_smoothing': LABEL_SMOOTHING,
        }
        self.stride = None
        self.names = {i: f'class{i}' for i in range(nc)}

        self._init_stride()

    def _init_stride(self):
        """Compute detection head strides by running a dummy forward pass."""
        m = self.detect
        s = 640
        dummy = torch.zeros(1, 3, s, s)
        # Forward through backbone to get feature map sizes
        x = self.stem1(dummy)
        x = self.stem2(x)
        x = self.stage1(x)
        x = self.down1(x)
        p3 = self.stage2(x)
        x = self.down2(p3)
        p4 = self.stage3(x)
        x = self.down3(p4)
        p5 = self.stage4(x)

        spp = self.spp(p5)
        fpn1 = self.fpn1(torch.cat([self.up1(spp), p4], 1))
        fpn2 = self.fpn2(torch.cat([self.up2(fpn1), p3], 1))
        pan1 = self.pan1(torch.cat([self.pan_down1(fpn2), fpn1], 1))
        pan2 = self.pan2(torch.cat([self.pan_down2(pan1), spp], 1))

        feats = [fpn2, pan1, pan2]
        m.stride = torch.tensor([s / x.shape[-2] for x in feats])
        self.stride = m.stride
        m.bias_init()

    def forward(self, x):
        # Backbone
        x = self.stem1(x)
        x = self.stem2(x)
        x = self.stage1(x)
        x = self.down1(x)
        p3 = self.stage2(x)
        x = self.down2(p3)
        p4 = self.stage3(x)
        x = self.down3(p4)
        p5 = self.stage4(x)

        # Neck
        spp = self.spp(p5)

        # FPN (top-down)
        fpn1 = self.fpn1(torch.cat([self.up1(spp), p4], 1))
        fpn2 = self.fpn2(torch.cat([self.up2(fpn1), p3], 1))

        # PAN (bottom-up)
        pan1 = self.pan1(torch.cat([self.pan_down1(fpn2), fpn1], 1))
        pan2 = self.pan2(torch.cat([self.pan_down2(pan1), spp], 1))

        # Detect
        return self.detect([fpn2, pan1, pan2])

    @property
    def model(self):
        """Compatibility property — returns list with detect head as last element."""
        return nn.ModuleList([self.detect])


# ==============================================================================
# OPTIMIZER — agent can modify
# ==============================================================================

def build_optimizer(model, lr0=LR0, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY):
    """Build optimizer with per-parameter-group settings."""
    g_bnw, g_w, g_b = [], [], []  # BN weight, weight, bias
    for v in model.modules():
        if hasattr(v, 'bias') and isinstance(v.bias, nn.Parameter):
            g_b.append(v.bias)
        if isinstance(v, nn.BatchNorm2d):
            g_bnw.append(v.weight)
        elif hasattr(v, 'weight') and isinstance(v.weight, nn.Parameter):
            g_w.append(v.weight)

    optimizer = torch.optim.SGD(g_bnw, lr=lr0, momentum=momentum, nesterov=True)
    optimizer.add_param_group({'params': g_w, 'weight_decay': weight_decay})
    optimizer.add_param_group({'params': g_b})

    LOGGER.info(f"Optimizer: SGD(lr={lr0}) with {len(g_bnw)} BN, {len(g_w)} weight, {len(g_b)} bias params")
    return optimizer


# ==============================================================================
# LEARNING RATE SCHEDULE — agent can modify
# ==============================================================================

def build_scheduler(optimizer, lrf=LRF, epochs=EPOCHS):
    """Build cosine LR scheduler."""
    lf = lambda x: ((1 - math.cos(x * math.pi / epochs)) / 2) * (lrf - 1) + 1
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
    return scheduler, lf


# ==============================================================================
# TRAINING LOOP
# ==============================================================================

def train():
    """Main training function."""
    total_start = time.time()

    # Device: prefer CUDA → MPS → CPU
    if torch.cuda.is_available():
        device = select_device('0')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = select_device('mps')
    else:
        device = select_device('cpu')
    LOGGER.info(f"Device: {device}")

    # Data
    data_dict = get_data_dict()
    train_loader, train_dataset = create_train_dataloader(
        data_dict, img_size=IMG_SIZE, batch_size=BATCH_SIZE, stride=32, hyp=AUG_HYP
    )
    val_loader = create_val_dataloader(data_dict, img_size=IMG_SIZE, stride=32)
    nb = len(train_loader)  # number of batches
    LOGGER.info(f"Train: {len(train_dataset)} images, {nb} batches")

    # Model
    model = GELAN(nc=NC).to(device)
    num_params = count_parameters(model)
    LOGGER.info(f"Model: GELAN-C with {num_params:.1f}M parameters")

    # Optimizer
    optimizer = build_optimizer(model, lr0=LR0, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    scheduler, lf = build_scheduler(optimizer, lrf=LRF, epochs=EPOCHS)

    # EMA
    ema = ModelEMA(model, decay=EMA_DECAY) if USE_EMA else None

    # Loss
    compute_loss = ComputeLoss(model, use_dfl=True)

    # AMP (only supported on CUDA, disabled on MPS/CPU)
    use_amp = USE_AMP and device.type == 'cuda'
    scaler = torch.amp.GradScaler(enabled=use_amp)

    # Reset VRAM tracking
    reset_vram_tracking()

    # Training
    LOGGER.info(f"\nStarting training for up to {EPOCHS} epochs (time budget: {TIME_BUDGET}s)...")
    training_start = time.time()
    nw = max(round(WARMUP_EPOCHS * nb), 100)  # warmup iterations
    num_epochs_done = 0

    for epoch in range(EPOCHS):
        model.train()
        mloss = torch.zeros(3, device=device)  # mean losses
        pbar = enumerate(train_loader)

        LOGGER.info(f'\nEpoch {epoch}/{EPOCHS - 1}')
        pbar = tqdm(pbar, total=nb, bar_format='{l_bar}{bar:10}{r_bar}{bar:-10b}')

        for i, (imgs, targets, paths, _) in pbar:
            # Check time budget
            elapsed = time.time() - training_start
            if elapsed >= TIME_BUDGET:
                LOGGER.info(f"Time budget ({TIME_BUDGET}s) reached at epoch {epoch}, batch {i}")
                break

            ni = i + nb * epoch  # number integrated batches
            imgs = imgs.to(device, non_blocking=True).float() / 255.0

            # Warmup
            if ni <= nw:
                xi = [0, nw]
                for j, x in enumerate(optimizer.param_groups):
                    x['lr'] = np.interp(ni, xi, [WARMUP_BIAS_LR if j == 2 else 0.0, x['initial_lr'] * lf(epoch)])
                    if 'momentum' in x:
                        x['momentum'] = np.interp(ni, xi, [WARMUP_MOMENTUM, MOMENTUM])

            # Forward
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                pred = model(imgs)
                loss, loss_items = compute_loss(pred, targets.to(device))

            # Backward
            scaler.scale(loss).backward()

            # Optimize
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            # EMA update
            if ema:
                ema.update(model)

            # Log
            mloss = (mloss * i + loss_items) / (i + 1)
            if torch.cuda.is_available():
                mem = f'{torch.cuda.memory_reserved() / 1E9:.3g}G'
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                mem = f'{torch.mps.current_allocated_memory() / 1E9:.3g}G'
            else:
                mem = '0G'
            pbar.set_description(
                f'{epoch}/{EPOCHS - 1} mem={mem} '
                f'box={mloss[0]:.4f} cls={mloss[1]:.4f} dfl={mloss[2]:.4f}'
            )

        # Check time budget at epoch end
        elapsed = time.time() - training_start
        if elapsed >= TIME_BUDGET:
            num_epochs_done = epoch + (i + 1) / nb
            break

        # Scheduler step
        scheduler.step()
        num_epochs_done = epoch + 1

    training_seconds = time.time() - training_start
    peak_vram = get_peak_vram_mb()

    # Evaluate
    LOGGER.info("\nEvaluating...")
    eval_model = ema.ema if ema else model
    results = evaluate_map(eval_model, val_loader, device, half=use_amp)

    total_seconds = time.time() - total_start

    # Print results
    print_results(
        results=results,
        training_seconds=training_seconds,
        total_seconds=total_seconds,
        peak_vram_mb=peak_vram,
        num_epochs=num_epochs_done,
        num_params_M=num_params,
        img_size=IMG_SIZE,
    )


# Need numpy for warmup interpolation
import numpy as np

if __name__ == "__main__":
    train()
