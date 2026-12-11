"""Fair comparison with the nnU-Net baseline (Andreas 2026-12-10): our model inside nnU-Net's setup.

Network: u = x + N(x), logit = FrangiNet(u). N is exactly the baseline's network (residual-encoder U-Net M from the
same plans, nnUNetResEncUNetMPlans 2d) with one output channel and its last layer zero-initialised, so the model starts
as Frangi-Net on the input (the image-level identity of the revised method, `--p-residual=1`). Frangi-Net has the
revised method's settings (results/step1b/hybrid_v5 s_options: Fu's kernels with zero DC for the fine scales, fixed
kernels, per-scale c calibrated label-free on the fold's training images with the noise floor 3, reflect padding,
monotone head). No similarity loss (lambda_s = 0).

Everything else is the baseline's nnU-Net v2 trainer (nnUNetTrainer_250epochs): same preprocessed data (z-score
normalisation, native resolution), splits, patch size, batch size, oversampling, augmentation, SGD / poly schedule,
Dice + CE loss, mixed precision, sliding-window inference with mirroring. Two changes are forced by the model:
- no deep supervision: the decoder's low-resolution outputs would be images, not segmentations;
- Frangi-Net runs in float32 (outside autocast): exp() of the Frangi terms overflows in float16.
Scale: our pipeline resamples every image by s = W_REF / w (mean vessel width w -> W_REF = 3 px) and runs Frangi-Net
at sigma 0.5 ... 4.0 on that grid. nnU-Net keeps the native grid, so Frangi-Net's sigmas (and the zero-DC limit) are
divided by s of the training dataset instead; the same vessel widths are covered. Transfer inputs are resampled to the
source's native grid by nnU-Net's rule (scripts/nnunet/nnunet_io.py tpredin), so the sigmas stay those of the source.
Two-class output for nnU-Net's softmax: (-z / 2, z / 2), whose vessel probability is sigmoid(z).

Found by nnU-Net through nnUNet_extTrainer=<repo>/scripts/nnunet/ext (no change to the installed package).
"""
import json
import os
import re
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)
from vessel.franginet import SIGMAS_BVM, FrangiNet  # noqa: E402

W_REF = 3.0
S_OPTIONS = dict(kernels="fu", train_kernels=False, c0="auto", in_range="01", padding="reflect", head="monotone",
                 c_floor=3.0)  # hybrid_v5 s_options (all others at their defaults); zero_mean = 1.0 on S's grid


def scale_factor(dataset_name):
    """s = W_REF / mean vessel width of the training labels (results/stats, as train_hybrid.py --scale=mean)."""
    n = re.match(r"Dataset\d+_(?:smoke_)?indomain_(.+)$", dataset_name).group(1)
    st = json.load(open(os.path.join(REPO, "results", "stats", f"{n}.json")))
    return W_REF / st["width_train_px"]["area_over_length"]


class SeparableFrangiNet(FrangiNet):
    """FrangiNet with its fixed Hessian kernels applied as sums of separable (column, row) 1-D convolutions: each
    kernel is exactly a sum of at most two outer products (Fu's kernels are np.gradient of a separable Gaussian; the
    zero-DC correction adds a rank-one constant), found by SVD (components below 1e-5 of the largest singular value are float32 rounding noise and dropped). Same result up to ~1e-5 relative; needed because
    cuDNN's 2-D convolution with the native-resolution kernels (up to 51 x 51 px) takes minutes per batch."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        assert not any(k.requires_grad for k in self.kernels) and not self.fine_idx
        self.n_comp = []
        for k, W in enumerate(self.kernels):
            cols, rows, chan = [], [], []
            for c in range(3):
                U, sv, Vt = np.linalg.svd(W[c, 0].detach().double().numpy())
                for j in np.flatnonzero(sv > 1e-5 * sv[0]):
                    cols.append(U[:, j] * sv[j])
                    rows.append(Vt[j])
                    chan.append(c)
            n = W.shape[-1]
            self.register_buffer(f"col{k}", torch.tensor(np.array(cols), dtype=torch.float32).view(-1, 1, n, 1),
                                 persistent=False)
            self.register_buffer(f"row{k}", torch.tensor(np.array(rows), dtype=torch.float32).view(-1, 1, 1, n),
                                 persistent=False)
            self.n_comp.append(chan)

    def hessian(self, x, k, hi=False):
        s = self.sigmas[k]
        col, row = getattr(self, f"col{k}"), getattr(self, f"row{k}")
        r = col.shape[2] // 2
        xp = F.pad(x, (r, r, r, r), mode="reflect") if self.padding == "reflect" else F.pad(x, (r, r, r, r))
        y = F.conv2d(F.conv2d(xp, col), row, groups=col.shape[0])
        chan = self.n_comp[k]
        h = [sum(y[:, j:j + 1] for j in range(len(chan)) if chan[j] == c) for c in range(3)]
        return torch.cat(h, 1) * s ** (2 * self.gamma)


class FrangiRes(nn.Module):
    def __init__(self, N, s):
        super().__init__()
        self.N = N
        self.decoder = N.decoder  # nnU-Net touches network.decoder.deep_supervision
        self.S = SeparableFrangiNet(tuple(x / s for x in SIGMAS_BVM), True, zero_mean=1.0 / s, **S_OPTIONS)
        last = N.decoder.seg_layers[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, x):
        u = x + self.N(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = self.S(u.float())
        return torch.cat([-0.5 * z, 0.5 * z], 1)


class nnUNetTrainer_250epochs_FrangiRes(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 250
        self.enable_deep_supervision = False

    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager, num_input_channels, num_output_channels,
                                   enable_deep_supervision=True):
        assert num_output_channels == 2 and num_input_channels == 1
        N = nnUNetTrainer.build_network_architecture(plans_manager, configuration_manager, num_input_channels, 1,
                                                     False)
        return FrangiRes(N, scale_factor(plans_manager.dataset_name))

    def set_deep_supervision_enabled(self, enabled):
        pass  # no deep supervision (module docstring)

    def initialize(self):
        """Fresh start: calibrate Frangi-Net's c on the fold's training images (preprocessed, i.e. z-scored, as N's
        identity start feeds them to Frangi-Net). A resumed run overwrites these values from the checkpoint."""
        super().initialize()
        tr, _ = self.do_split()
        ds = self.dataset_class(self.preprocessed_dataset_folder, tr)
        imgs = []
        for k in tr:
            d = np.asarray(ds.load_case(k)[0][:], np.float32)  # (channel 1, z 1, H, W)
            imgs.append(d.reshape(d.shape[-2], d.shape[-1]))
        net = self.network._orig_mod if hasattr(self.network, "_orig_mod") else self.network
        c = net.S.calibrate_c(imgs)
        self.print_to_log_file(f"FrangiRes: sigmas {[round(x, 3) for x in net.S.sigmas]}, calibrated c "
                               f"{[round(x, 4) for x in c]} on {len(imgs)} training images")


class nnUNetTrainer_smoke_FrangiRes(nnUNetTrainer_250epochs_FrangiRes):
    """Smoke test only (2 short epochs); results folder deleted afterwards."""

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 2
        self.num_iterations_per_epoch = 10
        self.num_val_iterations_per_epoch = 3
