"""Networks. UNet: the in-domain upper bound and black-box baseline (plan 3.3, section 4)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """Plain U-Net: `levels` poolings, `base` filters at the first level, doubled per level; logits out."""

    def __init__(self, cin=1, cout=1, base=32, levels=4):
        super().__init__()
        ch = [base * 2 ** k for k in range(levels + 1)]
        self.down = nn.ModuleList([_block(cin, ch[0])] + [_block(ch[k], ch[k + 1]) for k in range(levels)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[k + 1], ch[k], 2, stride=2) for k in reversed(range(levels))])
        self.dec = nn.ModuleList([_block(2 * ch[k], ch[k]) for k in reversed(range(levels))])
        self.head = nn.Conv2d(ch[0], cout, 1)
        self.levels = levels

    def forward(self, x):
        skips = []
        for k, blk in enumerate(self.down):
            x = blk(x if k == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], 1))
        return self.head(x)


class _NoMargin:
    """View of a model with pred_margin = 0 (predict's recursion)."""

    def __init__(self, model):
        self.model = model

    def __getattr__(self, k):
        return 0 if k == "pred_margin" else getattr(self.model, k)

    def __call__(self, x):
        return self.model(x)


@torch.no_grad()
def predict(model, img, device, tile=512, overlap=64):
    """Probability map for a full 2-D image (numpy, H x W). Pads to a multiple of 2^levels; images larger than
    `tile` are processed in overlapping tiles whose centres are kept. model.pred_margin = M > 0: the image is first
    padded by M px of reflected context (no image border inside P's receptive field). Models with `out_div` = r > 1 (Pipeline with
    p_res) take an input r times finer than their output: the result is ceil(H / r) x ceil(W / r)."""
    import numpy as np
    m = getattr(model, "mult", None) or 2 ** model.levels
    r = getattr(model, "out_div", 1)
    M = int(getattr(model, "pred_margin", 0)) // m * m  # reflected context (multiple of m: the output grid stays aligned)
    if M:
        Ho, Wo = -(-img.shape[0] // r), -(-img.shape[1] // r)
        p = predict(_NoMargin(model), np.pad(img, M, mode="reflect"), device, tile, overlap)
        return p[M // r:M // r + Ho, M // r:M // r + Wo]
    H, W = img.shape
    Ho, Wo = -(-H // r), -(-W // r)
    if max(H, W) <= tile:
        ph, pw = -H % m, -W % m
        x = torch.from_numpy(np.pad(img, ((0, ph), (0, pw)), mode="reflect"))[None, None].to(device)
        return torch.sigmoid(model(x))[0, 0, :Ho, :Wo].cpu().numpy()
    tile, overlap = tile // m * m, overlap // m * m  # tiles and overlaps on the output grid stay integral
    out = np.zeros((Ho, Wo), np.float32)
    step = tile - 2 * overlap
    pad = np.pad(img, ((overlap, overlap + tile), (overlap, overlap + tile)), mode="reflect")
    for y in range(0, H, step):
        for x0 in range(0, W, step):
            t = torch.from_numpy(np.ascontiguousarray(pad[y:y + tile, x0:x0 + tile]))[None, None].to(device)
            p = torch.sigmoid(model(t))[0, 0].cpu().numpy()
            yo, xo, ov = y // r, x0 // r, overlap // r
            hh, ww = min(step // r, Ho - yo), min(step // r, Wo - xo)
            out[yo:yo + hh, xo:xo + ww] = p[ov:ov + hh, ov:ov + ww]
    return out
