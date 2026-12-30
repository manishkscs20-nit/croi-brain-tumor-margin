"""PG-NestNet, the tumor-aware reconstruction prior, the eight baselines and the nine ablations."""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as cfg


class ResUnit(nn.Module):
    """Residual unit with a projection shortcut."""

    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, 1, 1, bias=False),
            nn.BatchNorm2d(cout),
        )
        self.skip = (
            nn.Identity()
            if cin == cout and stride == 1
            else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        )

    def forward(self, x):
        return F.relu(self.body(x) + self.skip(x))


class CSGE(nn.Module):
    """Cross-stream gated exchange between the T1-weighted and the fluid-sensitive stream."""

    def __init__(self, c, exchange="gated"):
        super().__init__()
        self.exchange = exchange
        mk = lambda: nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False),
            nn.Conv2d(c, c, 1, bias=False),
            nn.BatchNorm2d(c),
        )
        if exchange == "gated":
            self.gate = nn.Conv2d(2 * c, 2 * c, 1)
            self.ba, self.ab = mk(), mk()
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, -2.0)
        self.fuse = nn.Sequential(
            nn.Conv2d(2 * c, 2 * c, 1, bias=False), nn.BatchNorm2d(2 * c), nn.ReLU(inplace=True)
        )

    def forward(self, a, b):
        if self.exchange == "gated":
            ga, gb = torch.sigmoid(self.gate(torch.cat([a, b], 1))).chunk(2, 1)
            a, b = a + ga * self.ba(b), b + gb * self.ab(a)
        return a, b, self.fuse(torch.cat([a, b], 1))


class MDLK(nn.Module):
    """Multi-dilation large-kernel context block."""

    def __init__(self, c, k=7, dils=(1, 2, 3), expand=2):
        super().__init__()
        self.dw = nn.ModuleList(
            [nn.Conv2d(c, c, k, padding=d * (k // 2), dilation=d, groups=c) for d in dils]
        )
        self.norm = nn.GroupNorm(1, c)
        self.mlp = nn.Sequential(nn.Conv2d(c, expand * c, 1), nn.GELU(), nn.Conv2d(expand * c, c, 1))
        self.gamma = nn.Parameter(1e-2 * torch.ones(1, c, 1, 1))

    def forward(self, x):
        return x + self.gamma * self.mlp(self.norm(sum(d(x) for d in self.dw)))


class PEBlock(nn.Module):
    """Convolution block of PE-Net with a residual projection."""

    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)
        )
        self.c2 = nn.Sequential(
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)
        )
        self.res = nn.Conv2d(cin, cout, 1, bias=False)

    def forward(self, x):
        return self.c2(self.c1(x)) + self.res(x)


PRIOR_WIDTHS = (16, 32, 64, 128, 256)


class TumorPriorNet(nn.Module):
    """Reconstruction network of PE-Net (step 1) in 2.5-D."""

    def __init__(self, cin, widths=PRIOR_WIDTHS):
        super().__init__()
        w = widths
        self.enc = nn.ModuleList([PEBlock(cin, w[0])] + [PEBlock(w[i - 1], w[i]) for i in range(1, len(w))])
        self.up = nn.ModuleList(
            [nn.ConvTranspose2d(w[i + 1], w[i], 4, 2, 1) for i in reversed(range(len(w) - 1))]
        )
        self.dec = nn.ModuleList([PEBlock(2 * w[i], w[i]) for i in reversed(range(len(w) - 1))])
        self.head = nn.Conv2d(w[0], 4, 1)

    def encode(self, x):
        f = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            f.append(x)
        return f

    def forward(self, x):
        f = self.encode(x)
        h = f[-1]
        for up, dec, k in zip(self.up, self.dec, reversed(f[:-1])):
            h = dec(torch.cat([up(h), k], 1))
        return self.head(h)


PRIOR_STATES = {}


class FrozenPrior(nn.Module):
    """Holds the frozen encoder of the reconstruction network."""

    def __init__(self, cin, prompt=cfg.PRIOR_PROMPT):
        super().__init__()
        self.net = TumorPriorNet(cin)
        self.key = ((cin // 4 - 1) // 2, prompt)
        if self.key in PRIOR_STATES:
            self.net.load_state_dict(PRIOR_STATES[self.key])
        for q in self.net.parameters():
            q.requires_grad = False

    def train(self, mode=True):
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, x):
        return self.net.encode(x)


class PENet2D(nn.Module):
    """Segmentation network of PE-Net (step 2) in 2.5-D."""

    def __init__(self, cin, cout=3, w=PRIOR_WIDTHS):
        super().__init__()
        self.prior = FrozenPrior(cin, "mask")  # PE-Net's own prompt
        pw = PRIOR_WIDTHS
        self.enc = nn.ModuleList([PEBlock(cin, w[0])] + [PEBlock(w[i - 1], w[i]) for i in range(1, len(w))])
        self.comb = nn.Conv2d(w[-1] + pw[-1], w[-1], 1)
        self.up = nn.ModuleList(
            [nn.ConvTranspose2d(w[i + 1], w[i], 4, 2, 1) for i in reversed(range(len(w) - 1))]
        )
        self.dec = nn.ModuleList([PEBlock(2 * w[i] + pw[i], w[i]) for i in reversed(range(len(w) - 1))])
        self.out = nn.Conv2d(w[0], cout, 1)

    def forward(self, x):
        pf = self.prior(x)
        s = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            s.append(x)
        h = self.comb(torch.cat([s.pop(), pf[-1]], 1))
        for l, (up, dec) in enumerate(zip(self.up, self.dec)):
            k = len(s) - 1
            h = dec(torch.cat([up(h), s.pop(), pf[k]], 1))
        return self.out(h)


class PriorGate(nn.Module):
    """Gated fusion of the frozen prior features."""

    def __init__(self, cs, ct):
        super().__init__()
        self.g = nn.Conv2d(cs + ct, ct, 1)
        nn.init.zeros_(self.g.weight)
        nn.init.zeros_(self.g.bias)

    def forward(self, s, t):
        return torch.sigmoid(self.g(torch.cat([s, t], 1))) * t


class PGNestNet(nn.Module):
    """Prior-guided nested segmentation network (2.5-D)."""

    def __init__(
        self,
        context=cfg.SEG_CONTEXT,
        widths=(16, 32, 64, 128, 256),
        dual=True,
        exchange="gated",
        mdlk=True,
        nested=True,
        deep_sup=True,
        boundary=True,
        prior=cfg.PRIOR_PROMPT,
        prior_gate=True,
    ):
        super().__init__()
        self.n_ctx, self.dual, self.nested, self.deep_sup, self.boundary = (
            2 * context + 1,
            dual,
            nested,
            deep_sup,
            boundary,
        )
        cin = 2 * self.n_ctx if dual else 4 * self.n_ctx
        w = widths if dual else tuple(2 * x for x in widths)

        def encoder(ci):
            return nn.ModuleList(
                [ResUnit(ci, w[0])] + [ResUnit(w[i - 1], w[i], stride=2) for i in range(1, len(w))]
            )

        self.encA = encoder(cin)
        if dual:
            self.encB = encoder(cin)
            self.csge = nn.ModuleList([CSGE(c, exchange) for c in w])
        f = tuple(2 * x for x in widths)  # fused widths
        self.use_prior = bool(prior)
        pw = PRIOR_WIDTHS if prior else (0,) * len(f)
        if prior:
            self.prior = FrozenPrior(4 * self.n_ctx, prior)
            self.pgate = (
                nn.ModuleList([PriorGate(f[i], pw[i]) for i in range(len(f))]) if prior_gate else None
            )
            self.comb = nn.Sequential(
                nn.Conv2d(f[-1] + pw[-1], f[-1], 1, bias=False), nn.BatchNorm2d(f[-1]), nn.ReLU(inplace=True)
            )
        self.bott = nn.Sequential(MDLK(f[-1]), MDLK(f[-1])) if mdlk else ResUnit(f[-1], f[-1])
        self.up = nn.ModuleList(
            [nn.ConvTranspose2d(f[i + 1], f[i], 2, stride=2) for i in reversed(range(len(f) - 1))]
        )
        self.dec = nn.ModuleList([ResUnit(2 * f[i] + pw[i], f[i]) for i in reversed(range(len(f) - 1))])
        self.head = nn.Conv2d(f[0], 3, 1)
        self.aux = nn.ModuleList([nn.Conv2d(f[2], 3, 1), nn.Conv2d(f[1], 3, 1)]) if deep_sup else None

    def forward(self, x):
        size = x.shape[-2:]
        skips = []
        pf = self.prior(x) if self.use_prior else None
        if self.dual:
            a, b = x[:, : 2 * self.n_ctx], x[:, 2 * self.n_ctx :]  # [T1, T1ce] | [T2, FLAIR]
            for l in range(len(self.encA)):
                a, b = self.encA[l](a), self.encB[l](b)
                a, b, s = self.csge[l](a, b)
                skips.append(s)
        else:
            for l in range(len(self.encA)):
                x = self.encA[l](x)
                skips.append(x)
        h = skips.pop()
        if self.use_prior:
            if self.pgate is not None:
                pf = [g(sk, t) for g, sk, t in zip(self.pgate, skips + [h], pf)]
            h = self.comb(torch.cat([h, pf[-1]], 1))
        h = self.bott(h)
        feats = []
        for up, dec in zip(self.up, self.dec):
            k = len(skips) - 1
            h = dec(torch.cat([up(h), skips.pop()] + ([pf[k]] if self.use_prior else []), 1))
            feats.append(h)
        out = self.head(h)
        if self.training and self.deep_sup:
            return out, [
                F.interpolate(hd(fm), size=size, mode="bilinear", align_corners=False)
                for hd, fm in zip(self.aux, feats[1:3])
            ]
        return out


class UNet2D(nn.Module):
    """Plain U-Net (Ronneberger et al. 2015) with batch normalization."""

    def __init__(self, cin, cout=3, ch=(32, 64, 128, 256, 512)):
        super().__init__()
        blk = lambda i, o: nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1, bias=False),
            nn.BatchNorm2d(o),
            nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1, bias=False),
            nn.BatchNorm2d(o),
            nn.ReLU(inplace=True),
        )
        self.enc = nn.ModuleList([blk(cin, ch[0])] + [blk(ch[i], ch[i + 1]) for i in range(4)])
        self.up = nn.ModuleList(
            [nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(4))]
        )
        self.dec = nn.ModuleList([blk(2 * ch[i], ch[i]) for i in reversed(range(4))])
        self.out = nn.Conv2d(ch[0], cout, 1)

    def forward(self, x):
        s = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            s.append(x)
        x = s.pop()
        for u, d in zip(self.up, self.dec):
            x = d(torch.cat([u(x), s.pop()], 1))
        return self.out(x)


class RecursiveAttentionBlock(nn.Module):
    """Recursive attention block of RecAttn U-Net."""

    def __init__(self, cg, cx, ci, steps=3):
        super().__init__()
        self.steps = steps
        self.wg = nn.Sequential(nn.Conv2d(cg, ci, 1), nn.BatchNorm2d(ci))
        self.wx = nn.Sequential(nn.Conv2d(cx, ci, 1), nn.BatchNorm2d(ci))
        self.psi = nn.Sequential(nn.Conv2d(ci, 1, 1), nn.BatchNorm2d(1))
        self.wr = nn.Conv2d(1, 1, 3, padding=1)

    def forward(self, g, x):
        a = torch.sigmoid(self.psi(F.relu(self.wg(g) + self.wx(x))))
        for _ in range(self.steps - 1):
            a = torch.sigmoid(self.wr(a))
        return x * a


class RecAttnUNet(nn.Module):
    """RecAttn U-Net baseline: residual U-Net with recursive attention gates and deep supervision."""

    def __init__(self, cin, cout=3, base=32, steps=3):
        super().__init__()
        ch = [base * 2**i for i in range(5)]
        self.enc = nn.ModuleList([ResUnit(cin, ch[0])] + [ResUnit(ch[i], ch[i + 1]) for i in range(4)])
        self.up = nn.ModuleList(
            [nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(4))]
        )
        self.att = nn.ModuleList(
            [RecursiveAttentionBlock(ch[i], ch[i], ch[i] // 2, steps) for i in reversed(range(4))]
        )
        self.dec = nn.ModuleList([ResUnit(ch[i] * 2, ch[i]) for i in reversed(range(4))])
        self.out = nn.Conv2d(ch[0], cout, 1)
        self.aux = nn.ModuleList([nn.Conv2d(ch[2], cout, 1), nn.Conv2d(ch[1], cout, 1)])

    def forward(self, x):
        size = x.shape[-2:]
        s = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            s.append(x)
        x = s.pop()
        feats = []
        for up, att, dec in zip(self.up, self.att, self.dec):
            x = up(x)
            k = s.pop()
            x = dec(torch.cat([att(x, k), x], 1))
            feats.append(x)
        out = self.out(x)
        if self.training:
            return out, [
                F.interpolate(h(f), size=size, mode="bilinear", align_corners=False)
                for h, f in zip(self.aux, feats[1:3])
            ]
        return out


class FirstOutput(nn.Module):
    """Wraps MONAI models that return a list (UNet++) -> main output only."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        y = self.m(x)
        return y[0] if isinstance(y, (list, tuple)) else y


def make_swin(cin):
    from monai.networks.nets import SwinUNETR

    try:
        return SwinUNETR(
            in_channels=cin, out_channels=3, feature_size=24, spatial_dims=2, use_checkpoint=False
        )
    except TypeError:
        return SwinUNETR(
            img_size=(cfg.SEG_SIZE, cfg.SEG_SIZE),
            in_channels=cin,
            out_channels=3,
            feature_size=24,
            spatial_dims=2,
        )


def build_model(name):
    """Returns (model, nested_head, boundary_loss, context)."""
    cin = 4 * (2 * cfg.SEG_CONTEXT + 1)
    from monai.networks.nets import AttentionUnet, BasicUNetPlusPlus, SegResNet

    if name == "PG-NestNet":
        return PGNestNet(), True, True, cfg.SEG_CONTEXT
    if name in cfg.ABLATIONS:
        kw = dict(cfg.ABLATIONS[name])
        ctx = kw.pop("context", cfg.SEG_CONTEXT)
        bnd = kw.pop("boundary", True)
        m = PGNestNet(context=ctx, **kw)
        return m, m.nested, bnd, ctx
    if name == "UNet":
        return UNet2D(cin), False, False, cfg.SEG_CONTEXT
    if name == "AttentionUNet":
        return (
            AttentionUnet(
                spatial_dims=2,
                in_channels=cin,
                out_channels=3,
                channels=(32, 64, 128, 256, 512),
                strides=(2, 2, 2, 2),
            ),
            False,
            False,
            cfg.SEG_CONTEXT,
        )
    if name == "UNetPlusPlus":
        return (
            FirstOutput(
                BasicUNetPlusPlus(
                    spatial_dims=2, in_channels=cin, out_channels=3, features=(32, 64, 128, 256, 512, 32)
                )
            ),
            False,
            False,
            cfg.SEG_CONTEXT,
        )
    if name == "SegResNet":
        return (
            SegResNet(
                spatial_dims=2,
                in_channels=cin,
                out_channels=3,
                init_filters=32,
                blocks_down=(1, 2, 2, 4),
                blocks_up=(1, 1, 1),
            ),
            False,
            False,
            cfg.SEG_CONTEXT,
        )
    if name == "SwinUNETR":
        return make_swin(cin), False, False, cfg.SEG_CONTEXT
    if name == "RecAttnUNet":
        return RecAttnUNet(cin), False, False, cfg.SEG_CONTEXT
    if name == "PE-Net":
        return PENet2D(cin), False, False, cfg.SEG_CONTEXT
    if name == "PE-Net-L":
        return PENet2D(cin, w=(32, 64, 128, 256, 512)), False, False, cfg.SEG_CONTEXT
    raise ValueError(name)


def uses_prior(net):
    return any(isinstance(m, FrozenPrior) for m in net.modules())


def count_params(m):
    """Inference parameters in millions."""
    return (
        sum(
            p.numel()
            for n, p in m.named_parameters()
            if not any(t in n for t in ("prior.net.up", "prior.net.dec", "prior.net.head"))
        )
        / 1e6
    )


def count_trainable(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad) / 1e6


def gflops(m, ctx):
    try:
        from torch.utils.flop_counter import FlopCounterMode

        m = copy.deepcopy(m).cpu().eval()
        x = torch.zeros(1, 4 * (2 * ctx + 1), cfg.SEG_SIZE, cfg.SEG_SIZE)
        with FlopCounterMode(display=False) as fc:
            m(x)
        return fc.get_total_flops() / 1e9
    except Exception as e:
        print("  FLOP count failed:", e)
        return float("nan")
