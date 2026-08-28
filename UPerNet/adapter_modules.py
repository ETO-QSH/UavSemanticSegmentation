import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from functools import partial
from timm.layers import DropPath
from torch.nn.init import constant_, xavier_uniform_

try:
    from mmcv.ops import MultiScaleDeformableAttention as MSDeformAttn
    MMCV_ATTENTION = True
except Exception:
    MMCV_ATTENTION = False


class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format='channels_first'):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format

    def forward(self, x):
        if self.data_format == 'channels_last':
            return F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)
        dtype = x.dtype
        x = x.float()
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x.to(dtype)


class MMCVMSDeformAttn(MSDeformAttn):
    def _reset_parameters(self):
        constant_(self.sampling_offsets.weight, 0.)
        thetas = torch.arange(self.num_heads, dtype=torch.float32) * (2 * math.pi / self.num_heads)
        grid = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid = (grid / grid.abs().max(-1, keepdim=True)[0]).view(
            self.num_heads, 1, 1, 2).repeat(1, self.num_levels, self.num_points, 1)
        for i in range(self.num_points):
            grid[:, :, i] *= i + 1
        with torch.no_grad():
            self.sampling_offsets.bias.copy_(grid.reshape(-1))
        constant_(self.attention_weights.weight, 0.)
        constant_(self.attention_weights.bias, 0.)
        xavier_uniform_(self.value_proj.weight)
        constant_(self.value_proj.bias, 0.)
        xavier_uniform_(self.output_proj.weight)
        constant_(self.output_proj.bias, 0.)


def get_reference_points(spatial_shapes, device):
    refs = []
    for H, W in spatial_shapes:
        y, x = torch.meshgrid(
            torch.linspace(.5, H-.5, H, device=device),
            torch.linspace(.5, W-.5, W, device=device), indexing='ij')
        refs.append(torch.stack((x.reshape(-1) / W, y.reshape(-1) / H), -1)[None])
    return torch.cat(refs, 1)[:, :, None]


def deform_inputs(x):
    _, _, h, w = x.shape
    s1 = torch.as_tensor([(h//8, w//8), (h//16, w//16), (h//32, w//32)],
                          dtype=torch.long, device=x.device)
    l1 = torch.cat((s1.new_zeros(1), s1.prod(1).cumsum(0)[:-1]))
    r1 = get_reference_points([(h//16, w//16)], x.device)

    s2 = torch.as_tensor([(h//16, w//16)], dtype=torch.long, device=x.device)
    l2 = torch.cat((s2.new_zeros(1), s2.prod(1).cumsum(0)[:-1]))
    r2 = get_reference_points([(h//8, w//8), (h//16, w//16), (h//32, w//32)], x.device)
    return [r1, s1, l1], [r2, s2, l2]


class ConvFFN(nn.Module):
    def __init__(self, dim, ratio=.25):
        super().__init__()

        hidden = int(dim * ratio)

        self.fc1 = nn.Linear(dim, hidden)

        self.dw = nn.Conv2d(
            hidden,
            hidden,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=hidden
        )

        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x, H, W):
        B, N, C = x.shape

        x = self.fc1(x)

        # ViT-Adapter 的 c 是三个尺度拼接：
        #
        # c2: H*2 × W*2
        # c3: H   × W
        # c4: H/2 × W/2
        #
        # token 数：
        # 4HW + HW + HW/4 = 21HW/4
        #
        # 所以：
        # n = N / 21
        n = N // 21

        x1 = x[:, :16 * n, :]
        x2 = x[:, 16 * n:20 * n, :]
        x3 = x[:, 20 * n:, :]

        x1 = x1.transpose(1, 2).reshape(
            B, -1, H * 2, W * 2
        )

        x2 = x2.transpose(1, 2).reshape(
            B, -1, H, W
        )

        x3 = x3.transpose(1, 2).reshape(
            B, -1, H // 2, W // 2
        )

        x1 = self.dw(x1).flatten(2).transpose(1, 2)
        x2 = self.dw(x2).flatten(2).transpose(1, 2)
        x3 = self.dw(x3).flatten(2).transpose(1, 2)

        x = torch.cat([x1, x2, x3], dim=1)

        x = self.act(x)
        x = self.fc2(x)

        return x


class Injector(nn.Module):
    def __init__(self, dim, heads, points, init_values=0., deform_ratio=.5, with_cp=False):
        super().__init__()
        self.with_cp = with_cp
        self.qnorm = nn.LayerNorm(dim)
        self.fnorm = nn.LayerNorm(dim)
        self.gamma = nn.Parameter(torch.ones(dim) * init_values)
        self.attn = MMCVMSDeformAttn(
            embed_dims=dim, num_heads=heads, num_levels=3,
            num_points=points, batch_first=True)

    def forward(self, q, ref, feat, shapes, starts):
        def inner(q, feat):
            a = self.attn(self.qnorm(q), None, self.fnorm(feat),
                          None, None, None, ref, shapes, starts)
            return q + self.gamma * a
        if self.with_cp and q.requires_grad:
            return cp.checkpoint(inner, q, feat, use_reentrant=False)
        return inner(q, feat)


class Extractor(nn.Module):
    def __init__(self, dim, heads, points, ratio=.25, drop_path=0., with_cp=False):
        super().__init__()
        self.with_cp = with_cp
        self.qnorm = nn.LayerNorm(dim)
        self.fnorm = nn.LayerNorm(dim)
        self.attn = MMCVMSDeformAttn(
            embed_dims=dim, num_heads=heads, num_levels=1,
            num_points=points, batch_first=True)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = ConvFFN(dim, ratio)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, q, ref, feat, shapes, starts, H, W):
        def inner(q, feat):
            a = self.attn(self.qnorm(q), None, self.fnorm(feat),
                          None, None, None, ref, shapes, starts)
            q = q + a
            q = q + self.drop_path(self.ffn(self.ffn_norm(q), H, W))
            return q
        if self.with_cp and q.requires_grad:
            return cp.checkpoint(inner, q, feat, use_reentrant=False)
        return inner(q, feat)


class InteractionBlock(nn.Module):
    def __init__(self, dim, num_heads=16, n_points=4, cffn_ratio=.25,
                 drop_path=0., init_values=0., with_cp=True, extra_extractor=False):
        super().__init__()
        self.injector = Injector(dim, num_heads, n_points, init_values, .5, with_cp)
        self.extractor = Extractor(dim, num_heads, n_points, cffn_ratio, drop_path, with_cp)
        self.extra = nn.ModuleList([
            Extractor(dim, num_heads, n_points, cffn_ratio, drop_path, with_cp)
            for _ in range(2 if extra_extractor else 0)
        ])

    def forward(self, x, c, blocks, d1, d2, H, W):
        x = self.injector(x, d1[0], c, d1[1], d1[2])
        for blk in blocks:
            x = blk(x, H, W)
        c = self.extractor(c, d2[0], x, d2[1], d2[2], H, W)
        for ext in self.extra:
            c = ext(c, d2[0], x, d2[1], d2[2], H, W)
        return x, c


class SpatialPriorModule(nn.Module):
    def __init__(self, inplanes=64, embed_dim=1024, with_cp=True):
        super().__init__()
        self.with_cp = with_cp
        self.stem = nn.Sequential(
            nn.Conv2d(3, inplanes, 3, 2, 1, bias=False), LayerNorm(inplanes),
            nn.ReLU(True), nn.Conv2d(inplanes, inplanes, 3, 1, 1, bias=False),
            LayerNorm(inplanes), nn.ReLU(True),
            nn.Conv2d(inplanes, inplanes, 3, 1, 1, bias=False),
            LayerNorm(inplanes), nn.ReLU(True),
            nn.MaxPool2d(3, 2, 1))
        self.conv2 = nn.Sequential(nn.Conv2d(inplanes, inplanes*2, 3, 2, 1, bias=False),
                                   LayerNorm(inplanes*2), nn.ReLU(True))
        self.conv3 = nn.Sequential(nn.Conv2d(inplanes*2, inplanes*4, 3, 2, 1, bias=False),
                                   LayerNorm(inplanes*4), nn.ReLU(True))
        self.conv4 = nn.Sequential(nn.Conv2d(inplanes*4, inplanes*4, 3, 2, 1, bias=False),
                                   LayerNorm(inplanes*4), nn.ReLU(True))
        self.fc1 = nn.Conv2d(inplanes, embed_dim, 1)
        self.fc2 = nn.Conv2d(inplanes*2, embed_dim, 1)
        self.fc3 = nn.Conv2d(inplanes*4, embed_dim, 1)
        self.fc4 = nn.Conv2d(inplanes*4, embed_dim, 1)

    def forward(self, x):
        c1 = self.stem(x)
        c2 = self.conv2(c1)
        c3 = self.conv3(c2)
        c4 = self.conv4(c3)
        bs = x.shape[0]
        c1 = self.fc1(c1)
        c2 = self.fc2(c2).view(bs, -1, c2.shape[-2]*c2.shape[-1]).transpose(1, 2)
        c3 = self.fc3(c3).view(bs, -1, c3.shape[-2]*c3.shape[-1]).transpose(1, 2)
        c4 = self.fc4(c4).view(bs, -1, c4.shape[-2]*c4.shape[-1]).transpose(1, 2)
        return c1, c2, c3, c4