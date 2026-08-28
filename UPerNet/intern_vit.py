import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from mmengine.model import BaseModule
from mmseg.registry import MODELS
from timm.layers import DropPath, trunc_normal_
from einops import rearrange

try:
    from .flash_attention import FlashAttention
    has_flash_attn = True
except Exception:
    has_flash_attn = False


class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format='channels_first'):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == 'channels_last':
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        x_dtype = x.dtype
        x = x.float()
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None].float() * x + self.bias[:, None, None].float()
        return x.to(x_dtype)


class InternRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


class InternAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=True, attn_drop=0., proj_drop=0.,
                 use_flash_attn=False, qk_normalization=False, norm_layer=nn.LayerNorm):
        super().__init__()
        self.num_heads = num_heads
        self.embed_dim = dim
        self.use_flash_attn = use_flash_attn and has_flash_attn
        self.qk_normalization = qk_normalization
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

        if qk_normalization:
            self.q_norm = InternRMSNorm(dim)
            self.k_norm = InternRMSNorm(dim)

        if self.use_flash_attn:
            self.inner_attn = FlashAttention(attention_dropout=attn_drop)

    def _naive_attn(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        if self.qk_normalization:
            q = self.q_norm(q.transpose(1, 2).flatten(-2)).view(B, N, self.num_heads, -1).transpose(1, 2)
            k = self.k_norm(k.transpose(1, 2).flatten(-2)).view(B, N, self.num_heads, -1).transpose(1, 2)

        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = self.attn_drop(attn.softmax(dim=-1))
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))

    def _flash_attn(self, x):
        qkv = rearrange(self.qkv(x), 'b s (three h d) -> b s three h d',
                        three=3, h=self.num_heads)
        context, _ = self.inner_attn(qkv, causal=False)
        return self.proj_drop(self.proj(rearrange(context, 'b s h d -> b s (h d)')))

    def forward(self, x, H=None, W=None):
        return self._flash_attn(x) if self.use_flash_attn else self._naive_attn(x)


class InternMlp(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, intermediate_size)
        self.fc2 = nn.Linear(intermediate_size, hidden_size)
        self.act = nn.GELU()

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class InternVisionEncoderLayer(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=True, drop=0.,
                 attn_drop=0., init_values=0.1, drop_path=0.,
                 norm_layer=nn.LayerNorm, use_flash_attn=False,
                 with_cp=False, qk_normalization=False):
        super().__init__()
        self.with_cp = with_cp
        self.attn = InternAttention(
            dim, num_heads, qkv_bias, attn_drop, drop,
            use_flash_attn, qk_normalization, norm_layer)
        self.mlp = InternMlp(dim, int(dim * mlp_ratio))
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        self.ls1 = nn.Parameter(init_values * torch.ones(dim))
        self.ls2 = nn.Parameter(init_values * torch.ones(dim))
        self.drop_path1 = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x, H=None, W=None):
        def inner(x):
            x = x + self.drop_path1(self.attn(self.norm1(x), H, W) * self.ls1)
            x = x + self.drop_path2(self.mlp(self.norm2(x)) * self.ls2)
            return x

        if self.with_cp and x.requires_grad:
            return checkpoint.checkpoint(inner, x, use_reentrant=False)
        return inner(x)


class InternVisionEmbeddings(nn.Module):
    def __init__(self, img_size=448, patch_size=16, in_chans=3, embed_dim=1024):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.patch_embedding = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        n = (img_size // patch_size) ** 2
        self.position_embedding = nn.Parameter(torch.randn(1, n + 1, embed_dim))
        self.class_embedding = nn.Parameter(torch.zeros(1, 1, embed_dim))

    def _get_pos_embed(self, pos_embed, H, W):
        h0 = self.img_size // self.patch_size
        w0 = self.img_size // self.patch_size
        pos_embed = pos_embed.reshape(1, h0, w0, -1).permute(0, 3, 1, 2)
        pos_embed = F.interpolate(
            pos_embed.float(), size=(H, W),
            mode='bicubic', align_corners=False)
        return pos_embed.flatten(2).transpose(1, 2).to(self.position_embedding.dtype)

    def forward_adapter(self, x):
        x = self.patch_embedding(x)
        _, _, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = x + self._get_pos_embed(self.position_embedding[:, 1:], H, W)
        return x, H, W, x.shape[0], x.shape[1], x.shape[2]


@MODELS.register_module()
class InternViT(BaseModule):
    def __init__(self, in_chans=3, patch_size=16, img_size=448,
                 pretrain_size=448, qkv_bias=True, drop_path_rate=0.1,
                 embed_dim=1024, num_heads=16, mlp_ratio=4.,
                 init_values=0.1, qk_normalization=False, depth=24,
                 use_flash_attn=False, with_cp=True,
                 out_indices=(7, 11, 15, 23), freeze_vit=False,
                 pretrained=None, pretrained_type='ViT', **kwargs):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_features = embed_dim
        self.img_size = img_size
        self.patch_size = patch_size
        self.pretrain_size = pretrain_size
        self.out_indices = tuple(out_indices)
        self.drop_path_rate = drop_path_rate
        self.with_cp = with_cp
        self.freeze_vit = freeze_vit

        self.embeddings = InternVisionEmbeddings(
            img_size, patch_size, in_chans, embed_dim)

        dpr = torch.linspace(0, drop_path_rate, depth).tolist()
        self.layers = nn.ModuleList([
            InternVisionEncoderLayer(
                embed_dim, num_heads, mlp_ratio, qkv_bias,
                init_values=init_values, drop_path=dpr[i],
                use_flash_attn=use_flash_attn,
                with_cp=with_cp,
                qk_normalization=qk_normalization)
            for i in range(depth)
        ])

        self.init_weights(pretrained, pretrained_type)

        if freeze_vit:
            self._freeze_params()

    @property
    def dtype(self):
        return self.embeddings.patch_embedding.weight.dtype

    def _freeze_params(self):
        for p in self.embeddings.parameters():
            p.requires_grad = False
        for p in self.layers.parameters():
            p.requires_grad = False

    def init_weights(self, pretrained=None, pretrained_type='ViT'):
        if not pretrained:
            return

        print(f'Loading pretrained weights: {pretrained}')

        from safetensors.torch import load_file
        sd = load_file(pretrained)

        new_sd = {}
        for k, v in sd.items():
            k2 = k
            for prefix in ('vision_model.', 'encoder.'):
                if k2.startswith(prefix):
                    k2 = k2[len(prefix):]
            k2 = k2.replace('embedding.proj.', 'embeddings.patch_embedding.')
            k2 = k2.replace('embeddings.position_embedding', 'embeddings.position_embedding')
            new_sd[k2] = v

        if 'embeddings.position_embedding' in new_sd:
            p = new_sd['embeddings.position_embedding']
            target_n = self.embeddings.position_embedding.shape[1]
            if p.shape[1] != target_n:
                cls = p[:, :1]
                pos = p[:, 1:]
                old_hw = int(math.sqrt(pos.shape[1]))
                new_hw = int(math.sqrt(target_n - 1))
                pos = pos.reshape(1, old_hw, old_hw, -1).permute(0, 3, 1, 2)
                pos = F.interpolate(pos.float(), size=(new_hw, new_hw),
                                     mode='bicubic', align_corners=False)
                pos = pos.flatten(2).transpose(1, 2).to(p.dtype)
                new_sd['embeddings.position_embedding'] = torch.cat([cls, pos], 1)

        if 'embeddings.patch_embedding.weight' in new_sd:
            w = new_sd['embeddings.patch_embedding.weight']
            if w.shape[-1] != self.patch_size:
                new_sd['embeddings.patch_embedding.weight'] = F.interpolate(
                    w.float(), size=(self.patch_size, self.patch_size),
                    mode='bicubic', align_corners=False).to(w.dtype)

        msg = self.load_state_dict(new_sd, strict=False)
        print(f'Pretrained loaded: missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)}')

    def forward(self, x):
        B, _, H, W = x.shape
        Hp, Wp = H // self.patch_size, W // self.patch_size
        x, _, _, _, _, _ = self.embeddings.forward_adapter(x)
        features = []

        for i, blk in enumerate(self.layers):
            x = blk(x, Hp, Wp)
            if i in self.out_indices:
                feat = x.reshape(B, Hp, Wp, -1).permute(0, 3, 1, 2).contiguous()
                features.append(feat)

        return tuple(features)