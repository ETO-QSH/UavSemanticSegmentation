import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmseg.registry import MODELS
from timm.layers import trunc_normal_
from intern_vit import InternViT
from adapter_modules import InteractionBlock, SpatialPriorModule, deform_inputs, LayerNorm


@MODELS.register_module()
class InternViTAdapter(InternViT):
    def __init__(self, pretrain_size=448, num_heads=16, conv_inplane=64,
                 n_points=4, deform_num_heads=16, init_values=0.,
                 interaction_indexes=((0,7),(8,11),(12,15),(16,23)),
                 with_cffn=True, cffn_ratio=.25, deform_ratio=.5,
                 add_vit_feature=True, use_extra_extractor=True,
                 with_cp=True, out_indices=(0,1,2,3), use_final_norm=True,
                 only_feat_out=True, **kwargs):

        super().__init__(
            pretrain_size=pretrain_size,
            num_heads=num_heads,
            with_cp=with_cp,
            out_indices=(7,11,15,23),
            **kwargs)

        self.pretrain_size = pretrain_size
        self.num_layers = len(self.layers)
        self.interaction_indexes = [tuple(x) for x in interaction_indexes]
        self.add_vit_feature = add_vit_feature
        self.out_indices = tuple(out_indices)
        self.use_final_norm = use_final_norm
        self.only_feat_out = only_feat_out
        self.drop_path_rate = kwargs.get('drop_path_rate', 0.1)

        self.level_embed = nn.Parameter(torch.zeros(3, self.embed_dim))
        self.spm = SpatialPriorModule(
            inplanes=conv_inplane,
            embed_dim=self.embed_dim,
            with_cp=with_cp)

        self.interactions = nn.ModuleList([
            InteractionBlock(
                dim=self.embed_dim,
                num_heads=deform_num_heads,
                n_points=n_points,
                cffn_ratio=cffn_ratio,
                drop_path=self.drop_path_rate,
                init_values=init_values,
                with_cp=with_cp,
                extra_extractor=(use_extra_extractor and i == len(self.interaction_indexes)-1))
            for i in range(len(self.interaction_indexes))
        ])

        self.up = nn.ConvTranspose2d(self.embed_dim, self.embed_dim, 2, 2)
        if use_final_norm:
            self.norm1 = LayerNorm(self.embed_dim)
            self.norm2 = LayerNorm(self.embed_dim)
            self.norm3 = LayerNorm(self.embed_dim)
            self.norm4 = LayerNorm(self.embed_dim)

        self._init_adapter_weights()
        nn.init.normal_(self.level_embed)

    def _init_adapter_weights(self):
        for m in [self.spm, self.interactions, self.up]:
            for module in m.modules():
                if isinstance(module, nn.Linear):
                    trunc_normal_(module.weight, std=.02)
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
                elif isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                    nn.init.kaiming_normal_(module.weight, mode='fan_out')
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
                elif isinstance(module, (nn.LayerNorm, LayerNorm)):
                    nn.init.constant_(module.bias, 0)
                    nn.init.constant_(module.weight, 1)

    def _add_level_embed(self, c2, c3, c4):
        return c2 + self.level_embed[0], c3 + self.level_embed[1], c4 + self.level_embed[2]

    def forward(self, x):
        deform_inputs1, deform_inputs2 = deform_inputs(x)
        x = x.to(self.dtype)

        c1, c2, c3, c4 = self.spm(x)
        c2, c3, c4 = self._add_level_embed(c2, c3, c4)
        c = torch.cat([c2, c3, c4], dim=1)

        x, H, W, bs, _, dim = self.embeddings.forward_adapter(x)

        for i, interaction in enumerate(self.interactions):
            s, e = self.interaction_indexes[i]
            x, c = interaction(
                x, c,
                self.layers[s:e+1],
                deform_inputs1, deform_inputs2,
                H, W)

        n2, n3, n4 = c2.shape[1], c3.shape[1], c4.shape[1]
        c2 = c[:, :n2]
        c3 = c[:, n2:n2+n3]
        c4 = c[:, n2+n3:]

        c2 = c2.transpose(1,2).reshape(bs, dim, H*2, W*2)
        c3 = c3.transpose(1,2).reshape(bs, dim, H, W)
        c4 = c4.transpose(1,2).reshape(bs, dim, H//2, W//2)

        c1 = self.up(c2)

        if self.add_vit_feature:
            x3 = x.transpose(1,2).reshape(bs, dim, H, W)
            c1 = c1 + F.interpolate(x3, size=c1.shape[-2:], mode='bilinear', align_corners=False)
            c2 = c2 + F.interpolate(x3, size=c2.shape[-2:], mode='bilinear', align_corners=False)
            c3 = c3 + x3
            c4 = c4 + F.interpolate(x3, size=c4.shape[-2:], mode='bilinear', align_corners=False)

        if self.use_final_norm:
            outs = [
                self.norm1(c1.float()).contiguous(),
                self.norm2(c2.float()).contiguous(),
                self.norm3(c3.float()).contiguous(),
                self.norm4(c4.float()).contiguous()]
        else:
            outs = [c1.float(), c2.float(), c3.float(), c4.float()]

        return outs