import os,sys,torch
sys.path.insert(0,'/root/autodl-tmp/UavSemanticSegmentation/QuadHead')
import mmcv
mmcv.__version__='2.0.0'
from mmseg.utils import register_all_modules
register_all_modules()
import sf5_loveda_train
from mmengine import Config
from mmseg.models import build_segmentor
from mmengine.runner import load_checkpoint

src='pretrain/swin_base_patch4_window12_384_22k.pth'
dst='pretrain/swin_base_384_22k_backbone.pth'
config='/root/autodl-tmp/UavSemanticSegmentation/QuadHead/unb_loveda_config.py'

print('[1] Loading original checkpoint:',src)
ckpt=torch.load(src,map_location='cpu')
assert isinstance(ckpt,dict) and 'model' in ckpt,'Unexpected checkpoint format'
src_sd=ckpt['model']
print('Original keys:',len(src_sd))

new_sd={}
for k,v in src_sd.items():
    if k.startswith('head.'):
        continue
    nk=k
    nk=nk.replace('patch_embed.proj.','patch_embed.projection.')
    nk=nk.replace('layers.','stages.')
    nk=nk.replace('.attn.relative_position_bias_table','.attn.w_msa.relative_position_bias_table')
    nk=nk.replace('.attn.relative_position_index','.attn.w_msa.relative_position_index')
    nk=nk.replace('.attn.qkv.','.attn.w_msa.qkv.')
    nk=nk.replace('.attn.proj.','.attn.w_msa.proj.')
    nk=nk.replace('.mlp.fc1.','.ffn.layers.0.0.')
    nk=nk.replace('.mlp.fc2.','.ffn.layers.1.')
    if nk.startswith('norm.'):
        nk=nk.replace('norm.','norm3.',1)
    nk='backbone.'+nk
    new_sd[nk]=v

print('[2] Building target MMSeg model...')
cfg=Config.fromfile(config)
model=build_segmentor(cfg.model)
target_sd=model.state_dict()
target_backbone={k:v for k,v in target_sd.items() if k.startswith('backbone.')}

matched=[]
missing=[]
unexpected=[]
shape_mismatch=[]

for k,v in new_sd.items():
    if k not in target_backbone:
        unexpected.append(k)
    elif target_backbone[k].shape!=v.shape:
        shape_mismatch.append((k,tuple(v.shape),tuple(target_backbone[k].shape)))
    else:
        matched.append(k)

for k in target_backbone:
    if k not in new_sd:
        missing.append(k)

print('Target backbone keys:',len(target_backbone))
print('Converted keys:',len(new_sd))
print('Matched:',len(matched))
print('Missing:',len(missing))
print('Unexpected:',len(unexpected))
print('Shape mismatch:',len(shape_mismatch))

if shape_mismatch:
    print('\nShape mismatch:')
    for x in shape_mismatch[:20]:
        print(' ',x)

if unexpected:
    print('\nUnexpected:')
    for x in unexpected[:20]:
        print(' ',x)

if missing:
    print('\nMissing:')
    for x in missing[:20]:
        print(' ',x)

match_ratio=len(matched)/len(target_backbone)*100
print(f'\nBackbone match ratio: {match_ratio:.2f}%')

torch.save(new_sd,dst)
print('\n[3] Saved converted checkpoint:',dst)

print('\n[4] Loading converted checkpoint into model...')
result=load_checkpoint(model,dst,map_location='cpu',strict=False)

load_missing=result.get('missing_keys',[])
load_unexpected=result.get('unexpected_keys',[])

print('MMSeg load missing:',len(load_missing))
print('MMSeg load unexpected:',len(load_unexpected))

if load_missing:
    print('Load missing sample:',load_missing[:20])
if load_unexpected:
    print('Load unexpected sample:',load_unexpected[:20])

bad_shape=len(shape_mismatch)>0
if match_ratio>=99 and not bad_shape:
    print('\nSUCCESS: Swin-B checkpoint conversion and verification PASSED.')
else:
    print('\nWARNING: Verification did not reach expected matching level.')
