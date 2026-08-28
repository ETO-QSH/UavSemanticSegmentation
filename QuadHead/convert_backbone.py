import torch

src='pretrain/swin_base_patch4_window7_384_22k.pth'
dst='pretrain/swin_base_384_22k_backbone.pth'

ckpt=torch.load(src,map_location='cpu')

assert isinstance(ckpt,dict) and 'model' in ckpt
state_dict=ckpt['model']

print('Original wrapper keys:', list(ckpt.keys()))
print('Inner model keys:', len(state_dict))
print('First 10 keys:')
for k in list(state_dict.keys())[:10]:
    print(' ',k,tuple(state_dict[k].shape))

torch.save(state_dict,dst)

print('\nSaved:',dst)
print('Saved keys:',len(state_dict))
