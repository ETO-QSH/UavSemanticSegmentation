# 1st: 训练 domain 头
# cmd: nohup python -u submit/Domain/domain_train.py --resume > submit/logs/domain_train.log 2>&1 &

# 2st: 预训练遥感 UNet
# cmd: nohup python -u submit/UNet/ddpm_pretrained_train.py --resume > submit/logs/ddpm_pretrained.log 2>&1 &

# 3st: 训练 DDPM-SegFormer 遥感分割
# cmd: nohup python -u submit/Loveda/ddpm_sf5_train.py --resume --amp > submit/logs/ddpm_sf5_train.log 2>&1 &

# 4st: 训练 SF5 / UNL 无人机分割
# cmd: nohup python -u submit/UVDD/unl_uvdd_train.py --resume --amp > submit/logs/unl_uvdd_train.log 2>&1 &

# 5st: 模型网络整合（单一nn.Model）
# cmd: python submit/dpsfup_extract.py

# 6st: 最终模型推理（单次forward）
# cmd: python submit/dpsfup_inference.py
