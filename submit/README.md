# 1st: 训练 domain 头
# cmd: nohup python -u submit/Domain/domain_train.py --resume > submit/logs/domain_train.log 2>&1 &

# 2st: 预训练训练遥感 UNet
# cmd: nohup python -u submit/UNet/ddpm_pretrained_train.py --resume > submit/logs/ddpm_pretrained_train.log 2>&1 &

# 3st: 训练 DDPM-SegFormer 遥感分割
# cmd: nohup python -u submit/Loveda/ddpm_sf5_train.py --resume > submit/logs/ddpm_sf5_train.log 2>&1 &

# 4st: 后训练 xgboost 遥感召回
# cmd: python submit/Rerank/build_xgb_samples_loveda.py
# cmd: nohup python -u submit/Rerank/rerank_xgboost_loveda.py > submit/logs/rerank_xgboost_loveda.log 2>&1 &

# 5st: 训练 SF5 / UNL 无人机分割
# cmd: nohup python -u submit/UVdd/sf5_uvdd_train.py --resume > submit/logs/sf5_uvdd_train.log 2>&1 &

# 6st: 后训练 xgboost 无人机召回
# cmd: python submit/Rerank/build_xgb_samples_uvdd.py
# cmd: nohup python -u submit/Rerank/rerank_xgboost_uvdd.py > submit/logs/rerank_xgboost_uvdd.log 2>&1 &

# 7st: 模型结构压层（单一nn.Model）
# cmd: python submit/extract_dpsf_net.py

# 8st: 最终模型推理（单次forward）
# cmd: 
