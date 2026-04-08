import sys
import os
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import numpy as np
import torch
from torch.utils.data import DataLoader
from options import args_parser
from FLDP.fldp_dataset_processing import cache_efficiency, idx_train3, data_pros
from FLDP.model_ddpm import LightweightUNet1D, GaussianMultinomialDiffusion
from FLDP.model_ae import AutoEncoder, train_autoencoder1
from FLDP.train_fed import train_hfl

from data_set import convert

def evaluate_fldp(args, sample, users_group_train, users_group_test, users_group_pre, user_request_num, v2i_rate):
    args.AE_lr = 0.02
    args.pre_ae_ep = 30
    args.dm_lr_ep = 30
    args.batch_size = 64
    args.lr = 0.0006
    args.in_out_dim = 16
    args.num_step = 50
    args.AE_local_ep = 15
    in_out_dim = 16
    client_num = args.clients_num
    num_step = 50
    device = torch.device('cuda' if args.gpu else 'cpu')

    train_pre = [x for sublist in users_group_pre.values() for x in sublist]
    pre_train = convert(sample[train_pre], int(max(sample[:, 1])))
    pre_train_data = torch.Tensor(pre_train).float()
    ae_dataloader = DataLoader(pre_train_data[:, 1:-3], batch_size=64, shuffle=True)

    gl_ae = AutoEncoder(input_dim=3952, hidden_dim=100, latent_dim=in_out_dim)
    gl_ae = train_autoencoder1(gl_ae, args, ae_dataloader, device=device)

    model = LightweightUNet1D()
    gl_dm = GaussianMultinomialDiffusion(num_numerical_features=in_out_dim, denoise_fn=model,
                                         num_timesteps=num_step, device=device)

    train_idx1 = idx_train3(user_request_num)
    Train_data1 = data_pros(users_group_train, sample, client_num)

    for epoch in range(args.epochs):
        print(f'FLDP Training Round {epoch+1}')
        gl_ae_w, gl_dm_w, _ = train_hfl(args, train_idx1, Train_data1, gl_dm, gl_ae)
        gl_ae.load_state_dict(gl_ae_w)
        gl_dm.load_state_dict(gl_dm_w)

    generated_data = gl_dm.sample(num_samples=1000)
    gl_ae.eval()
    with torch.no_grad():
        generated_original = gl_ae.decoder(generated_data)
    generated_ratings = torch.sum(generated_original, dim=0)
    test_idx = [idx for sublist in users_group_test.values() for idx in sublist]
    _, _, CACHE_HIT_RATIO_all = cache_efficiency(generated_ratings, test_idx, sample)
    return CACHE_HIT_RATIO_all