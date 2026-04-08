# -*- coding: utf-8 -*-
# Author: Jacky
# Creation Date: 2021/3/26
import argparse
def args_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=30, help="Global training epochs")
    parser.add_argument('--clients_num', type=int, default=15, help="Number of vehicles (K)")
    parser.add_argument('--density', type=int, default=None,
                        help='Vehicle density (vehicles/km). If set, overrides clients_num.')
    parser.add_argument('--vehicle_density', type=list, default=[10,20,30,40], help="Vehicle density (vehicles/km)")
    parser.add_argument('--cachesize', type=list, default=[50, 100, 150, 200, 250, 300, 350, 400], help="Cache size")
    parser.add_argument('--local_ep', type=int, default=5, help="Local training epochs E")
    parser.add_argument('--local_bs', type=int, default=64, help="Local batch size B")
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--momentum', type=float, default=0.5, help='Momentum for SGD')
    parser.add_argument('--decay', type=float, default=0.95, help='Decay factor for asynchronous update')
    parser.add_argument('--gamma', type=float, default=0.95, help='Discount factor for DRL')
    parser.add_argument('--update_decay', type=float, default=0.001, help='Decay factor for asynchronous update')
    parser.add_argument('--T', type=float, default=2.0, help='Distillation temperature coefficient')
    # Model Parameters
    parser.add_argument('--model', type=str, default='AutoEncoder', help='Base model')
    # Workspace Parameters
    parser.add_argument('--clean_dataset', type=bool, default=True, help="Clean dataset cache")
    parser.add_argument('--clean_user', type=bool, default=True, help="Clean user information cache")
    parser.add_argument('--clean_clients', type=bool, default=True, help="Clean client cache")
    parser.add_argument('--clean_clients_density', type=bool, default=True, help="Clean density-related cache")
    # Dataset
    parser.add_argument('--dataset', type=str, default='ml-1m', help="Dataset: ml-1m / ml-100k")
    # Other Parameters
    parser.add_argument('--gpu', default=None, help="GPU ID, use CPU if set to None")
    parser.add_argument('--optimizer', type=str, default='adam', help="Optimizer")
    parser.add_argument('--verbose', type=int, default=0, help='Log printing level, 0=minimal printing')
    parser.add_argument('--seed', type=int, default=1, help='Random seed')
    # Number of RSUs
    parser.add_argument('--rsu_num', type=int, default=2, help="Number of RSUs:1/2/3/4")
    # FLDP Parameters
    parser.add_argument('--in_out_dim', type=int, default=16, help='Latent dimension for FLDP')
    parser.add_argument('--num_step', type=int, default=50, help='Number of diffusion steps')
    parser.add_argument('--AE_local_ep', type=int, default=15, help='Local epochs for AE training')
    parser.add_argument('--pre_ae_ep', type=int, default=30, help='Pre-training epochs for AE')
    parser.add_argument('--AE_lr', type=float, default=0.02, help='Learning rate for AE')
    parser.add_argument('--dm_lr_ep', type=int, default=30, help='Local epochs for DDPM')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')

    args = parser.parse_args()
    return args