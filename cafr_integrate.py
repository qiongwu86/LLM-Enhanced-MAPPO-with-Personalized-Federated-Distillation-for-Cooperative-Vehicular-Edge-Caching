import sys
import os
import copy
import time
import numpy as np
import torch
from itertools import chain

cafr_path = os.path.join(os.path.dirname(__file__), 'CAFR')
sys.path.append(cafr_path)

try:
    from CAFR.cafr_cv2x import Environ
    from CAFR.cafr_dueling_ddqn import DuelingAgent, mini_batch_train
    from CAFR.cafr_environment import CacheEnv
    from model import AutoEncoder
    from local_update import Asy_LocalUpdate
    from select_vehicle import vehicle_p_v_mobility
    from data_set import convert
    from user_cluster_recommend import recommend
    from utils import count_top_items
except ImportError as e:
    print("Failed to import CAFR")
    raise e

def asy_average_weights(l, g, l_old, vehicle_all_num):
    l_w = l.state_dict()
    g_w = g.state_dict()
    l_old_w = l_old.state_dict()
    for key in g_w.keys():
        g_w[key] += 1 / vehicle_all_num * (l_w[key] - l_old_w[key])
    return g_w

def evaluate_cafr(args, data_set, users_group_train, users_group_test,
                  request_dataset, v2i_rate_epoch, vehicle_request_num,
                  veh_dis, veh_speed, all_pos_weight, device='cpu'):
    args.lr = 0.01
    args.local_ep = 10
    args.local_bs = 50
    args.decay = 0.95
    args.gamma = 0.5
    args.update_decay = 0.001
    args.clean_clients = True
    args.clean_dataset = True
    args.clean_user = True
    args.verbose = 1
    local_rsu_num = 1
    V2I_min = 100
    bandwidth = 540000
    bandwidth_mbs = 1000000

    env = Environ(args.clients_num, V2I_min, bandwidth, bandwidth_mbs)
    env.new_random_game(veh_dis, veh_speed)
    movie_max = int(max(data_set[:, 1]))
    global_model = AutoEncoder(movie_max, 100).to(device)
    global_model.train()
    vehicle_model_dict = [[copy.deepcopy(global_model)] for _ in range(args.clients_num)]
    w_all_epochs = {}

    idx = 0
    while idx < args.epochs:
        print(f'\n | CAFR Global Training Round : {idx + 1} |\n')
        local_lr = args.lr * max(1, np.log(max(1, idx)))
        v2i_rate, _ = env.Compute_Performance_Train_mobility(args.clients_num)
        veh_idx = idx % args.clients_num
        local_net = copy.deepcopy(vehicle_model_dict[veh_idx][-1]).to(device)

        v2i_rate_weight = v2i_rate / np.max(v2i_rate)

        if (1000 - veh_dis[veh_idx]) / veh_speed[veh_idx] > 2.5:
            epoch_start_time = time.time()
            local_model = Asy_LocalUpdate(args=args, dataset=data_set,
                                          idxs=users_group_train[veh_idx])
            w, loss, trained_model = local_model.update_weights(
                model=local_net, client_idx=veh_idx + 1, global_round=idx + 1,
                local_learning_rate=local_lr)

            v_w = trained_model.state_dict()

            pos_w = float(np.mean(all_pos_weight[veh_idx]))
            rate_w = float(np.mean(v2i_rate_weight[veh_idx]))

            multiplier = 0.5 * pos_w + 0.5 * rate_w

            for key in v_w.keys():
                v_w[key] = v_w[key] * multiplier

            trained_model.load_state_dict(v_w)

            vehicle_model_dict[veh_idx].append(copy.deepcopy(trained_model))

            global_w = asy_average_weights(
                l=vehicle_model_dict[veh_idx][-1],
                g=global_model,
                l_old=vehicle_model_dict[veh_idx][-2],
                vehicle_all_num=args.clients_num
            )
            global_model.load_state_dict(global_w)
            w_all_epochs[idx] = global_w['linear1.weight'].tolist()

            epoch_time = time.time() - epoch_start_time

            veh_dis, veh_speed, all_pos_weight = vehicle_p_v_mobility(
                veh_dis, epoch_time, args.clients_num, idx, args.clients_num)

            env.renew_channel(args.clients_num, veh_dis, veh_speed)
            env.renew_channels_fastfading()

        idx += 1
        if idx >= args.epochs:
            break

    cache_size = [50, 100, 150, 200, 250, 300, 350, 400]
    final_hit_rates = []
    last_weights = w_all_epochs[args.epochs - 1]

    for c_s in cache_size:
        recommend_movies_c500 = []
        for j in range(args.clients_num):
            test_dataset_j = data_set[users_group_test[j]]
            user_movie_j = convert(test_dataset_j, movie_max)
            recommend_list = recommend(user_movie_j, test_dataset_j, last_weights)
            recommend_list500 = count_top_items(int(2.5 * c_s), recommend_list)
            recommend_movies_c500.append(list(recommend_list500))
        candidate_pool = count_top_items(int(2.5 * c_s), recommend_movies_c500)

        env_rl = CacheEnv(candidate_pool, c_s)
        agent = DuelingAgent(env_rl, c_s)

        episode_rewards, cache_efficiency, _ = mini_batch_train(
            env_rl, agent, max_episodes=30, max_steps=200, batch_size=32,
            request_dataset=request_dataset, v2i_rate=v2i_rate,
            v2i_rate_mbs=None, vehicle_epoch=list(range(args.clients_num)),
            vehicle_request_num=vehicle_request_num
        )
        final_hit_rates.append(cache_efficiency[-1] * 100)

    return final_hit_rates