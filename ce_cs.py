import copy
import time
import numpy as np
import torch
from itertools import chain
from options import args_parser
from dataset_processing import sampling_mobility
from user_cluster_recommend import recommend, Oracle_recommend
from user_cluster_recommend import Greedy_recommend
from local_update import KL_loss, Asy_LocalUpdate, cache_hit_ratio_compare
from model import AutoEncoder
from utils import exp_details, count_top_items
from Thompson_Sampling import thompson_sampling
from data_set import convert
from select_vehicle import select_vehicle_mobility, vehicle_p_v_mobility
from cv2x import V2Ichannels, Environ
from environment import CacheEnv
from agentic_system import AgenticSystem, agentic_train_loop
import sys
import random

if __name__ == '__main__':

    args = args_parser()

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    sys.path.append('./FLDP')
    from fldp_integrate import evaluate_fldp
    sys.path.append('./CAFR')
    from cafr_integrate import evaluate_cafr

    v2i_rate_all = []
    v2i_rate_mbs_all = []
    idx = 0
    start_time = time.time()
    exp_details(args)
    if args.gpu: torch.cuda.set_device(args.gpu)
    device = 'cuda' if args.gpu else 'cpu'

    sample, users_group_train, users_group_test, request_content, vehicle_request_num = sampling_mobility(args,
                                                                                                          args.clients_num)
    data_set = np.array(sample)

    test_dataset_idxs = list(chain.from_iterable([users_group_test[i] for i in range(args.clients_num)]))
    test_dataset = data_set[test_dataset_idxs]

    request_dataset = [data_set[list(chain.from_iterable([request_content[i]]))] for i in range(args.epochs)]
    all_pos_weight, veh_speed, veh_dis = select_vehicle_mobility(args.clients_num)

    V2I_min = 100
    bandwidth = int(540000)
    bandwidth_mbs = int(1000000)

    env = Environ(args.clients_num, V2I_min, bandwidth, bandwidth_mbs)
    env.new_random_game(veh_dis, veh_speed)

    global_model = AutoEncoder(int(max(data_set[:, 1])), 100).to(device)
    global_model.train()

    vehicle_model_dict = [[copy.deepcopy(global_model)] for _ in range(args.clients_num)]
    loss_model_dict = [[] for _ in range(args.clients_num)]
    reconstructed_data_dict = [[] for _ in range(args.clients_num)]

    w_all_epochs = dict([(k, []) for k in range(args.epochs)])
    each_epoch_time = [0]
    v2i_rate_epoch = dict([(k, []) for k in range(args.epochs)])
    v2i_rate_mbs_epoch = dict([(k, []) for k in range(args.epochs)])

    while idx < args.epochs:
        print(f'\n | Global Training Round : {idx + 1} |\n')
        global_model.train()
        local_lr = args.lr * max(1, np.log(max(1, idx)))
        v2i_rate, v2i_rate_mbs = env.Compute_Performance_Train_mobility(args.clients_num)

        v2i_rate_mbs_all.append(v2i_rate_mbs)
        v2i_rate_all.append(v2i_rate)
        v2i_rate_epoch[idx] = v2i_rate
        v2i_rate_mbs_epoch[idx] = v2i_rate_mbs

        epoch_start_time = time.time()
        reconstructed_data_all = []

        for veh_idx in range(args.clients_num):
            local_net = copy.deepcopy(vehicle_model_dict[veh_idx][-1]).to(device)
            if (1000 - veh_dis[veh_idx]) / veh_speed[veh_idx] > 2.5:
                local_model = Asy_LocalUpdate(args=args, dataset=data_set, idxs=users_group_train[veh_idx])
                w, loss, trained_model = local_model.update_weights(model=local_net, client_idx=veh_idx + 1,
                                                                    global_round=idx + 1, local_learning_rate=local_lr)

                vehicle_model_dict[veh_idx].append(copy.deepcopy(trained_model))
                loss_model_dict[veh_idx].append(loss)
                print(f"  vehicle {veh_idx + 1}/{args.clients_num} update completed | Loss: {loss:.4f}")

                sample_1000_idxs = np.random.choice(users_group_train[veh_idx], size=1000, replace=True)
                raw_1000_data = data_set[sample_1000_idxs]
                model_input_1000 = convert(raw_1000_data, max(sample['movie_id'])).astype(np.float32)
                model_input_tensor = torch.tensor(model_input_1000, dtype=torch.float32).to(device)[:, 1:-3]

                trained_model.eval()
                with torch.no_grad():
                    reconstructed_1000_data = trained_model(model_input_tensor).mean(dim=0)
                reconstructed_data_dict[veh_idx].append(reconstructed_1000_data)
                reconstructed_data_all.append(reconstructed_1000_data)

        for veh_idx in range(args.clients_num):
            if len(loss_model_dict[veh_idx]) == 0: continue
            local_model_opt = copy.deepcopy(vehicle_model_dict[veh_idx][-1])
            local_model_opt.train()
            optimizer = torch.optim.Adam(local_model_opt.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-08,
                                         weight_decay=1e-4)

            local_loss = torch.tensor(loss_model_dict[veh_idx][-1], dtype=torch.float32, requires_grad=True).to(device)
            reconstructed_data_all_grad = [t.requires_grad_(True) for t in reconstructed_data_all]
            reconstructed_all_stacked = torch.stack(reconstructed_data_all_grad).sum(dim=0) / len(
                reconstructed_data_all_grad)

            logits = reconstructed_data_dict[veh_idx][-1].requires_grad_(True)
            loss_kd = KL_loss(logits, reconstructed_all_stacked / args.T)

            loss_all = local_loss + loss_kd
            local_model_opt.zero_grad()
            loss_all.backward()
            optimizer.step()

            vehicle_model_dict[veh_idx].append(copy.deepcopy(local_model_opt))
            w_all_epochs[idx] = local_model_opt.state_dict()['linear1.weight'].tolist()

            epoch_time = (time.time() - epoch_start_time) / args.clients_num
            each_epoch_time.append(epoch_time)

        if idx == args.epochs - 1:
            cache_size = args.cachesize


            def calc_delay_multiple_rsu(eff_list):
                content_size = 3500000
                R_rsu = 10000000000
                total_delay_ms = 0
                total_requests = 0
                for veh_idx in range(args.clients_num):
                    req_num = vehicle_request_num[idx][veh_idx]
                    total_requests += req_num
                    vr = v2i_rate_epoch[idx][veh_idx] * 30

                    delay_vehicle = 0
                    cum_eff = 0
                    for k, eff_k in enumerate(eff_list):
                        layer_eff = eff_k
                        layer_reqs = (layer_eff / 100) * req_num
                        per_req_delay = content_size / vr + k * (content_size / R_rsu)
                        delay_vehicle += layer_reqs * per_req_delay * 1000
                        cum_eff += layer_eff

                    miss_eff = max(0, 100 - cum_eff)
                    miss_reqs = (miss_eff / 100) * req_num
                    miss_per_req_delay = content_size / (vr / 2)
                    delay_vehicle += miss_reqs * miss_per_req_delay * 1000

                    total_delay_ms += delay_vehicle

                return total_delay_ms / total_requests


            np_state = np.random.get_state()
            py_state = random.getstate()
            if torch.cuda.is_available():
                torch_state = torch.cuda.get_rng_state()
            else:
                torch_state = torch.get_rng_state()

            # FLDP
            users_group_train_fldp = {}
            users_group_pre_fldp = {}
            for i in range(args.clients_num):
                train_indices = users_group_train[i]
                num_pre = int(0.2 * len(train_indices))
                pre_indices = np.random.choice(train_indices, num_pre, replace=False).tolist()
                train_fldp = [idx for idx in train_indices if idx not in pre_indices]
                users_group_pre_fldp[i] = sorted(pre_indices)
                users_group_train_fldp[i] = sorted(train_fldp)

            print("Starting FLDP evaluation...")
            original_rsu_num = args.rsu_num
            fldp_hits = evaluate_fldp(
                args,
                data_set,
                users_group_train_fldp,
                users_group_test,
                users_group_pre_fldp,
                vehicle_request_num[idx],
                v2i_rate_epoch[idx]
            )
            args.rsu_num = original_rsu_num
            fldp_eff_list = fldp_hits[:len(cache_size)]
            print(f"FLDP hit rates: {fldp_eff_list}")

            # CAFR
            print("Starting CAFR evaluation...")
            veh_dis_cafr = copy.deepcopy(veh_dis)
            veh_speed_cafr = copy.deepcopy(veh_speed)
            original_rsu_num = args.rsu_num
            cafr_hits = evaluate_cafr(
                args=args,
                data_set=data_set,
                users_group_train=users_group_train,
                users_group_test=users_group_test,
                request_dataset=request_dataset[idx],
                v2i_rate_epoch=v2i_rate_epoch[idx],
                vehicle_request_num=vehicle_request_num[idx],
                veh_dis=veh_dis_cafr,
                veh_speed=veh_speed_cafr,
                all_pos_weight=all_pos_weight,
                device=device
            )
            args.rsu_num = original_rsu_num
            cafr_eff_list = cafr_hits[:len(cache_size)]
            print(f"CAFR hit rates: {cafr_eff_list}")
            print(f"CAFR request delay = {[calc_delay_multiple_rsu([cafr_eff]) for cafr_eff in cafr_eff_list]}")

            np.random.set_state(np_state)
            random.setstate(py_state)
            if torch.cuda.is_available():
                torch.cuda.set_rng_state(torch_state)
            else:
                torch.set_rng_state(torch_state)

            movie_id_max = int(max(data_set[:, 1]))
            cache_sizes = args.cachesize
            candidate_pools = []
            base_random_eff_list = []
            base_greedy_eff_list = []
            base_ts_eff_list = []

            for c_s in cache_sizes:
                recommend_movies_c500 = []
                for j in range(args.clients_num):
                    test_dataset_j = data_set[users_group_test[j]]
                    user_movie_j = convert(test_dataset_j, movie_id_max)
                    recommend_list = recommend(user_movie_j, test_dataset_j, w_all_epochs[idx],
                                               top_k_per_user=int(2 * c_s))
                    recommend_movies_c500.append(list(count_top_items(int(5 * c_s), recommend_list)))

                all_recommended = set()
                for sublist in recommend_movies_c500:
                    all_recommended.update(sublist)
                print(f"c_s={c_s}: Total unique movies in recommend_movies_c500 = {len(all_recommended)}")

                candidate_pool = count_top_items(int(15 * c_s), recommend_movies_c500)
                candidate_pools.append(candidate_pool)
                print(f"c_s={c_s}: candidate_pool size = {len(candidate_pool)}")

                # Random
                random_movies = list(np.random.choice(range(1, movie_id_max + 1), c_s, replace=False))
                r_eff = cache_hit_ratio_compare(request_dataset[idx], random_movies)
                base_random_eff_list.append(r_eff)

                # Greedy
                historical_requests = np.concatenate(request_dataset[:idx]) if idx > 0 else np.array([])
                final_greedy_movies = Greedy_recommend(historical_requests, c_s, 0.1, movie_id_max)
                g_eff = cache_hit_ratio_compare(request_dataset[idx], final_greedy_movies)
                base_greedy_eff_list.append(g_eff)

                # Thompson Sampling
                historical_requests = np.concatenate(request_dataset[:idx]) if idx > 0 else np.array([])
                ts_movies = thompson_sampling(args, data_set, historical_requests, c_s)
                ts_eff = cache_hit_ratio_compare(request_dataset[idx], ts_movies)
                base_ts_eff_list.append(ts_eff)

            rsu_nums_to_test = [1, 2, 3, 4]
            our_results = {}
            original_rsu_num = args.rsu_num

            for current_rsu_num in rsu_nums_to_test:
                print(f"\n{'=' * 50}\nEvaluating RSU count = {current_rsu_num}\n{'=' * 50}")
                args.rsu_num = current_rsu_num
                our_eff_list = []
                our_del_list = []

                for i, c_s in enumerate(cache_sizes):
                    candidate_pool = candidate_pools[i]
                    env_rl = CacheEnv(candidate_pool, c_s, rsu_num=current_rsu_num)
                    fd_weights = np.array(w_all_epochs[idx])

                    agentic_rsu = AgenticSystem(rsu_num=current_rsu_num, embed_dim=128)

                    movies_list = agentic_train_loop(
                        env_rl, agentic_rsu, max_episodes=30, max_steps=200,
                        request_dataset=request_dataset[idx], v2i_rate=v2i_rate_epoch[idx],
                        v2i_rate_mbs=v2i_rate_mbs_epoch[idx], vehicle_ids=list(range(args.clients_num)),
                        vehicle_request_num=vehicle_request_num[idx],
                        veh_dis=veh_dis, veh_speed=veh_speed,
                        fd_weights=fd_weights, rsu_num=current_rsu_num
                    )

                    req_items = request_dataset[idx][:, 1]
                    total_req = len(req_items)
                    hits = [0] * current_rsu_num
                    for item in req_items:
                        for k in range(current_rsu_num):
                            if item in movies_list[k]:
                                hits[k] += 1
                                break
                    eff_list = [hits[k] / total_req * 100 for k in range(current_rsu_num)]
                    total_eff = sum(eff_list)
                    our_eff_list.append(total_eff)
                    our_del_list.append(calc_delay_multiple_rsu(eff_list))

                    print(
                        f"c_s={c_s}: eff_list = {eff_list}, total_eff = {total_eff:.2f}%, delay = {our_del_list[-1]:.2f} ms")

                our_results[current_rsu_num] = (our_eff_list, our_del_list)
                args.rsu_num = original_rsu_num

            # 输出结果
            print('FINAL RESULTS')
            for rsu_num in rsu_nums_to_test:
                eff, delay = our_results[rsu_num]
                print(f"\n- RSU count = {rsu_num} -")
                print(f"our cache efficiency = {eff}")
                print(f"our request delay (ms) = {delay}")

            print("\n- Baseline Hit Rates -")
            print(f"Greedy_cache_efficiency = {base_greedy_eff_list}")
            print(f"TS_cache_efficiency = {base_ts_eff_list}")
            print(f"random_cache_efficiency = {base_random_eff_list}")
            print(f"FLDP_cache_efficiency = {fldp_eff_list}")
            print(f"CAFR_cache_efficiency = {cafr_eff_list}")

            print("\n- Baseline Delays -")
            print(f"Greedy request delay = {[calc_delay_multiple_rsu([g_eff]) for g_eff in base_greedy_eff_list]}")
            print(f"TS request delay = {[calc_delay_multiple_rsu([ts_eff]) for ts_eff in base_ts_eff_list]}")
            print(f"Random request delay = {[calc_delay_multiple_rsu([r_eff]) for r_eff in base_random_eff_list]}")
            print(f"FLDP request delay = {[calc_delay_multiple_rsu([fldp_eff]) for fldp_eff in fldp_eff_list]}")
            print(f"CAFR request delay = {[calc_delay_multiple_rsu([cafr_eff]) for cafr_eff in cafr_eff_list]}")
            print('=' * 60)



        idx += 1
        veh_dis, veh_speed, all_pos_weight = vehicle_p_v_mobility(veh_dis, epoch_time, args.clients_num, idx,
                                                                  args.clients_num)
        env.renew_channel(args.clients_num, veh_dis, veh_speed)
        env.renew_channels_fastfading()