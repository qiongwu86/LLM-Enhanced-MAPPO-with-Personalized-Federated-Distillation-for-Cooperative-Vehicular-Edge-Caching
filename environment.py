import collections
import numpy as np
import math
from collections import Counter
from local_update import cache_hit_ratio, cache_hit_ratio2, cache_hit_ratio3, cache_hit_ratio4
from local_update import cache_hit_ratio, cache_hit_ratio_general


class CacheEnv(object):
    def __init__(self, candidates, cache_size, rsu_num=2):
        self.cache_size = cache_size
        self.candidates = list(candidates)
        self.rsu_num = rsu_num
        self.history_counts = Counter()

        self.states = []
        remaining = self.candidates.copy()
        for _ in range(rsu_num):
            if len(remaining) < cache_size:
                state = remaining.copy()
                remaining = []
            else:
                state = remaining[:cache_size]
                remaining = remaining[cache_size:]
            self.states.append(state)
        self.remaining_content = remaining

        self.init_states = [s.copy() for s in self.states]
        self.init_remaining = self.remaining_content.copy()

    def _init_rsu_cache(self, content_list):
        if len(content_list) < self.cache_size:
            return content_list.copy()
        else:
            return content_list[:self.cache_size]

    def _cascade_update(self):
        temp_remaining = [x for x in self.candidates if x not in self.state1]
        if self.rsu_num >= 2:
            self.state2 = self._init_rsu_cache(temp_remaining)
            temp_remaining = [x for x in temp_remaining if x not in self.state2]
        if self.rsu_num >= 3:
            self.state3 = self._init_rsu_cache(temp_remaining)
            temp_remaining = [x for x in temp_remaining if x not in self.state3]
        if self.rsu_num >= 4:
            self.state4 = self._init_rsu_cache(temp_remaining)
            temp_remaining = [x for x in temp_remaining if x not in self.state4]
        self.remaining_content = temp_remaining

    def _get_nn_state(self):
        state_vec = np.zeros(len(self.candidates), dtype=np.float32)
        total_reqs = max(1, sum(self.history_counts.values()))
        for i, item in enumerate(self.candidates):
            state_vec[i] = self.history_counts.get(item, 0) / total_reqs
        return state_vec

    def step(self, actions, request_dataset, v2i_rate, v2i_rate_mbs, vehicle_epoch, vehicle_request_num, print_step):
        req_items = request_dataset[:, 1]
        self.history_counts.update(req_items)

        for idx, action in enumerate(actions):
            if action == 1 and self.remaining_content:
                state = self.states[idx]
                heat = [self.history_counts.get(item, 0) for item in state]
                min_heat_idx = np.argmin(heat)
                item_to_replace = state[min_heat_idx]
                new_item = np.random.choice(self.remaining_content)
                state[min_heat_idx] = new_item
                self.remaining_content.remove(new_item)
                self.remaining_content.append(item_to_replace)

        all_cached = set()
        for state in self.states:
            all_cached.update(state)
        self.remaining_content = [x for x in self.candidates if x not in all_cached]

        all_vehicle_request_num = sum([vehicle_request_num[idx] for idx in vehicle_epoch])
        eff_list = []
        prev_states = []
        for k in range(self.rsu_num):
            if k == 0:
                eff = cache_hit_ratio(request_dataset, self.states[k], all_vehicle_request_num) / 100
            else:
                # 排除前置缓存
                eff = cache_hit_ratio_general(request_dataset, self.states[k], prev_states,
                                              all_vehicle_request_num) / 100
            eff_list.append(eff)
            prev_states.append(self.states[k])

        total_cache_eff = sum(eff_list)

        reward = 0
        request_delay = 0
        RSU2_RATE, CONTENT_SIZE = 15000000, 8000000
        lambda1, lambda2, lambda3 = 0.0001, 0.4, 0.5999

        for i in range(len(vehicle_epoch)):
            veh_idx = vehicle_epoch[i]
            vr = v2i_rate[veh_idx]
            vr_num = vehicle_request_num[veh_idx]

            cum_eff = 0
            for k, eff in enumerate(eff_list):
                if k == 0:
                    delay_per_req = CONTENT_SIZE / vr
                    exp_term = math.exp(-lambda1 * CONTENT_SIZE / vr)
                else:
                    delay_per_req = CONTENT_SIZE / vr + k * CONTENT_SIZE / RSU2_RATE
                    exp_term = math.exp(-lambda1 * CONTENT_SIZE / vr - k * lambda2 * CONTENT_SIZE / RSU2_RATE)
                layer_reqs = eff * vr_num
                reward += layer_reqs * exp_term
                request_delay += layer_reqs * delay_per_req * 800
                cum_eff += eff

            miss_eff = max(0, 1 - cum_eff)
            miss_reqs = miss_eff * vr_num
            miss_delay = CONTENT_SIZE / (vr / 2)
            miss_exp = math.exp(-lambda3 * CONTENT_SIZE / (vr / 2))
            reward += miss_reqs * miss_exp
            request_delay += miss_reqs * miss_delay * 800

        reward += total_cache_eff * 10.0
        request_delay = request_delay / len(vehicle_epoch) * 1000

        return self._get_nn_state(), reward, total_cache_eff, eff_list[1] if len(eff_list) > 1 else 0, request_delay

    def reset(self):
        self.states = [s.copy() for s in self.init_states]
        self.remaining_content = self.init_remaining.copy()
        self.history_counts.clear()
        return self._get_nn_state(), self.states[1] if len(self.states) > 1 else [], self.remaining_content