import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from agentic_model import AgenticLLMReasoning, MBSHeterogeneousPlanner, AgenticRSUActor

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AgenticSystem:
    def __init__(self, rsu_num, embed_dim=100, lr_actor=3e-4, lr_critic=1e-3, gamma=0.99, lam=0.95, clip_ratio=0.2):
        self.rsu_num = rsu_num
        self.gamma = gamma
        self.lam = lam
        self.clip_ratio = clip_ratio
        self.embed_dim = embed_dim

        self.reasoning = AgenticLLMReasoning(embed_dim).to(device)
        self.mbs_planner = MBSHeterogeneousPlanner(context_dim=embed_dim).to(device)
        self.rsu_actors = nn.ModuleList([AgenticRSUActor(context_dim=embed_dim).to(device) for _ in range(rsu_num)])

        self.optimizer = torch.optim.Adam([
            {'params': self.reasoning.parameters(), 'lr': lr_actor},
            {'params': self.mbs_planner.parameters(), 'lr': lr_critic},
            {'params': self.rsu_actors.parameters(), 'lr': lr_actor}
        ])

    def get_actions(self, local_candidates_list, item_texts_list, fd_weights, mobilities, history_reqs):
        actions, log_probs, state_values, saved_states = [], [], [], []

        fd_tensor = torch.tensor(fd_weights, dtype=torch.float32).mean(dim=0)
        fd_feat = fd_tensor[:self.embed_dim].unsqueeze(0).to(device) if fd_tensor.shape[0] >= self.embed_dim else F.pad(
            fd_tensor, (0, self.embed_dim - fd_tensor.shape[0])).unsqueeze(0).to(device)

        rsu_features = []
        with torch.no_grad():
            for i in range(self.rsu_num):
                item_tensor = torch.tensor(local_candidates_list[i], dtype=torch.long).to(device)
                semantic_feat = self.reasoning(item_tensor, fd_feat, item_texts_list[i])
                rsu_features.append(semantic_feat)

            pooled_features = torch.stack([feat.mean(dim=0) for feat in rsu_features]).unsqueeze(0)
            mbs_messages, mbs_values = self.mbs_planner(pooled_features)

            mob_tensor = torch.tensor(np.array(mobilities), dtype=torch.float32).to(device)

            for i in range(self.rsu_num):
                local_feat = rsu_features[i].unsqueeze(0)
                msg_i = mbs_messages[:, i, :].unsqueeze(1).expand(-1, local_feat.size(1), -1)

                neighbor_cache = [rsu_features[j] for j in range(self.rsu_num) if j != i]

                action_logits, _ = self.rsu_actors[i](local_feat, mob_tensor[i].unsqueeze(0), msg_i, neighbor_cache,
                                                      history_reqs)
                action_logits = action_logits.mean(dim=1)

                dist = torch.distributions.Categorical(logits=action_logits.squeeze(0))
                action = dist.sample()

                actions.append(int(action.cpu().item()))
                log_probs.append(dist.log_prob(action))
                state_values.append(mbs_values[0, i, 0].item())

                saved_states.append({
                    'items': local_candidates_list[i], 'texts': item_texts_list[i],
                    'mob': mobilities[i], 'hist': history_reqs
                })

        return actions, log_probs, state_values, saved_states

    def update(self, transition_dict):
        rewards = np.array(transition_dict['rewards'])
        values = np.array(transition_dict['values'])
        next_values = np.array(transition_dict['next_values'])
        dones = np.array(transition_dict['dones'])

        # Generalized Advantage Estimation
        advantages = np.zeros_like(rewards, dtype=np.float32)
        gae = np.zeros(self.rsu_num, dtype=np.float32)
        for step in reversed(range(len(rewards))):
            delta = rewards[step] + self.gamma * next_values[step] * (1 - dones[step]) - values[step]
            gae = delta + self.gamma * self.lam * (1 - dones[step]) * gae
            advantages[step] = gae

        adv_tensor = torch.tensor(advantages, dtype=torch.float32).to(device)
        adv_tensor = (adv_tensor - adv_tensor.mean()) / (adv_tensor.std() + 1e-8)
        td_targets = torch.tensor(rewards + self.gamma * next_values * (1 - dones), dtype=torch.float32).to(device)

        fd_feat = torch.tensor(transition_dict['fd_weights'], dtype=torch.float32).mean(dim=0)[
                  :self.embed_dim].unsqueeze(0).to(device)

        for _ in range(5):
            total_actor_loss, total_critic_loss, total_entropy = 0, 0, 0

            for step in range(len(rewards)):
                rsu_features_with_grad = []
                for i in range(self.rsu_num):
                    saved = transition_dict['saved_states'][step][i]
                    item_tensor = torch.tensor(saved['items'], dtype=torch.long).to(device)
                    feat = self.reasoning(item_tensor, fd_feat, saved['texts'])
                    rsu_features_with_grad.append(feat)

                pooled_features = torch.stack([f.mean(dim=0) for f in rsu_features_with_grad]).unsqueeze(0)
                mbs_messages, current_values = self.mbs_planner(pooled_features)

                for i in range(self.rsu_num):
                    old_log_prob = transition_dict['log_probs'][step][i].detach().to(device)
                    action = torch.tensor(transition_dict['actions'][step][i], dtype=torch.float32).to(device)
                    saved = transition_dict['saved_states'][step][i]

                    local_feat = rsu_features_with_grad[i].unsqueeze(0)
                    msg_i = mbs_messages[:, i, :].unsqueeze(1).expand(-1, local_feat.size(1), -1)
                    mob_tensor = torch.tensor(saved['mob'], dtype=torch.float32).to(device).unsqueeze(0)
                    neighbor_cache = [rsu_features_with_grad[j] for j in range(self.rsu_num) if j != i]

                    action_logits, tool_choices = self.rsu_actors[i](local_feat, mob_tensor, msg_i, neighbor_cache,
                                                                     saved['hist'])
                    action_logits = action_logits.mean(dim=1)

                    dist = torch.distributions.Categorical(logits=action_logits.squeeze(0))
                    new_log_prob = dist.log_prob(action)

                    entropy = dist.entropy().mean()

                    ratio = torch.exp(new_log_prob - old_log_prob)
                    surr1 = ratio * adv_tensor[step, i]
                    surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * adv_tensor[step, i]

                    total_actor_loss += -torch.min(surr1, surr2).mean()
                    total_entropy += 0.01 * entropy

                total_critic_loss += F.mse_loss(current_values.view(-1), td_targets[step].view(-1))

            loss = (total_actor_loss / len(rewards)) + 0.5 * (total_critic_loss / len(rewards)) - (
                        total_entropy / len(rewards))

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=0.5)
            self.optimizer.step()

    def parameters(self):
        return list(self.reasoning.parameters()) + list(self.mbs_planner.parameters()) + list(
            self.rsu_actors.parameters())


def agentic_train_loop(env, agentic_system, max_episodes, max_steps, request_dataset, v2i_rate, v2i_rate_mbs,
                       vehicle_ids, vehicle_request_num, veh_dis, veh_speed, fd_weights, rsu_num):
    final_cache_movies = []

    for episode in range(max_episodes):
        transition_dict = {'rewards': [], 'log_probs': [], 'values': [], 'next_values': [], 'dones': [], 'actions': [],
                           'saved_states': [], 'fd_weights': fd_weights}

        prev_state_values = [0.0] * agentic_system.rsu_num

        for step in range(max_steps):
            local_candidates_list = [env.candidates for _ in range(agentic_system.rsu_num)]

            item_texts_list = []
            for cands in local_candidates_list:
                item_texts_list.append(
                    [f"Movie ID {cid}. Evaluate caching priority based on federated collaboration score." for cid in cands])

            mobilities = [np.array([veh_dis[i % len(veh_dis)] / 1000.0, veh_speed[i % len(veh_speed)] / 30.0]) for i in range(agentic_system.rsu_num)]

            hist_window = request_dataset[max(0, step - 10):step + 1, 1] if step > 0 else []
            history_reqs = [len(hist_window)] * agentic_system.rsu_num

            actions_list, log_probs, state_values, saved_states = agentic_system.get_actions(
                local_candidates_list, item_texts_list, fd_weights, mobilities, history_reqs
            )

            action_scores = actions_list
            _, env_reward, cache_eff, _, req_delay = env.step(actions_list, request_dataset, v2i_rate, v2i_rate_mbs,
                                                              vehicle_ids, vehicle_request_num, step)
            if episode == 0 and step % 20 == 0:
                print(f"env_reward = {env_reward}")
            scaled_reward = env_reward / 200000.0

            dones = [1 if step == max_steps - 1 else 0 for i in range(agentic_system.rsu_num)]
            rewards_list = [scaled_reward for _ in range(agentic_system.rsu_num)]

            transition_dict['actions'].append(actions_list)
            transition_dict['log_probs'].append(log_probs)
            transition_dict['values'].append(state_values)
            transition_dict['rewards'].append(rewards_list)
            transition_dict['dones'].append(dones)
            transition_dict['saved_states'].append(saved_states)

            transition_dict['next_values'].append(prev_state_values)
            prev_state_values = state_values

            if all(dones):
                break

        if transition_dict['next_values']:
            transition_dict['next_values'][-1] = [0.0] * agentic_system.rsu_num

        agentic_system.update(transition_dict)

    return env.states[:rsu_num]