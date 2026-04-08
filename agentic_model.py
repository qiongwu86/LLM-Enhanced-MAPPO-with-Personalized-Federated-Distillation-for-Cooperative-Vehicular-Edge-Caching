import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import AutoTokenizer, AutoModel

    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


class AgenticLLMReasoning(nn.Module):

    def __init__(self, embed_dim=100):
        super(AgenticLLMReasoning, self).__init__()
        self.embed_dim = embed_dim
        if HAS_TRANSFORMERS:
            self.tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
            self.llm = AutoModel.from_pretrained("distilbert-base-uncased")
            for param in self.llm.parameters():
                param.requires_grad = False
            self.proj = nn.Linear(768, embed_dim)
        else:
            self.fallback_embed = nn.Embedding(5000, embed_dim)

        self.reasoning_head = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.GELU(),
            nn.Linear(256, embed_dim)
        )

    def forward(self, item_ids, fd_weights, item_texts=None):
        if HAS_TRANSFORMERS and item_texts is not None:
            inputs = self.tokenizer(item_texts, return_tensors="pt", padding=True, truncation=True, max_length=64).to(
                item_ids.device)
            with torch.no_grad():
                outputs = self.llm(**inputs)
            semantic_feat = self.proj(outputs.last_hidden_state[:, 0, :])
        else:
            semantic_feat = self.fallback_embed(item_ids)

        fd_feat = fd_weights.expand(semantic_feat.size(0), -1)
        combined_context = semantic_feat * torch.sigmoid(fd_feat)
        return self.reasoning_head(combined_context)


class RealToolLibrary:

    @staticmethod
    def tool_popularity_trend(reasoned_context, history_reqs):
        trend_score = torch.tensor(history_reqs, dtype=torch.float32).to(reasoned_context.device).mean()
        return reasoned_context * trend_score

    @staticmethod
    def tool_mobility_forecast(veh_mobility, context_dim):
        distance, speed = veh_mobility[:, 0], veh_mobility[:, 1]
        remaining_time = torch.clamp((1000.0 - distance) / (speed + 1e-3), 0, 100)
        stay_prob = torch.exp(-1.0 / (remaining_time + 1e-3))
        return stay_prob.unsqueeze(-1).expand(-1, context_dim)

    @staticmethod
    def tool_neighbor_sync(local_state, neighbor_cache_states):
        if len(neighbor_cache_states) == 0:
            return local_state
        neighbor_tensor = torch.stack(neighbor_cache_states).mean(dim=0)
        return local_state - 0.2 * neighbor_tensor  # 避免重复缓存的负反馈


class AgenticRSUActor(nn.Module):

    def __init__(self, context_dim=100):
        super(AgenticRSUActor, self).__init__()
        self.context_dim = context_dim

        # 策略网络
        self.tool_router = nn.Sequential(
            nn.Linear(context_dim + 2 + context_dim, 64),  # 包含 local, mob, message
            nn.ReLU(),
            nn.Linear(64, 3)
        )

        # 动作网络
        self.action_head = nn.Sequential(
            nn.Linear(context_dim + context_dim, 128),  # local + tool_obs
            nn.ReLU(),
            nn.Linear(128, 2)
        )

    def forward(self, local_context, veh_mobility, mbs_message, neighbor_cache, history_reqs):
        expanded_mob = veh_mobility.unsqueeze(1).expand(-1, local_context.size(1), -1)
        route_state = torch.cat([local_context, expanded_mob, mbs_message], dim=-1)

        tool_logits = self.tool_router(route_state)
        if self.training:
            tool_choices = F.gumbel_softmax(tool_logits, tau=1.0, hard=True)
        else:
            tool_idx = torch.argmax(tool_logits, dim=-1, keepdim=True)
            tool_choices = torch.zeros_like(tool_logits).scatter_(-1, tool_idx, 1.0)

        obs_1 = RealToolLibrary.tool_popularity_trend(local_context, history_reqs)
        obs_2 = RealToolLibrary.tool_mobility_forecast(veh_mobility, self.context_dim)
        obs_3 = RealToolLibrary.tool_neighbor_sync(local_context, neighbor_cache)

        tool_feedback = (tool_choices[:, :, 0:1] * obs_1 +
                         tool_choices[:, :, 1:2] * obs_2 +
                         tool_choices[:, :, 2:3] * obs_3)

        final_state = torch.cat([local_context, tool_feedback], dim=-1)
        return self.action_head(final_state), tool_choices


class MBSHeterogeneousPlanner(nn.Module):

    def __init__(self, context_dim=100):
        super(MBSHeterogeneousPlanner, self).__init__()
        self.message_attention = nn.MultiheadAttention(embed_dim=context_dim, num_heads=4, batch_first=True)
        self.value_head = nn.Sequential(
            nn.Linear(context_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, joint_local_states):
        custom_messages, _ = self.message_attention(query=joint_local_states,
                                                    key=joint_local_states,
                                                    value=joint_local_states)
        state_values = self.value_head(joint_local_states)  # [batch, rsu_num, 1]
        return custom_messages, state_values