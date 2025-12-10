# vec_rl/agents/ppo_graph_agent.py
from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from vec_rl.agents.base_agent import BaseAgent
from vec_rl.training.config import AgentConfig


class DummyGraphEncoder(nn.Module):
    """
    伪 GNN 编码器：接口按“图”来，内部只是把 rsu/flow 特征展开后过一层 MLP。
    以后要换成真正 ST-GNN，只需要改这个模块的实现。
    """

    def __init__(self, num_rsus: int, num_flows: int, hidden_dim: int = 64):
        super().__init__()
        # 当前 VecEnvV1 里，rsu_features = [backlog, compute_capacity, price] -> F_rsu = 3
        # flow_features = [task_size, arrival_rate] -> F_flow = 2
        self.num_rsus = num_rsus
        self.num_flows = num_flows
        self.rsu_feat_dim = 3
        self.flow_feat_dim = 2

        input_dim = num_rsus * self.rsu_feat_dim + num_flows * self.flow_feat_dim
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, obs_batch: List[Dict[str, Any]]) -> torch.Tensor:
        """
        obs_batch: list of obs dicts from VecEnvV1
        return: tensor of shape [B, hidden_dim]
        """
        flat_list: List[torch.Tensor] = []

        for obs in obs_batch:
            rsu = torch.tensor(obs["rsu_features"], dtype=torch.float32)  # [N_rsu, 3]
            flow = torch.tensor(obs["flow_features"], dtype=torch.float32)  # [N_flow, 2]

            # 展开成一维
            rsu_flat = rsu.reshape(-1)
            flow_flat = flow.reshape(-1)
            vec = torch.cat([rsu_flat, flow_flat], dim=0)  # [input_dim]
            flat_list.append(vec)

        x = torch.stack(flat_list, dim=0)  # [B, input_dim]
        x = self.mlp(x)  # [B, hidden_dim]
        return x

class MLPSetEncoder(nn.Module):
    """
    Permutation-invariant 的 MLP-Set 编码器：
    - 对每个 RSU 独立用 MLP_rsu 编码
    - 对每个 Flow 独立用 MLP_flow 编码
    - 分别做 mean pooling 得到 H_rsu, H_flow
    - 拼接后再通过一层 combine MLP 得到全局 state embedding
    """

    def __init__(self, num_rsus: int, num_flows: int, hidden_dim: int = 64):
        super().__init__()
        # num_rsus / num_flows 主要用于调试，前向时完全依赖 obs 中的真实数量
        self.num_rsus = num_rsus
        self.num_flows = num_flows

        rsu_in_dim = 3   # VecEnvV1: [backlog, compute_capacity, price]
        flow_in_dim = 2  # VecEnvV1: [task_size, arrival_rate]

        self.rsu_mlp = nn.Sequential(
            nn.Linear(rsu_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.flow_mlp = nn.Sequential(
            nn.Linear(flow_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.combine = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, obs_batch: List[Dict[str, Any]]) -> torch.Tensor:
        """
        obs_batch: list of obs dicts from VecEnvV1
        return: tensor of shape [B, hidden_dim]
        """
        out_list: List[torch.Tensor] = []

        for obs in obs_batch:
            rsu = torch.tensor(obs["rsu_features"], dtype=torch.float32)   # [N_rsu, 3]
            flow = torch.tensor(obs["flow_features"], dtype=torch.float32) # [N_flow, 2]

            # per-node 编码
            rsu_h = self.rsu_mlp(rsu)     # [N_rsu, hidden_dim]
            flow_h = self.flow_mlp(flow)  # [N_flow, hidden_dim]

            # permutation-invariant pooling
            rsu_pool = rsu_h.mean(dim=0)   # [hidden_dim]
            flow_pool = flow_h.mean(dim=0) # [hidden_dim]

            global_vec = torch.cat([rsu_pool, flow_pool], dim=-1)  # [2*hidden_dim]
            global_h = self.combine(global_vec)                     # [hidden_dim]
            out_list.append(global_h)

        x = torch.stack(out_list, dim=0)  # [B, hidden_dim]
        return x


class ActorCriticGraph(nn.Module):
    """
    图接口的 Actor-Critic：
        encoder: MLPSetEncoder (当前作为 MLP-Set baseline，将来可换成 ST-GNN)
        policy_head: 输出每个 flow 对每个 RSU 的 logits
        value_head: 输出 state value
    关键修正：
        - 在 forward 内部根据 obs_batch 构建 action mask，
          只允许 flow 选择其 coverage 内的 RSU；
        - 非法动作的 logits 加上一个巨大负数 (~ -1e9)，
          softmax 后概率接近 0，从根源上避免 "Action Space Mismatch"。
    """

    def __init__(self, num_rsus: int, num_flows: int, hidden_dim: int = 64):
        super().__init__()
        self.num_rsus = num_rsus
        self.num_flows = num_flows

        self.encoder = MLPSetEncoder(num_rsus, num_flows, hidden_dim)
        self.policy_head = nn.Linear(hidden_dim, num_flows * num_rsus)
        self.value_head = nn.Linear(hidden_dim, 1)

    @staticmethod
    def _build_action_masks(
        obs_batch: List[Dict[str, Any]],
        num_flows: int,
        num_rsus: int,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """
        根据 flow_rsu_edge_index 构建 action mask:
            mask 形状: [B, num_flows, num_rsus]
            合法动作: 0.0
            非法动作: -1e9

        约定：
            - 如果某个 flow 没有 coverage（在 edge_index 中完全缺失），
              按 VecEnvV1 的 fallback 语义，只允许它选择 RSU 0。
        """
        masks: List[torch.Tensor] = []

        for obs in obs_batch:
            mask = torch.full(
                (num_flows, num_rsus),
                fill_value=-1e9,
                dtype=torch.float32,
            )

            fr_edge_index = obs["flow_rsu_edge_index"]
            src_list, dst_list = fr_edge_index

            flow_to_rsus: Dict[int, List[int]] = {}
            for f, r in zip(src_list, dst_list):
                f_id = int(f)
                r_id = int(r)
                if 0 <= f_id < num_flows and 0 <= r_id < num_rsus:
                    flow_to_rsus.setdefault(f_id, []).append(r_id)

            for f_id in range(num_flows):
                rsus = flow_to_rsus.get(f_id)
                if rsus:
                    # 正常 coverage：这些 rsu 允许选择
                    for r_id in rsus:
                        mask[f_id, r_id] = 0.0
                else:
                    # 没有 coverage：与 VecEnvV1._choose_valid_rsu 保持一致，只允许 RSU 0
                    mask[f_id, 0] = 0.0

            masks.append(mask)

        masks_tensor = torch.stack(masks, dim=0)  # [B, F, R]
        if device is not None:
            masks_tensor = masks_tensor.to(device)
        return masks_tensor

    def forward(self, obs_batch: List[Dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
        """
        返回:
            logits: [B, num_flows, num_rsus]，已经加过 mask（非法动作概率≈0）
            values: [B]
        """
        x = self.encoder(obs_batch)  # [B, hidden_dim]
        logits = self.policy_head(x)  # [B, F*R]
        B = logits.shape[0]
        logits = logits.view(B, self.num_flows, self.num_rsus)

        # 构建 action mask 并加到 logits 上
        device = logits.device
        action_mask = self._build_action_masks(
            obs_batch,
            num_flows=self.num_flows,
            num_rsus=self.num_rsus,
            device=device,
        )  # [B, F, R]

        masked_logits = logits + action_mask  # 非法动作 -> -1e9，softmax 后概率接近 0

        values = self.value_head(x).squeeze(-1)  # [B]

        return masked_logits, values


class OnPolicyBuffer:
    """
    简单的 on-policy buffer，存一次 episode 的所有 transition。
    后续要搞多 episode 累积再更新也可以在这里扩展。
    """

    def __init__(self) -> None:
        self.obs: List[Dict[str, Any]] = []
        self.actions: List[List[int]] = []
        self.rewards: List[float] = []
        self.dones: List[bool] = []
        self.values: List[float] = []
        self.logprobs: List[float] = []

    def add(
        self,
        obs: Dict[str, Any],
        action: List[int],
        reward: float,
        done: bool,
        value: float,
        logprob: float,
    ) -> None:
        self.obs.append(obs)
        self.actions.append(list(action))
        self.rewards.append(float(reward))
        self.dones.append(bool(done))
        self.values.append(float(value))
        self.logprobs.append(float(logprob))

    def __len__(self) -> int:
        return len(self.rewards)

    def clear(self) -> None:
        self.obs.clear()
        self.actions.clear()
        self.rewards.clear()
        self.dones.clear()
        self.values.clear()
        self.logprobs.clear()


class PPOGraphAgent(BaseAgent):
    def __init__(self, cfg: AgentConfig, env: Any):
        self.cfg = cfg
        self.num_rsus = getattr(env, "num_rsus")
        self.num_flows = getattr(env, "num_flows")

        self.device = torch.device("cpu")

        self.model = ActorCriticGraph(
            self.num_rsus,
            self.num_flows,
            hidden_dim=64,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)

        # On-policy buffer：不再“一局一清”，而是累积到 rollout_steps 再更新
        self.buffer = OnPolicyBuffer()
        self.rollout_steps = int(self.cfg.ppo_rollout_steps)
        self.minibatch_size = int(self.cfg.ppo_minibatch_size)

        # 可选：统计总步数，后续如果要按 total_timesteps 早停可以用
        self.total_steps = 0

    # ------------------------------------------------------------------
    # 与 Runner 的接口
    # ------------------------------------------------------------------

    def act(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """
        根据当前策略采样动作。
        Runner 只用到动作本身（assignment），其它统计由 store_transition 再计算。
        """
        self.model.eval()

        with torch.no_grad():
            logits, values = self.model([obs])  # B=1
            logits = logits[0]  # [num_flows, num_rsus]
            value = values[0].item()

            assignment: List[int] = []
            logprob = 0.0

            for f_id in range(self.num_flows):
                dist = Categorical(logits=logits[f_id])
                a = dist.sample()
                assignment.append(int(a.item()))
                logprob += float(dist.log_prob(a).item())

        # 这里只返回动作；value/logprob 在 store_transition 时可以重算
        # （参数在一个 episode 内不变，所以重算结果一致）
        return {"assignment": assignment}

    def act_deterministic(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """
        评估用接口：在当前策略下对每个 flow 取 argmax，而不是采样。
        不写入 buffer，也不计算 logprob。
        """
        self.model.eval()

        with torch.no_grad():
            logits, values = self.model([obs])  # B=1
            logits = logits[0]  # [num_flows, num_rsus]

            assignment: List[int] = []
            for f_id in range(self.num_flows):
                a = int(torch.argmax(logits[f_id]).item())
                assignment.append(a)

        return {"assignment": assignment}


    def store_transition(
            self,
            obs: Dict[str, Any],
            action: Dict[str, Any],
            reward: float,
            done: bool,
            next_obs: Dict[str, Any] | None,
            info: Dict[str, Any] | None,
    ) -> None:
        """
        Runner 每步调用，用当前模型计算 value/logprob，并写入 buffer。

        注意：
            - 这里对 reward 做缩放: r_scaled = reward / reward_scale
              以减小 value / advantage 的数值尺度，稳定训练。
        """
        self.model.eval()

        logits, values = self.model([obs])  # logits 已带 action mask
        logits = logits[0]  # [num_flows, num_rsus]
        value = float(values[0].item())

        assignment: List[int] = list(action["assignment"])

        logprob = 0.0
        for f_id, a in enumerate(assignment):
            dist = Categorical(logits=logits[f_id])
            a_tensor = torch.tensor(a, dtype=torch.int64)
            logprob += float(dist.log_prob(a_tensor).item())

        # Reward 缩放
        r_scaled = float(reward) / float(self.cfg.reward_scale)

        self.buffer.add(
            obs=obs,
            action=assignment,
            reward=r_scaled,  # 存的是缩放后的 reward
            done=done,
            value=value,
            logprob=logprob,
        )

        # 统计总步数（目前只用来调试/监控）
        self.total_steps += 1

    def on_episode_end(self) -> None:
        """
        Runner 在每个 episode 结束时调用。

        我们不再“每局都更新”，而是等 buffer 里累计 enough steps
        (>= rollout_steps) 时才触发一次 PPO 更新。
        这样可以平滑 Poisson 噪声，降低策略评估的方差。
        """
        if len(self.buffer) < self.rollout_steps:
            # 样本还不够，继续攒
            return

        self._update_ppo()
        self.buffer.clear()

    # ------------------------------------------------------------------
    # PPO 更新逻辑
    # ------------------------------------------------------------------

    def _update_ppo(self) -> None:
        """
        使用 GAE + PPO-clip + mini-batch 做一次更新。

        - rewards 已经是缩放后的 reward（在 store_transition 中除以 reward_scale）
        - advantages 用标准 GAE 计算，降低方差
        - 每个 epoch 内使用随机打乱的 mini-batch，而不是 full batch
        """
        T = len(self.buffer)
        if T == 0:
            return

        device = self.device

        rewards = torch.tensor(self.buffer.rewards, dtype=torch.float32, device=device)  # [T]
        dones = torch.tensor(self.buffer.dones, dtype=torch.float32, device=device)  # [T]
        values = torch.tensor(self.buffer.values, dtype=torch.float32, device=device)  # [T]
        old_logprobs = torch.tensor(self.buffer.logprobs, dtype=torch.float32, device=device)  # [T]

        gamma = float(self.cfg.gamma)
        lam = float(self.cfg.gae_lambda)

        # ------------------------------------------------------------------
        # 1) GAE 优势估计（支持多 episode，通过 dones 切断）
        # ------------------------------------------------------------------
        advantages = torch.zeros_like(rewards)
        gae = 0.0

        for t in reversed(range(T)):
            if t == T - 1:
                next_value = 0.0
                next_non_terminal = 0.0 if dones[t] > 0.5 else 1.0
            else:
                next_value = values[t + 1]
                next_non_terminal = 0.0 if dones[t] > 0.5 else 1.0

            delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
            gae = delta + gamma * lam * next_non_terminal * gae
            advantages[t] = gae

        returns = advantages + values  # [T]

        # 2) Advantage 标准化（仅用于 policy loss）
        if T > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # ------------------------------------------------------------------
        # 3) 多 epoch + mini-batch PPO 更新
        # ------------------------------------------------------------------
        mb_size = max(1, min(self.minibatch_size, T))

        for _ in range(self.cfg.update_epochs):
            # 随机打乱索引
            indices = torch.randperm(T, device=device)

            start = 0
            while start < T:
                end = min(start + mb_size, T)
                mb_idx = indices[start:end]

                # 取出 mini-batch 数据
                obs_mb = [self.buffer.obs[i] for i in mb_idx.tolist()]
                actions_mb = [self.buffer.actions[i] for i in mb_idx.tolist()]
                adv_mb = advantages[mb_idx]
                ret_mb = returns[mb_idx]
                old_logprob_mb = old_logprobs[mb_idx]

                # 前向：当前策略下的 logits / value
                logits_mb, value_mb = self.model(obs_mb)  # logits: [B,F,R], value: [B]
                B = logits_mb.shape[0]

                new_logprobs_list: List[torch.Tensor] = []
                entropies_list: List[torch.Tensor] = []

                for j in range(B):
                    logits_t = logits_mb[j]  # [F,R]
                    logprob_t = 0.0
                    entropy_t = 0.0

                    for f_id, a in enumerate(actions_mb[j]):
                        dist = Categorical(logits=logits_t[f_id])
                        a_tensor = torch.tensor(a, dtype=torch.int64, device=device)
                        logprob_t = logprob_t + dist.log_prob(a_tensor)
                        entropy_t = entropy_t + dist.entropy()

                    new_logprobs_list.append(logprob_t)
                    entropies_list.append(entropy_t)

                new_logprobs_mb = torch.stack(new_logprobs_list)  # [B]
                entropies_mb = torch.stack(entropies_list)  # [B]

                # 4) PPO ratio & clipped objective
                ratio = (new_logprobs_mb - old_logprob_mb).exp()  # [B]
                surr1 = ratio * adv_mb
                surr2 = torch.clamp(
                    ratio,
                    1.0 - self.cfg.clip_ratio,
                    1.0 + self.cfg.clip_ratio,
                ) * adv_mb
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = F.mse_loss(value_mb, ret_mb)
                entropy_loss = -entropies_mb.mean()

                loss = policy_loss + self.cfg.value_coef * value_loss + self.cfg.entropy_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

                start = end


