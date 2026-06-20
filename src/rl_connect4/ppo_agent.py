"""
PPO 智能体（Connect 4 版，支持动作掩码）

关键特性：
  1. Actor-Critic 双网络
  2. 合法动作掩码（invalid actions 的概率强制设为 0）
  3. GAE 优势估计
  4. 裁剪目标函数（clipped surrogate objective）

自对弈训练时，同一个 agent 同时扮演红蓝双方，
通过旋转棋盘视角来统一训练。
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


class ActorNetwork(nn.Module):
    """策略网络：状态 → 各动作的概率（含掩码支持）"""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.actor_out = nn.Linear(hidden_dim, action_dim)

    def forward(self, state, valid_actions=None):
        """
        Args:
            state: 状态张量 (batch, state_dim)
            valid_actions: 合法动作布尔掩码 (batch, action_dim) 或 (action_dim,)
        Returns:
            动作概率分布
        """
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        logits = self.actor_out(x)

        if valid_actions is not None:
            # 将不合法动作的 logits 设为 -inf → softmax 后概率为 0
            if valid_actions.dim() == 1:
                valid_actions = valid_actions.unsqueeze(0).expand_as(logits)
            logits = logits.masked_fill(~valid_actions.bool(), float("-inf"))

        return F.softmax(logits, dim=-1)


class CriticNetwork(nn.Module):
    """价值网络：状态 → 状态价值 V(s)"""

    def __init__(self, state_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.critic_out = nn.Linear(hidden_dim, 1)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.critic_out(x)


class PPOTrajectory:
    """存储一个完整回合的轨迹"""

    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.valid_actions = []

    def add(self, state, action, reward, value, log_prob, valid_actions):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.valid_actions.append(valid_actions)

    def clear(self):
        for attr in ["states", "actions", "rewards", "values", "log_probs", "valid_actions"]:
            getattr(self, attr).clear()

    def __len__(self):
        return len(self.states)


class PPOAgent:
    """
    PPO 智能体（支持动作掩码）

    参数:
        state_dim:    状态维度 (Connect4 = 42)
        action_dim:   动作维度 (Connect4 = 7)
    """

    def __init__(
        self,
        state_dim: int = 42,
        action_dim: int = 7,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        entropy_coef: float = 0.05,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        update_epochs: int = 10,
        batch_size: int = 256,
        device: str = "cpu",
    ):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.update_epochs = update_epochs
        self.batch_size = batch_size
        self.device = torch.device(device)

        self.actor = ActorNetwork(state_dim, action_dim).to(device)
        self.critic = CriticNetwork(state_dim).to(device)
        self.optimizer = optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=lr,
        )

        self.loss_history = []

    def act(self, state, valid_actions, eval_mode: bool = False):
        """
        选择动作（支持合法动作掩码）

        Args:
            state: numpy 数组 (42,)
            valid_actions: numpy 布尔数组 (7,)，True=可落子
            eval_mode: True=贪心（选概率最大）

        Returns:
            action: 整数 (0-6)
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        valid_tensor = torch.BoolTensor(valid_actions).to(self.device)

        with torch.no_grad():
            probs = self.actor(state_tensor, valid_tensor)

        if eval_mode:
            action = probs.argmax().item()
        else:
            action = torch.multinomial(probs, 1).item()

        return action

    def get_action_and_value(self, state, valid_actions):
        """
        训练时使用：返回动作、对数概率、价值
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        valid_tensor = torch.BoolTensor(valid_actions).to(self.device)

        probs = self.actor(state_tensor, valid_tensor)
        value = self.critic(state_tensor)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)

        return action.item(), log_prob.item(), value.item()

    def _compute_gae(self, rewards, values, dones):
        """计算 GAE 优势"""
        advantages = []
        gae = 0
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[t + 1]
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)

        returns = [adv + val for adv, val in zip(advantages, values)]
        return advantages, returns

    def update(self, trajectory: PPOTrajectory):
        """用一条轨迹更新 PPO 参数"""
        if len(trajectory) < 2:
            return 0.0

        states = torch.FloatTensor(np.array(trajectory.states)).to(self.device)
        actions = torch.LongTensor(np.array(trajectory.actions)).to(self.device)
        old_log_probs = torch.FloatTensor(np.array(trajectory.log_probs)).to(self.device)
        old_values = torch.FloatTensor(np.array(trajectory.values)).to(self.device)
        valid_masks = torch.BoolTensor(np.array(trajectory.valid_actions)).to(self.device)
        rewards = np.array(trajectory.rewards)
        dones = np.zeros(len(rewards))
        dones[-1] = 1  # 最后一步游戏结束

        advantages, returns = self._compute_gae(rewards, old_values.cpu().numpy(), dones)
        advantages = torch.FloatTensor(np.array(advantages)).to(self.device)
        returns = torch.FloatTensor(np.array(returns)).to(self.device)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        dataset_size = len(trajectory)
        total_loss = 0
        n_batches = 0

        for _ in range(self.update_epochs):
            indices = np.random.permutation(dataset_size)
            for start in range(0, dataset_size, self.batch_size):
                batch_idx = indices[start : start + self.batch_size]

                probs = self.actor(states[batch_idx], valid_masks[batch_idx])
                dist = torch.distributions.Categorical(probs)
                new_log_probs = dist.log_prob(actions[batch_idx])
                entropy = dist.entropy().mean()
                values_pred = self.critic(states[batch_idx]).squeeze(-1)

                # PPO 裁剪目标
                ratio = (new_log_probs - old_log_probs[batch_idx]).exp()
                adv = advantages[batch_idx]
                surr1 = ratio * adv
                surr2 = (
                    torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon)
                    * adv
                )
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = F.mse_loss(values_pred, returns[batch_idx])
                entropy_loss = -entropy

                loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    self.max_grad_norm,
                )
                self.optimizer.step()

                total_loss += loss.item()
                n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        self.loss_history.append(avg_loss)
        return avg_loss

    def save(self, path: str):
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "optimizer": self.optimizer.state_dict(),
            },
            path,
        )

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])