"""
PPO (Proximal Policy Optimization) 智能体

核心思想：
  Actor-Critic + 裁剪代理目标函数。
  每次收集一批轨迹，然后做多轮优化，但限制每次更新的步长，
  防止策略突变导致崩溃。

相比 DQN 的优点：
  - 训练更稳定（clipping 限制更新幅度）
  - 天然适合离散和连续动作空间
  - 不依赖经验回放（on-policy），新鲜数据训练

网络结构：
  Actor:  状态 → 动作概率分布（softmax）
  Critic: 状态 → 状态价值估计（标量）
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


class ActorNetwork(nn.Module):
    """策略网络：状态 → 各动作的概率"""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.actor_out = nn.Linear(hidden_dim, action_dim)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        logits = self.actor_out(x)
        return F.softmax(logits, dim=-1)  # 动作概率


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
    """存储一条轨迹（一个完整回合）的经验"""

    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []

    def add(self, state, action, reward, value, log_prob, done):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.values.clear()
        self.log_probs.clear()
        self.dones.clear()

    def __len__(self):
        return len(self.states)


class PPOAgent:
    """
    PPO 智能体

    参数:
        state_dim:      状态维度
        action_dim:     动作维度
        lr:             学习率
        gamma:          折扣因子
        gae_lambda:     GAE 参数（控制偏差-方差权衡）
        clip_epsilon:   裁剪阈值（PPO 核心参数，越大更新幅度越大）
        entropy_coef:   熵奖励系数（鼓励探索）
        value_coef:     价值损失系数
        max_grad_norm:  梯度裁剪阈值
        update_epochs:  每批数据训练轮数
        batch_size:     每轮训练的 mini-batch 大小
    """

    def __init__(
        self,
        state_dim: int = 5,
        action_dim: int = 2,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        update_epochs: int = 10,
        batch_size: int = 128,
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

        # 用于记录最近的 loss
        self.loss_history = []

    def act(self, state, eval_mode: bool = False):
        """
        根据状态选择动作

        Args:
            state: numpy 数组, shape=(state_dim,)
            eval_mode: True = 选概率最大的动作（评估时）
                       False = 按概率采样（训练时，鼓励探索）

        Returns:
            action: 整数 0 或 1
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = self.actor(state_tensor)
        if eval_mode:
            action = probs.argmax().item()
        else:
            action = torch.multinomial(probs, 1).item()
        return action

    def get_action_and_value(self, state):
        """
        训练时使用：返回动作、动作的对数概率、状态价值
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        probs = self.actor(state_tensor)
        value = self.critic(state_tensor)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action.item(), log_prob.item(), value.item()

    def _compute_gae(self, rewards, values, dones):
        """
        计算 GAE (Generalized Advantage Estimation)

        GAE 平衡了 TD 误差和多步回报：
          A_t = δ_t + (γλ)δ_{t+1} + (γλ)^2δ_{t+2} + ...
          其中 δ_t = r_t + γV(s_{t+1}) - V(s_t)
        """
        advantages = []
        gae = 0
        # 从后往前计算
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0  # 终止状态的后续价值为 0
            else:
                next_value = values[t + 1]
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)

        returns = [adv + val for adv, val in zip(advantages, values)]
        return advantages, returns

    def update(self, trajectory: PPOTrajectory):
        """
        用一条轨迹更新 PPO 参数

        Args:
            trajectory: 一个完整回合的数据

        Returns:
            平均 loss
        """
        if len(trajectory) < 10:
            return 0.0

        # 转换为张量
        states = torch.FloatTensor(np.array(trajectory.states)).to(self.device)
        actions = torch.LongTensor(np.array(trajectory.actions)).to(self.device)
        old_log_probs = torch.FloatTensor(np.array(trajectory.log_probs)).to(self.device)
        old_values = torch.FloatTensor(np.array(trajectory.values)).to(self.device)
        rewards = np.array(trajectory.rewards)
        dones = np.array(trajectory.dones)

        # 计算优势函数和回报
        advantages, returns = self._compute_gae(rewards, old_values.cpu().numpy(), dones)
        advantages = torch.FloatTensor(np.array(advantages)).to(self.device)
        returns = torch.FloatTensor(np.array(returns)).to(self.device)

        # 标准化优势（有助于训练稳定）
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        dataset_size = len(trajectory)
        total_loss = 0

        for _ in range(self.update_epochs):
            # 随机打乱并分批
            indices = np.random.permutation(dataset_size)
            for start in range(0, dataset_size, self.batch_size):
                batch_idx = indices[start : start + self.batch_size]

                batch_states = states[batch_idx]
                batch_actions = actions[batch_idx]
                batch_old_log_probs = old_log_probs[batch_idx]
                batch_advantages = advantages[batch_idx]
                batch_returns = returns[batch_idx]

                # 当前策略的输出
                probs = self.actor(batch_states)
                dist = torch.distributions.Categorical(probs)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()
                values_pred = self.critic(batch_states).squeeze(-1)

                # PPO 裁剪代理目标
                ratio = (new_log_probs - batch_old_log_probs).exp()
                surr1 = ratio * batch_advantages
                surr2 = (
                    torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon)
                    * batch_advantages
                )
                policy_loss = -torch.min(surr1, surr2).mean()

                # 价值损失
                value_loss = F.mse_loss(values_pred, batch_returns)

                # 熵奖励（鼓励探索）
                entropy_loss = -entropy

                # 总损失
                loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss

                # 反向传播
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    self.max_grad_norm,
                )
                self.optimizer.step()

                total_loss += loss.item()

        avg_loss = total_loss / ((dataset_size // self.batch_size + 1) * self.update_epochs)
        self.loss_history.append(avg_loss)
        return avg_loss

    def save(self, path: str):
        """保存模型"""
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "optimizer": self.optimizer.state_dict(),
            },
            path,
        )

    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])