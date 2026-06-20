"""
DQN (Deep Q-Network) 智能体

核心思想：
  用神经网络 Q(s, a) 来估计"在状态 s 下做动作 a 能获得的未来总回报"。
  训练目标：让 Q(s,a) 逼近 r + γ * max Q(s', a')

算法：Deep Q-Learning with Experience Replay + Target Network
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from .replay_buffer import ReplayBuffer


class QNetwork(nn.Module):
    """Q 值网络：输入状态 → 输出每个动作的 Q 值"""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, state):
        return self.net(state)


class DQNAgent:
    """
    DQN 智能体

    参数:
        state_dim:  状态维度 (CartPole = 4)
        action_dim: 动作维度 (CartPole = 2)
        lr:         学习率
        gamma:      折扣因子 (越接近1越重视长远回报)
        epsilon:    探索率 (ε-greedy 策略)
        epsilon_min:  最小探索率
        epsilon_decay: 每步探索率衰减
        buffer_capacity: 经验回放容量
        batch_size:  每批训练样本数
        target_update: 每多少步更新一次目标网络
        device:     cpu / cuda
    """

    def __init__(
        self,
        state_dim: int = 4,
        action_dim: int = 2,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        buffer_capacity: int = 50000,
        batch_size: int = 64,
        target_update: int = 100,
        device: str = "cpu",
    ):
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update
        self.device = torch.device(device)

        # Q 网络（实时更新）
        self.q_net = QNetwork(state_dim, action_dim).to(self.device)
        # 目标网络（定期同步，用于计算稳定目标值）
        self.target_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

        self.memory = ReplayBuffer(buffer_capacity)
        self.train_step = 0  # 记录训练步数，用于定期更新 target_net

    def act(self, state, eval_mode: bool = False):
        """
        根据当前状态选择动作（ε-greedy 策略）

        Args:
            state: 当前状态, shape=(4,) 的 numpy 数组
            eval_mode: True = 纯贪心（测试时使用）

        Returns:
            action: 0 或 1
        """
        # ε-greedy 探索
        if not eval_mode and np.random.random() < self.epsilon:
            return np.random.randint(self.action_dim)

        # 用 Q 网络选最优动作
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.q_net(state_tensor)
        return q_values.argmax().item()

    def update(self):
        """从经验回放中采样一批数据，更新 Q 网络"""
        if len(self.memory) < self.batch_size:
            return None  # 经验不够，跳过

        # 1. 采样
        state, action, reward, next_state, done = self.memory.sample(
            self.batch_size
        )
        state = state.to(self.device)
        action = action.to(self.device)
        reward = reward.to(self.device)
        next_state = next_state.to(self.device)
        done = done.to(self.device)

        # 2. 计算当前 Q 值: Q(s, a)
        q_pred = self.q_net(state).gather(1, action)

        # 3. 计算目标 Q 值: r + γ * max Q(s', a')
        with torch.no_grad():
            q_next = self.target_net(next_state).max(1, keepdim=True)[0]
            q_target = reward + self.gamma * q_next * (1 - done)

        # 4. 计算损失并反向传播
        loss = self.loss_fn(q_pred, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # 5. 定期同步目标网络
        self.train_step += 1
        if self.train_step % self.target_update == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        # 6. 衰减探索率
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        return loss.item()

    def save(self, path: str):
        """保存模型"""
        torch.save(
            {
                "q_net": self.q_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
            },
            path,
        )

    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.q_net.load_state_dict(checkpoint["q_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = checkpoint["epsilon"]