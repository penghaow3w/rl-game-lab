"""
经验回放缓冲区 (Experience Replay Buffer)

作用：存储过去的经验 (state, action, reward, next_state, done)，
      在训练时随机采样，打破数据之间的时间相关性，让训练更稳定。
"""

import random
from collections import deque
import numpy as np
import torch


class ReplayBuffer:
    """经验回放缓冲区"""

    def __init__(self, capacity: int):
        """
        Args:
            capacity: 缓冲区最大容量
        """
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """存入一条经验"""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        """随机采样一批经验"""
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)

        # 转换为 PyTorch 张量
        state = torch.FloatTensor(np.array(state))
        action = torch.LongTensor(np.array(action)).unsqueeze(1)
        reward = torch.FloatTensor(np.array(reward)).unsqueeze(1)
        next_state = torch.FloatTensor(np.array(next_state))
        done = torch.FloatTensor(np.array(done)).unsqueeze(1)

        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)