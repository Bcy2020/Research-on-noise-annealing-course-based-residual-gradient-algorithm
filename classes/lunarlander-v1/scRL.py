import copy
import random
from cmath import sqrt
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class ReplayBuffer:
    def __init__(self, capacity: int, device="cpu"):  # 新增device参数，默认cpu
        self.cap = capacity
        self.buffer = deque(maxlen=capacity)
        self.device = device  # 保存device属性

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        if batch_size > len(self.buffer):
            return None
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        states = np.array(states, dtype=np.float32)
        actions = np.array(actions, dtype=np.int64)
        rewards = np.array(rewards, dtype=np.float32)
        next_states = np.array(next_states, dtype=np.float32)
        dones = np.array(dones, dtype=np.float32)
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        return states, actions, rewards, next_states, dones

    def collect_experience(self, env, Q_net, epsilon: float, num_steps):
        collected = 0
        for _ in range(num_steps):
            if not hasattr(self, "current"):
                self.current = env.reset()
                if isinstance(self.current, tuple):
                    self.current = self.current[0]
            state_tensor = torch.FloatTensor(self.current).unsqueeze(0).to(self.device)
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    action = torch.argmax(Q_net(state_tensor)).item()
            next_state, reward, done, truncated, info = env.step(action)
            episode_done = done or truncated
            if abs(reward) > 10:
                reward/=5
            self.add(self.current, action, reward, next_state, episode_done)
            if episode_done:
                self.current = env.reset()
                if isinstance(self.current, tuple):
                    self.current = self.current[0]
            else:
                self.current = next_state
            collected += 1
        return collected

    def __len__(self):
        return len(self.buffer)

class scRL:
    def __init__(self,Q_net,Q_lr=1e-3,R_lr=1e-4,device="cpu"):
        self.Q_net = Q_net.to(device)
        self.R_net=copy.deepcopy(self.Q_net)
        self.Q_lr = Q_lr
        self.R_lr = R_lr
        self.device = device
        self.Q_optimizer = optim.Adam(self.Q_net.parameters(), lr=Q_lr)
        self.R_optimizer = optim.Adam(self.R_net.parameters(), lr=R_lr)
        self.loss_fn=nn.MSELoss()
        self.gamma=0.0
    def train_R_net(self,steps:int,buffer:ReplayBuffer,batch_size:int):
        if buffer.__len__() < batch_size:
            print("Warning:the length of buffer is too small")
        self.R_net.requires_grad_(True)
        self.R_net.train()
        avg_loss = 0.0
        for _ in range(steps):
            states, actions, rewards,_,_=buffer.sample(batch_size)
            states = states.to(self.device)
            actions = actions.to(self.device)
            rewards = rewards.to(self.device)
            self.R_optimizer.zero_grad()
            R_rewards=self.R_net(states)
            R_rewards=R_rewards.gather(1,actions.unsqueeze(1)).squeeze(1)
            _loss=self.loss_fn(R_rewards, rewards)
            avg_loss += _loss.item()
            _loss.backward()
            torch.nn.utils.clip_grad_norm_(self.R_net.parameters(), max_norm=1.0)
            self.R_optimizer.step()
        return avg_loss/steps
    def copy_R_to_Q(self):
        self.Q_net.load_state_dict(self.R_net.state_dict())
    def calc_target(self,states,next_states,actions,dones):
        self.R_net.eval()
        self.R_net.requires_grad_(False)
        all_rewards=self.R_net(states)
        R_rewards=all_rewards.gather(1,actions.unsqueeze(1)).squeeze(1)
        all_next_qs=self.Q_net(next_states)
        next_qs=torch.max(all_next_qs,1)[0]
        targets=R_rewards+self.gamma*next_qs*(1.0-dones)
        return targets

    def train_Q_net(self,steps:int,buffer:ReplayBuffer,batch_size:int):
        if buffer.__len__() < batch_size:
            print("Warning:the length of buffer is too small")
        self.Q_net.requires_grad_(True)
        self.Q_net.train()
        avg_loss=0.0
        for _ in range(steps):
            states, actions, rewards,next_states,dones=buffer.sample(batch_size)
            states = states.to(self.device)
            actions = actions.to(self.device)
            dones=dones.to(self.device)
            self.Q_optimizer.zero_grad()
            all_Q_qs=self.Q_net(states)
            Q_qs=all_Q_qs.gather(1,actions.unsqueeze(1)).squeeze(1)
            targets=self.calc_target(states,next_states,actions,dones)
            _loss=self.loss_fn(Q_qs,targets)
            avg_loss += _loss.sum().item()/batch_size
            _loss.backward()
            torch.nn.utils.clip_grad_norm_(self.Q_net.parameters(), max_norm=1.0)
            self.Q_optimizer.step()
        return avg_loss/steps
    def test_Q_net(self,env,steps:int,epsilon:float=0.001):
        self.Q_net.eval()
        self.Q_net.requires_grad_(False)
        test_round=0
        test_rewards=0.0
        one_round_rewards=0.0
        current=env.reset()[0]
        is_in_a_game=True
        while test_round<steps:
            if not is_in_a_game:
                current=env.reset()[0]
                is_in_a_game=True
            states_tensor=torch.FloatTensor(current).to(self.device)
            if random.random()<epsilon:
                action=env.action_space.sample()
            else:
                with torch.no_grad():
                    action=self.Q_net(states_tensor).argmax().item()
            next_state, reward, done, truncated, info = env.step(action)
            one_round_rewards+=reward
            if done or truncated:
                is_in_a_game=False
                test_rewards+=one_round_rewards
                one_round_rewards=0.0
                test_round+=1
            else:
                current=next_state
        return test_rewards/steps
    def change_gamma(self,gamma:float,change_to:bool=True):
        if change_to:
            self.gamma=gamma
        else:
            self.gamma+=gamma