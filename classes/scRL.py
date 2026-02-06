import copy
import random
from collections import deque
from gymnasium.wrappers import RecordVideo
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class ReplayBuffer:
    def __init__(self, capacity: int, device="cpu"):  # 新增device参数，默认cpu
        self.cap = capacity
        self.buffer = deque(maxlen=capacity)
        self.device = device  # 保存device属性

    def add(self, state, action, reward, next_state, done,weight):
        self.buffer.append((state, action, reward, next_state, done,weight))

    def sample(self, batch_size: int):
        if batch_size > len(self.buffer):
            return None
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones ,weights= zip(*batch)
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        weights = torch.FloatTensor(weights).to(self.device)
        return states, actions, rewards, next_states, dones, weights

    def collect_experience_a_episode(self,env,Q_net,epsilon:float):
        collected = 0
        episode_done = False
        current = env.start()
        while not episode_done:
            state_tensor = torch.FloatTensor(current).unsqueeze(0).to(self.device)
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    action = torch.argmax(Q_net(state_tensor)).item()
            next_state, reward, done, truncated, info = env.step(action)
            weight = 1
            collected+=1
            episode_done = done or truncated
            self.add(self.current, action, reward, next_state, episode_done, weight)
        return collected

    def __len__(self):
        return len(self.buffer)

class NACDQN:
    def __init__(self,Q_net,Q_lr=1e-3,device="cpu"):
        self.Q_net = Q_net.to(device)
        self.R_net=copy.deepcopy(self.Q_net)
        self.Q_lr = Q_lr
        self.device = device
        self.Q_optimizer = optim.Adam(self.Q_net.parameters(), lr=Q_lr)
        self.loss_fn=nn.MSELoss()
        self.gamma=0.0
        self.zeta=0.0
    def init(self,mean:float=0.0,std:float=0.01):
        for name, param in self.R_net.named_parameters():
            if "weight" in name:
                nn.init.normal_(param, mean=mean, std=std)
            elif "bias" in name:
                nn.init.constant_(param, 0)
        self.copy_R_to_Q()
    def copy_R_to_Q(self):
        self.Q_net.load_state_dict(self.R_net.state_dict())
    def calc_target(self, states, next_states, actions, dones, rewards):
        with torch.no_grad():
            all_rewards = self.R_net(states)
            R_rewards = all_rewards.gather(1, actions.unsqueeze(1)).squeeze(1)
            all_next_qs = self.Q_net(next_states).detach()
            next_qs = torch.max(all_next_qs, 1)[0]
            bootstrap = next_qs * (1.0 - dones)
            targets = (1.0 - self.zeta) * R_rewards + self.zeta * rewards + self.gamma * bootstrap
        return targets

    def train_Q_net(self, steps: int, buffer: ReplayBuffer, batch_size: int):
        if buffer.__len__() < batch_size:
            print("Warning: the length of buffer is too small")
        self.Q_net.requires_grad_(True)
        self.Q_net.train()
        total_loss = 0.0
        for _ in range(steps):
            batch = buffer.sample(batch_size)
            if batch is None:
                continue
            states, actions, rewards, next_states, dones, weights = batch
            states = states.to(self.device)
            actions = actions.to(self.device)
            rewards = rewards.to(self.device)
            next_states = next_states.to(self.device)
            dones = dones.to(self.device)
            weights = weights.to(self.device)
            self.Q_optimizer.zero_grad()
            with torch.no_grad():
                targets = self.calc_target(states, next_states, actions, dones, rewards)
            all_Q_qs = self.Q_net(states)
            Q_sa = all_Q_qs.gather(1, actions.unsqueeze(1)).squeeze(1)
            td = Q_sa - targets
            loss = (weights * td.pow(2)).mean()
            total_loss += loss.item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.Q_net.parameters(), max_norm=1.0)
            self.Q_optimizer.step()
        return total_loss / float(max(steps, 1))
    def test_Q_net(self,env,steps:int,epsilon:float=0.0):
        self.Q_net.eval()
        self.Q_net.requires_grad_(False)
        test_round=0
        one_round_rewards=0.0
        current=env.reset()[0]
        rewards=[]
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
                rewards.append(one_round_rewards)
                one_round_rewards=0.0
                test_round+=1
            else:
                current=next_state
        tmp=np.array(rewards)
        return tmp.mean(),tmp.std()
    def change_gamma(self,gamma:float,change_to:bool=True):
        if change_to:
            self.gamma=gamma
        else:
            self.gamma+=gamma
    def get_vedio(self,env,name):
        tmp=RecordVideo(
            env,
            video_folder="./video",
            name_prefix=name,
            episode_trigger=lambda x: x % 5 == 0
        )
        obs, info = tmp.reset()
        terminated, truncated = False, False
        total_reward = 0
        while not (terminated or truncated):
            obs_tmp=torch.FloatTensor(obs).to(self.device)
            action = self.Q_net(obs_tmp).argmax().item()
            obs, reward, terminated, truncated, info = tmp.step(action)
            total_reward += reward
        tmp.close()

class DQN:
    def __init__(self,Q_net,Q_lr=1e-3,gamma:float=0.95,device="cpu"):
        self.Q_net = Q_net.to(device)
        self.Q_lr = Q_lr
        self.device = device
        self.Q_optimizer = optim.Adam(self.Q_net.parameters(), lr=Q_lr)
        self.loss_fn=nn.MSELoss()
        self.gamma=gamma
    def init(self,mean:float=0.0,std:float=0.01):
        for name, param in self.Q_net.named_parameters():
            if "weight" in name:
                nn.init.normal_(param, mean=mean, std=std)
            elif "bias" in name:
                nn.init.constant_(param, 0)
    def calc_target(self, next_states, dones, rewards):
        with torch.no_grad():
            all_next_qs = self.Q_net(next_states).detach()
            next_qs = torch.max(all_next_qs, 1)[0]
            bootstrap = next_qs * (1.0 - dones)
            targets = rewards + self.gamma * bootstrap
        return targets

    def train_Q_net(self, steps: int, buffer: ReplayBuffer, batch_size: int):
        if buffer.__len__() < batch_size:
            print("Warning: the length of buffer is too small")
        self.Q_net.requires_grad_(True)
        self.Q_net.train()
        total_loss = 0.0
        for _ in range(steps):
            batch = buffer.sample(batch_size)
            if batch is None:
                continue
            states, actions, rewards, next_states, dones, weights = batch
            rewards = rewards.to(self.device)
            next_states = next_states.to(self.device)
            dones = dones.to(self.device)
            weights = weights.to(self.device)
            self.Q_optimizer.zero_grad()
            all_Q_qs = self.Q_net(states)
            Q_sa = all_Q_qs.gather(1, actions.unsqueeze(1)).squeeze(1)
            targets = self.calc_target(next_states,dones, rewards)
            td = Q_sa - targets
            loss = (weights * td.pow(2)).mean()
            total_loss += loss.item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.Q_net.parameters(), max_norm=1.0)
            self.Q_optimizer.step()
        return total_loss / float(max(steps, 1))
    def test_Q_net(self,env,steps:int,epsilon:float=0.0):
        self.Q_net.eval()
        self.Q_net.requires_grad_(False)
        test_round=0
        one_round_rewards=0.0
        current=env.reset()[0]
        rewards=[]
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
                rewards.append(one_round_rewards)
                one_round_rewards=0.0
                test_round+=1
            else:
                current=next_state
        tmp=np.array(rewards)
        return tmp.mean(),tmp.std()
    def get_vedio(self,env,name):
        tmp=RecordVideo(
            env,
            video_folder="./video",
            name_prefix=name,
            episode_trigger=lambda x: x % 5 == 0
        )
        obs, info = tmp.reset()
        terminated, truncated = False, False
        total_reward = 0
        while not (terminated or truncated):
            obs_tmp=torch.FloatTensor(obs).to(self.device)
            action = self.Q_net(obs_tmp).argmax().item()
            obs, reward, terminated, truncated, info = tmp.step(action)
            total_reward += reward
        tmp.close()