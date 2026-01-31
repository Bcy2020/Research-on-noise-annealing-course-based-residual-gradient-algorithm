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
        states = np.array(states, dtype=np.float32)
        actions = np.array(actions, dtype=np.int64)
        rewards = np.array(rewards, dtype=np.float32)
        next_states = np.array(next_states, dtype=np.float32)
        dones = np.array(dones, dtype=np.float32)
        weights = np.array(weights, dtype=np.float32)
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        weights = torch.FloatTensor(weights).to(self.device)
        return states, actions, rewards, next_states, dones, weights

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
            weight=1
            collected+=reward
            episode_done = done or truncated
            self.add(self.current, action, reward, next_state, episode_done,weight)
            if episode_done:
                self.current = env.reset()
                if isinstance(self.current, tuple):
                    self.current = self.current[0]
            else:
                self.current = next_state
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
        self.zeta=0.0
    def copy_R_to_Q(self):
        self.Q_net.load_state_dict(self.R_net.state_dict())
    def calc_target(self, states, next_states, actions, dones, weights, rewards):
        """
        Compute the mixed target used for the residual gradient update.

        The target is a convex combination of the frozen noise network output and
        the standard TD target. When zeta = 0 we fit only the random base R;
        when zeta = 1 we fit the TD target (reward + gamma * max Q').

        Note: weights are accepted for API compatibility but not used here; 
        they should be applied when computing the loss in train_Q_net.
        """
        # R_net is frozen (no grad)
        with torch.no_grad():
            all_rewards = self.R_net(states)
            R_rewards = all_rewards.gather(1, actions.unsqueeze(1)).squeeze(1)

        # next_qs has gradients through Q_net for residual gradient
        all_next_qs = self.Q_net(next_states)
        next_qs = torch.max(all_next_qs, 1)[0]
        bootstrap = next_qs * (1.0 - dones)

        # Mix noise reward and TD target according to zeta
        target_td = rewards + self.gamma * bootstrap
        targets = (1.0 - self.zeta) * R_rewards + self.zeta * target_td
        return targets

    def train_Q_net(self, steps: int, buffer: ReplayBuffer, batch_size: int):
        """
        Train the Q network for a number of gradient steps using residual gradient targets.

        Modifications:
        - Gamma contribution is scaled by zeta inside calc_target.
        - Importance weights are applied to the squared TD error rather than both
          prediction and target, avoiding weight^2 scaling.
        """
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
            all_Q_qs = self.Q_net(states)
            Q_sa = all_Q_qs.gather(1, actions.unsqueeze(1)).squeeze(1)
            targets = self.calc_target(states, next_states, actions, dones, weights, rewards)
            # TD error
            td = Q_sa - targets
            # Weighted MSE loss (weights are not squared)
            loss = (weights * td.pow(2)).mean()
            total_loss += loss.item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.Q_net.parameters(), max_norm=1.0)
            self.Q_optimizer.step()
        # Return average loss per gradient step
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
    def _vedio(self,env,name):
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