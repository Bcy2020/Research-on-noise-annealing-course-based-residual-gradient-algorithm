from torch._C import device
import os
from scRL import ReplayBuffer,scRL
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import gymnasium as gym

buffer=ReplayBuffer(100000)
scRL_net=scRL(nn.Sequential(
    nn.Linear(8,256),
    nn.LeakyReLU(0.05),
    nn.Linear(256,256),
    nn.LeakyReLU(0.05),
    nn.Linear(256,256),
    nn.LeakyReLU(0.05),
    nn.Linear(256,4)
))
env=gym.make("LunarLander-v3")
epsilon=0.9
buffer.collect_experience(env,scRL_net.R_net,0.5,2000)
gamma=0
total=10000
x=[]
y=[]
f=True
zeta=0.0
i=0
while gamma<0.98:
    if f and zeta<=1.0:
        zeta+=0.0015
        scRL_net.change_zeta(zeta)
        loss=scRL_net.train_Q_net(100,buffer,256)
        total+=100
        f=not f
    else:
        gamma+=0.001
        epsilon-=0.0006
        scRL_net.change_gamma(gamma)
        loss = scRL_net.train_Q_net(100, buffer, 256)
        total += 100
        f=not f
        if int(gamma * 1000) % 10 == 0:
            buffer.collect_experience(env, scRL_net.Q_net, epsilon, 2000)
            print("gamma:", gamma)
            print("zeta:", zeta)
            print("avg_loss:", loss)
            print("epsilon:", epsilon)
            print("total_step:", total)
            test = scRL_net.test_Q_net(env, 16)
            print("avg_reward:", test)
            x.append(total)
            y.append(test)

final=[]
for _ in range(10):
    final.append(scRL_net.test_Q_net(env,1))
print("final_reward:",final)
plt.legend()
plt.plot(x,y)
plt.savefig("1.png")
plt.show()