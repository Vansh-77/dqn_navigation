import torch
import torch.nn as nn


class DQN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1,16,3,padding=1),
            nn.ReLU(),
            nn.Conv2d(16,32,3,padding=1),
            nn.ReLU()         
        )
        self.linear = nn.Sequential(
            nn.Flatten(),
            nn.Linear(36*32,512),
            nn.ReLU(),
            nn.Linear(512,512),
            nn.ReLU(),
            nn.Linear(512,128),
            nn.ReLU(),
            nn.Linear(128,4)
        )
        
    def forward(self, x):
        x = self.conv(x)
        x = self.linear(x)
        return x
    