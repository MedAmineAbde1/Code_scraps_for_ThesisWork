### Policy

import torch
import torch.nn as nn
from abc import ABC, abstractmethod

class Policy(ABC):
    @abstractmethod
    def select_action(self, state): pass
    @abstractmethod
    def action_distribution(self, state): pass
    @abstractmethod
    def snapshot(self): pass


class Policy_PPO(Policy):

    def __init__(self, network, actions=None,
                 state_to_vector_fn= lambda x: x):

        super().__init__()

        self.pi = {}
        self.net = network
        self.actions = actions
        self.state_to_vector_fn = state_to_vector_fn

    def select_action(self, state):

        x = self.state_to_vector_fn(state)

        action, log_prob, value = self.net.get_action(x)

        # Only discrete actions need index → environment action conversion
        if self.net.action_mode == "discrete":
            action = self.actions[action]

        return action, log_prob, value

    def action_distribution(self, state):

        x = torch.tensor(
            self.state_to_vector_fn(state),
            dtype=torch.float32
        )

        with torch.no_grad():
            dist, _ = self.net(x)

        return dist

    def snapshot(self):
        return self.net.state_dict()

