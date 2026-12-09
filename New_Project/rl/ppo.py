import math as m
import numpy as np
import random 
import stable_baselines3 as sb3
import copy
import gymnasium as gym
from gymnasium.vector import SyncVectorEnv, AutoresetMode
import gymnasium_robotics
import torch
import torch.nn as nn
import torch.nn.functional as F
import random 
from abc import ABC, abstractmethod


# ── BRICK 6: your custom loss (kept from your code) ──────────────────────
class MyLoss(nn.Module):
    """MSE loss — used for critic: (V(s) - y_t)²"""
    def forward(self, y_pred, y_true):
        return ((y_pred - y_true) ** 2).mean()

class Loss(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, *args, **kwargs):
        raise NotImplementedError

class Loss_Entropy(Loss):
    """Entropy encourages exploration."""
    def forward(self, dist) -> torch.Tensor:
        return dist.entropy().mean()


class Loss_Critic(Loss):
    """L_V = (V(s) - y)²"""
    def forward(
        self,
        v_pred: torch.Tensor,
        v_target: torch.Tensor
    ) -> torch.Tensor:

        return F.mse_loss(v_pred, v_target)


class Loss_Actor(Loss):
    """L_pi = -ρ·A — PPO clipped policy gradient"""

    def __init__(self, clip_epsilon=0.2):
        super().__init__()
        self.eps = clip_epsilon

    def forward(
        self,
        log_prob_new: torch.Tensor,
        log_prob_old: torch.Tensor,
        advantage: torch.Tensor
    ) -> torch.Tensor:

        # ρ = π_new / π_old
        rho = torch.exp(log_prob_new - log_prob_old)

        clipped = torch.clamp(
            rho,
            1 - self.eps,
            1 + self.eps
        )

        # PPO clipped objective
        L_clip = torch.min(
            rho * advantage,
            clipped * advantage
        )

        return -L_clip.mean()


class Loss_PPO(Loss):

    def __init__(self, cv=0.5, ce=0.01, clip_epsilon=0.2):
        super().__init__()

        self.cv = cv
        self.ce = ce

        self.L_pi = Loss_Actor(clip_epsilon)
        self.L_v = Loss_Critic()

    def forward(
        self,
        log_prob_new,
        log_prob_old,
        advantage,
        v_pred,
        v_target,
        entropy
    ):
        actor_loss = self.L_pi(
            log_prob_new,
            log_prob_old,
            advantage
        )

        critic_loss = self.L_v(
            v_pred,
            v_target
        )

        return (
            actor_loss
            + self.cv * critic_loss
            - self.ce * entropy
        )

### learning strategy (for improvement and update)

class LearningStrategy(ABC):
    @abstractmethod
    def update(self, policy, experience): pass
    @abstractmethod
    def snapshot(self): pass


class PPO(LearningStrategy):
    def __init__(
        self,
        optimizer,
        clip_epsilon: float = 0.2,
        cv: float = 0.5,
        ce: float = 0.01,
        gamma: float = 0.99,
        lam: float = 0.95,
        n_epochs: int = 1,
        minibatch_size = 256
    ):
        self.optimizer = optimizer
        self.clip_epsilon = clip_epsilon
        self.cv = cv
        self.ce = ce
        self.gamma = gamma
        self.lam = lam
        self.n_epochs = n_epochs
        self.loss_fn = Loss_PPO(cv=cv, ce=ce, clip_epsilon=clip_epsilon)
        self.minibatch_size = minibatch_size

    def compute_gae(self, deltas, dones, gamma=None, lam=None):
        gamma = gamma if gamma is not None else self.gamma
        lam = lam if lam is not None else self.lam

        # Shapes: (T, N)
        T, N = deltas.shape
        device = deltas.device

        advantages = torch.zeros_like(deltas)
        gae = torch.zeros(N, device=device)

        for t in reversed(range(T)):
            gae = deltas[t] + gamma * lam * gae * (~dones[t]).float()
            advantages[t] = gae

        return advantages

    def update(self, policy, rollout):
        if policy.net.action_mode == "discrete":
            return self._update_discrete(policy, rollout)
        elif policy.net.action_mode == "continuous":
            return self._update_continuous(policy, rollout)
        else:
            raise ValueError(f"Unknown action mode: {policy.net.action_mode}")

    def _update_discrete(self, policy, rollout):
        return self._update_common(policy, rollout, continuous=False)

    def _update_continuous(self, policy, rollout):
        return self._update_common(policy, rollout, continuous=True)

    def _update_common(self, policy, rollout, continuous: bool):
        device = next(policy.net.parameters()).device

        
        # ----- Convert rollout data to tensors -----

        states = torch.as_tensor(
            rollout["states_visited"],
            dtype=torch.float32,
            device=device,
        )

        actions = torch.as_tensor(
            rollout["actions_taken"],
            device=device,
        )

        actions = actions.float() if continuous else actions.long()

        lp_old = torch.as_tensor(
            rollout["log_probs_old"],
            dtype=torch.float32,
            device=device,
        ).detach()

        values = torch.as_tensor(
            rollout["values_visited"],
            dtype=torch.float32,
            device=device,
        ).detach()

        deltas = torch.as_tensor(
            rollout["deltas"],
            dtype=torch.float32,
            device=device,
        )

        dones = torch.as_tensor(
            rollout["dones"],
            dtype=torch.bool,
            device=device,
        )

        # ----- Calculate GAE separately per environment -----
        A = self.compute_gae(deltas, dones)

        returns = (A + values).detach()

        # ----- Flatten (T, N, ...) into (T*N, ...) -----
        A = A.reshape(-1)
        returns = returns.reshape(-1)

        states = states.reshape(-1, *states.shape[2:])
        actions = actions.reshape(-1, *actions.shape[2:])

        lp_old = lp_old.reshape(-1)
        values = values.reshape(-1)

        # ----- Normalize advantages -----
        A = (A - A.mean()) / (A.std() + 1e-8)

        # ----- PPO minibatch updates -----
        B = states.shape[0]
        mb = getattr(self, "minibatch_size", 256)

        total_loss = 0.0
        n_updates = 0

        for _ in range(self.n_epochs):
            perm = torch.randperm(B, device=device)

            for start in range(0, B, mb):
                idx = perm[start:start + mb]

                dist, value = policy.net(states[idx])
                value = value.squeeze(-1)

                if continuous:
                    log_prob = dist.log_prob(actions[idx]).sum(-1)
                    entropy = dist.entropy().sum(-1).mean()
                else:
                    log_prob = dist.log_prob(actions[idx])
                    entropy = dist.entropy().mean()

                loss = self.loss_fn(
                    log_prob,
                    lp_old[idx],
                    A[idx],
                    value,
                    returns[idx],
                    entropy,
                )

                self.optimizer.zero_grad()
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    policy.net.parameters(),
                    max_norm=0.5,
                )

                self.optimizer.step()

                total_loss += loss.item()
                n_updates += 1

        return total_loss / max(n_updates, 1)

    
    def snapshot(self):
        return {
            "gamma": self.gamma,
            "lam": self.lam,
            "clip_epsilon": self.clip_epsilon,
            "cv": self.cv,
            "ce": self.ce,
            "lr": self.optimizer.param_groups[0]["lr"],
        }
