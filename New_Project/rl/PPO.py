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

## Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

## GAE computing
def compute_gae(deltas, gamma=0.99, lam=0.95):
    """Compute GAE advantages from a list of TD residuals (deltas)"""
    advantages = torch.zeros(len(deltas))
    gae = torch.tensor(0.0)
    
    # Backward pass - this is the key
    for t in reversed(range(len(deltas))):
        gae = deltas[t] + gamma * lam * gae
        advantages[t] = gae
    
    return advantages


## Net
## Building Bricks

# ── BRICK 1: reusable block (your Block, kept exactly) ──────────────────
class Block(nn.Module):
    """A reusable residual-style chunk: linear → norm → activation"""
    def __init__(self, dim, activation=nn.ReLU):
        super().__init__()
        self.fc   = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.act  = activation()

    def forward(self, x):
        return self.act(self.norm(self.fc(x)))

# ── BRICK 2: shared body ─────────────────────────────────────────────────
class SharedBody(nn.Module):
    """
    Encodes the state φ(s) into a shared representation.
    Both actor and critic read from this.
    """
    def __init__(
        self,
        n_features: int,
        hidden_dim: int = 64,
        n_layers: int = 2,
        activation=nn.ReLU
    ):
        super().__init__()

        self.input_layer = nn.Linear(n_features, hidden_dim)

        layers = [
            self.input_layer,
            activation()
        ]

        for i in range(1, n_layers + 1):
            setattr(self, f"block{i}", Block(hidden_dim, activation))

        for i in range(1, n_layers + 1):
            layers.append(getattr(self, f"block{i}"))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# class SharedBody(nn.Module): # efficient version
#     def __init__(
#         self,
#         n_layers: int,
#         n_features: int,
#         hidden_dim: int = 64,
#         activation=nn.ReLU
#     ):
#         super().__init__()

#         self.network = nn.Sequential(
#             nn.Linear(n_features, hidden_dim),
#             activation(),
#             *[Block(hidden_dim, activation) for _ in range(n_layers)]
#         )

        
#vars() was useful here 



# ── BRICK 3: actor head ──────────────────────────────────────────────────
class ActorHead(nn.Module):
    """
    Takes shared body output → outputs a probability distribution over actions.
    π_θ(a|s) = softmax(W · h + b)
    """
    def __init__(self, hidden_dim: int, action_dim: int):
        super().__init__()
        self.head = nn.Linear(hidden_dim, action_dim)

    def forward(self, h):
        return F.softmax(self.head(h), dim=-1)   # shape: (action_dim,)

# added class for predicting and choosing the action in a continuous env
class GaussianActor(nn.Module):
    """
    Takes shared body output → outputs a Gaussian probability distribution over continuous actions.
    μ = W · h + b
    σ = exp(log_std)

    π_θ(a|s) = Normal(μ, σ)
    """
    def __init__(self, hidden_dim: int, action_dim: int):
            super().__init__()

            self.mean = nn.Linear(hidden_dim,action_dim)
            self.log_std = nn.Parameter(torch.zeros(action_dim))
    
    def forward(self, h):
        mean = self.mean(h)
        std = torch.exp(self.log_std)

        return torch.distributions.Normal(mean,std)


# ── BRICK 4: critic head ─────────────────────────────────────────────────
class CriticHead(nn.Module):
    """
    Takes shared body output → outputs a single scalar V(s).
    No activation — value can be any real number.
    """
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, h):
        return self.head(h).squeeze(-1)           # shape: scalar


# ── BRICK 5: full Actor-Critic network ───────────────────────────────────
class ActorCritic(nn.Module):
    """
    One network, two outputs:
        actor  → π_θ(a|s)   used for: action selection + policy loss
        critic → V_θ(s)     used for: GAE computation  + value loss
    """
    def __init__(self, 
                n_features: int,
                action_dim: int, 
                hidden_dim: int = 64,
                n_layers = 2,
                action_mode = "discrete"):
        super().__init__()
        self.action_mode = action_mode
        self.body   = SharedBody(n_features, hidden_dim,n_layers)
        self.critic = CriticHead(hidden_dim)
        if action_mode == "discrete":
            self.actor  = ActorHead(hidden_dim, action_dim)
        elif (action_mode== "continuous") or (action_mode == "Gauss"):
            self.actor  = GaussianActor(hidden_dim, action_dim)

        else: 
            raise ValueError(
                "actor_mode must be 'discrete' or 'continous'|'Gauss'"
            )

        self._init_weights()

    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)
        # small gain → initial policy near-uniform → more exploration
        nn.init.orthogonal_(self.critic.head.weight, gain=1.0)
        nn.init.constant_(self.critic.head.bias, 0.0)

        if self.action_mode == "discrete":

            nn.init.orthogonal_(self.actor.head.weight,gain=0.01)
            nn.init.constant_(self.actor.head.bias,0.0)
        else: # the case where gauß is needed
            nn.init.orthogonal_(self.actor.mean.weight,gain=0.01)
            nn.init.constant_(self.actor.mean.bias,0.0)


    def forward(self, x):
        h     = self.body(x)
        value = self.critic(h)   # V_θ(s)
        #probs = self.actor(h)    # π_θ(a|s)

        if self.action_mode == "discrete":

            probs = self.actor(h)    # π_θ(a|s)
            dist = torch.distributions.Categorical(probs)
        else : 
            dist = self.actor(h)    # π_θ(a|s)
        
        return dist, value

    def get_action(self, state_vec: np.ndarray):
        device=next(self.parameters()).device
        x = torch.tensor(state_vec,dtype=torch.float32, device = device)
        dist, value = self.forward(x)
        action = dist.sample()
        log_prob = dist.log_prob(action)

        if self.action_mode == "continuous":
            log_prob = log_prob.sum()

        if self.action_mode == "discrete":
            action = action.item()

        else:
            action = action.detach().cpu().numpy()

        return action, log_prob, value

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

        # ----- Convert rollout to tensors -----
        states = torch.as_tensor(
            rollout["states_visited"],
            dtype=torch.float32,
            device=device,
        )

        actions = rollout["actions_taken"].to(device)
        actions = actions.float() if continuous else actions.long()

        lp_old = rollout["log_probs_old"].to(device).detach()
        values = rollout["values_visited"].to(device).detach()
        deltas = rollout["deltas"].to(device)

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

### Policy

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



### Agent

# ════════════════════════════════════════════════════════════════════
#  BRICK 4 — AGENT
#  The self. Owns the policy (permanent). Borrows the strategy (swappable).
#  Contains no learning logic — purely coordinates the other bricks.
# ════════════════════════════════════════════════════════════════════
    
class Agent:

    def __init__(self, strategy: LearningStrategy, policy: Policy):
        self.policy   = policy    # permanent — never replaced
        self.strategy = strategy  # swappable — plug any algorithm in
        self.memory   = []        # full experience trace

    def act(self, state) -> str:
        """Ask the strategy what to do, passing the policy as context."""
        return self.policy.select_action(state)

    def learn(self, experience:dict): # experience = {"state": "A","action": "right","reward": 1,"next_state": "B","done": False}
        """Tell the strategy what happened; it writes into the policy."""
        

        self.strategy.update(self.policy, experience)
        self.memory.append((
            experience["state"].name, 
            experience["action"], 
            experience["reward"], 
            experience["next_state"].name, 
            experience["done"]
        ))

    def swap_strategy(self, new_strategy: LearningStrategy):
        """
        Replace the learning algorithm.
        The policy — and everything it has learned — is untouched.
        """
        self.strategy = new_strategy


class Agent_PPO(Agent):

    def __init__(self, strategy: PPO, policy: Policy_PPO):
        super().__init__(strategy, policy)

    def act(self, state):
        return self.policy.select_action(state)


    def learn(self, rollout):
        loss = self.strategy.update(self.policy, rollout)

        self.memory.append({
            "rollout_size": int(rollout["deltas"].numel()),
            "loss": float(loss),
        })

        return loss

    def value(self, state,device="cpu"):
        x = torch.as_tensor(
            self.policy.state_to_vector_fn(state),
            dtype=torch.float32,device=device
        )

        _, value = self.policy.net(x)
        return value
