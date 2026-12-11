import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl import NetworkConfig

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
