from dataclasses import dataclass,field


@dataclass
class NetworkConfig:
    n_features: int = 4       # To be changed before initialization
    action_dim: int = 2       # To be changed before initialization
    hidden_dim: int = 64
    action_mode: str = "continuous"  # "continuous" or "discrete"


@dataclass
class PPOConfig:
    # Optimizer is defined before the PPO class is initialized.

    clip_epsilon: float = 0.2
    gamma: float = 0.99
    lam: float = 0.95

    cv: float = 0.5
    ce: float = 0.03

    n_epochs: int = 10
    minibatch_size: int = 256


@dataclass
class TrainingConfig:
    total_steps: int = 1_000_000
    rollout_length: int = 512

    seed: int = 0
    log_interval: int = 100

@dataclass
class RLConfig:
    network : NetworkConfig = field(default_factory=NetworkConfig)
    ppo : PPOConfig = field(default_factory=PPOConfig)
    training : TrainingConfig = field(default_factory=TrainingConfig)

# in case i wanted to overrride the values
config = RLConfig(
    network=NetworkConfig(
        n_features=4,
        action_dim=2,
        action_mode="continuous",
        hidden_dim=128
    ),

    ppo=PPOConfig(
        gamma=0.99,
        n_epochs=10
    ),

    training=TrainingConfig(
        total_steps=500_000,
        rollout_length=256
    )
)