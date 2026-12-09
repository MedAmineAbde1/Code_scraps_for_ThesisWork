
import torch
from rl.policy import Policy,Policy_PPO
from rl.ppo import LearningStrategy, PPO
from rl import Rollout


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


    def learn(self, rollout:Rollout):
        loss = self.strategy.update(self.policy, rollout)

        self.memory.append({
            "rollout_size": rollout.size,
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
