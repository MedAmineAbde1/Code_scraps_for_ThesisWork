import torch


class Rollout:

    def __init__(self):
        self.clear()

    def clear(self):
        self.states_visited = []
        self.actions_taken = []
        self.rewards = []
        self.log_probs_old = []
        self.values_visited = []
        self.dones = []
        self.deltas = []

    def add(
        self,
        state,
        action,
        reward,
        log_prob,
        value,
        done,
        delta
    ):
        self.states_visited.append(
            torch.as_tensor(state, dtype=torch.float32)
        )

        self.actions_taken.append(
            torch.as_tensor(action).detach().clone()
        )

        self.rewards.append(
            torch.as_tensor(reward, dtype=torch.float32).detach().clone()
        )

        self.log_probs_old.append(
            torch.as_tensor(log_prob, dtype=torch.float32).detach().clone()
        )

        self.values_visited.append(
            torch.as_tensor(value, dtype=torch.float32).detach().clone()
        )

        self.dones.append(
            torch.as_tensor(done, dtype=torch.bool)
        )

        self.deltas.append(
            torch.as_tensor(delta, dtype=torch.float32).detach().clone()
        )

    def get_data(self):
        return {
            "states_visited": torch.stack(self.states_visited),
            "actions_taken": torch.stack(self.actions_taken),
            "rewards": torch.stack(self.rewards),
            "log_probs_old": torch.stack(self.log_probs_old),
            "values_visited": torch.stack(self.values_visited),
            "dones": torch.stack(self.dones),
            "deltas": torch.stack(self.deltas),
        }

    @property
    def size(self):
        return sum(x.numel() for x in self.deltas)