# Here as a dashboard for developping the customable reward

import inspect
import gymnasium as gym
from gymnasium import spaces
import numpy as np

### custom obs
class ObservationCustom(gym.ObservationWrapper):

    def __init__(self, env, s2v):

        super().__init__(env)

        self.s2v = s2v

        # Determine size of the new observation
        example = self.s2v(env.observation_space.sample())

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=example.shape,
            dtype=np.float32
        )

    def observation(self, obs):

        return self.s2v(obs).astype(np.float32)

### custom reward

class RewardCustom(gym.Wrapper):
    """
    reward_fn can take any subset of these argument names (or **kwargs for all):
    obs, action, next_obs, reward, terminated, truncated, info, env
    """
    def __init__(self, env, reward_fn):
        super().__init__(env)
        self.reward_fn = reward_fn
        params = inspect.signature(reward_fn).parameters
        self._takes_all = any(p.kind == p.VAR_KEYWORD for p in params.values())
        self._params = set(params)
        self._obs = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._obs = obs
        return obs, info

    def step(self, action):
        u = self.env.unwrapped
        state = getattr(u, "state",None) # None for envs without .state

        next_obs, reward, terminated, truncated, info = self.env.step(action)

        next_state = getattr(u, "state",None)

        ctx = dict(
            state=state,
            action=action,
            next_state=next_state,
            obs=self._obs,
            next_obs=next_obs,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info=info,
            env=u,
        )

        kwargs = (
            ctx if self._takes_all
            else {k: v for k, v in ctx.items() if k in self._params}
        )

        info["original_reward"] = reward

        new_reward = float(self.reward_fn(**kwargs))

        self._obs = next_obs

        return next_obs, new_reward, terminated, truncated, info