import gymnasium as gym
import numpy as np
import torch
from rl import Rollout,Agent_PPO


def training_GymEnv(
    env,
    agent:Agent_PPO,
    total_steps=1_000_000,
    rollout_length=128,
    options=None,
    device="cpu",
    obs_rms=None,
    anneal_lr=True,
    seed=None,
    log_interval=100,
):
    """
    Train PPO and store learning information in agent.memory.

    Returns:
        history: dictionary containing episode returns and lengths.
    """

    # =========================================================
    # 1. ENVIRONMENT
    # =========================================================

    owns_vec_env = not isinstance(env, gym.vector.VectorEnv)

    if owns_vec_env:
        envs = env if isinstance(env, (list, tuple)) else [env]

        vec_env = gym.vector.SyncVectorEnv(
            [lambda e=e: e for e in envs],
            autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
        )
    else:
        vec_env = env

    N = vec_env.num_envs
    T = rollout_length

    net = agent.policy.net
    optimizer = agent.strategy.optimizer
    gamma = agent.strategy.gamma

    lr0 = optimizer.param_groups[0]["lr"]

    space = vec_env.single_action_space
    discrete = isinstance(space, gym.spaces.Discrete)

    # =========================================================
    # 2. OBSERVATION NORMALIZATION
    # =========================================================

    def normalize_obs(x):
        x = np.asarray(x, dtype=np.float32)

        if obs_rms is None:
            return x

        return (
            (x - obs_rms.mean)
            / np.sqrt(obs_rms.var + 1e-8)
        ).astype(np.float32)

    # =========================================================
    # 3. RESET AND INITIALIZE HISTORY
    # =========================================================

    raw_obs, _ = vec_env.reset(
        seed=seed,
        options=options,
    )

    obs = normalize_obs(raw_obs)

    running_returns = np.zeros(N, dtype=np.float64)
    running_lengths = np.zeros(N, dtype=np.int64)

    history = {
        "episode_returns": [],
        "episode_lengths": [],
    }

    steps_done = 0
    update_count = 0

    # =========================================================
    # 4. TRAINING LOOP
    # =========================================================

    try:
        while steps_done < total_steps:

            # Learning-rate annealing
            if anneal_lr:
                frac = max(0.0, 1.0 - steps_done / total_steps)

                for group in optimizer.param_groups:
                    group["lr"] = lr0 * frac

            # Rollout buffers: time-major, shape (T, N, ...)
            # S, A, R, LP, V, D, DN = (
            #     [], [], [], [], [], [], []
            # )
            #new change:
            #Initialize Rollour
            rollout = Rollout()

            for _ in range(T):

                # -------------------------------------------------
                # 4.1 Select actions
                # -------------------------------------------------

                x = torch.as_tensor(
                    obs,
                    dtype=torch.float32,
                    device=device,
                )

                with torch.no_grad():
                    dist, value = net(x)

                    value = value.reshape(N)

                    action = dist.sample()
                    log_prob = dist.log_prob(action)

                    if log_prob.ndim > 1:
                        log_prob = log_prob.sum(dim=-1)

                raw = action.cpu().numpy()

                if discrete:
                    #new changes - maybe remove later
                    act = raw.astype(np.int64)
                else:
                    # new changes - maybe remove later
                    #act = np.clip(act.reshape(N, *space.shape),space.low,space.high,)

                    # Map Gaussian actions into [-1, 1]
                    bounded_action = np.tanh(raw)

                    # Scale to the environment's actual action bounds
                    low = space.low
                    high = space.high

                    act = low + (bounded_action + 1.0) * 0.5 * (high - low)

                    act = act.astype(space.dtype)

                # -------------------------------------------------
                # 4.2 Interact with environment
                # -------------------------------------------------

                next_raw_obs, reward, terminated, truncated, info = (
                    vec_env.step(act)
                )

                terminated = np.asarray(terminated, dtype=bool)
                truncated = np.asarray(truncated, dtype=bool)
                done = terminated | truncated

                reward = np.asarray(reward, dtype=np.float32)

                # -------------------------------------------------
                # 4.3 Record episode statistics
                # -------------------------------------------------

                running_returns += reward
                running_lengths += 1

                for i in np.where(done)[0]:
                    history["episode_returns"].append(
                        float(running_returns[i])
                    )

                    history["episode_lengths"].append(
                        int(running_lengths[i])
                    )

                    running_returns[i] = 0.0
                    running_lengths[i] = 0

                # -------------------------------------------------
                # 4.4 Recover final observations
                # -------------------------------------------------

                real_next_raw = np.array(
                    next_raw_obs,
                    copy=True,
                )

                final_key = next(
                    (
                        key for key in (
                            "final_obs",
                            "final_observation",
                        )
                        if key in info
                    ),
                    None,
                )

                if final_key is not None:
                    final_obs = info[final_key]
                    final_mask = info.get("_" + final_key, done)

                    for i in np.where(done)[0]:
                        if final_mask[i] and final_obs[i] is not None:
                            real_next_raw[i] = final_obs[i]

                real_next = normalize_obs(real_next_raw)
                next_obs = normalize_obs(next_raw_obs)

                # -------------------------------------------------
                # 4.5 Calculate TD residual
                # -------------------------------------------------

                with torch.no_grad():
                    _, next_value = net(
                        torch.as_tensor(
                            real_next,
                            dtype=torch.float32,
                            device=device,
                        )
                    )

                    next_value = next_value.reshape(N)

                    # True termination: no bootstrap.
                    # Truncation: bootstrap from the final state.
                    next_value = torch.where(
                        torch.as_tensor(
                            terminated,
                            dtype=torch.bool,
                            device=device,
                        ),
                        torch.zeros_like(next_value),
                        next_value,
                    )

                r = torch.as_tensor(
                    reward,
                    dtype=torch.float32,
                    device=device,
                )

                delta = r + gamma * next_value - value

                # -------------------------------------------------
                # 4.6 Store transition
                # -------------------------------------------------

                # S.append(obs.copy())
                # A.append(action)
                # R.append(r)
                # LP.append(log_prob)
                # V.append(value)
                # D.append(delta)
                # DN.append(done.copy())

                # new changes
                # Store transition
                rollout.add(
                    state=obs,
                    action=action,
                    reward=r,
                    log_prob=log_prob,
                    value=value,
                    done= done,
                    delta=delta,
                )

                obs = next_obs

            # =====================================================
            # 5. UPDATE PPO
            # =====================================================

            steps_done += N * T

            # rollout = {
            #     "states_visited": np.stack(S),
            #     "actions_taken": torch.stack(A),
            #     "rewards": torch.stack(R),
            #     "log_probs_old": torch.stack(LP),
            #     "values_visited": torch.stack(V),
            #     "deltas": torch.stack(D),
            #     "dones": np.stack(DN),
            # }

            loss = agent.learn(rollout)
            update_count += 1

            # =====================================================
            # 6. ADD TRAINING METRICS TO AGENT MEMORY
            # =====================================================

            record = agent.memory[-1]

            record["update"] = update_count
            record["env_steps"] = steps_done
            record["episodes"] = len(history["episode_returns"])
            record["learning_rate"] = optimizer.param_groups[0]["lr"]

            recent_returns = history["episode_returns"][-50:]

            record["mean_return"] = (
                float(np.mean(recent_returns))
                if recent_returns
                else float("nan")
            )

            record["mean_episode_length"] = (
                float(np.mean(history["episode_lengths"][-50:]))
                if history["episode_lengths"]
                else float("nan")
            )

            # =====================================================
            # 7. PRINT PROGRESS
            # =====================================================

            if update_count % log_interval == 0:
                print(
                    f"Steps: {steps_done}/{total_steps} | "
                    f"Updates: {update_count} | "
                    f"Episodes: {len(history['episode_returns'])} | "
                    f"Mean return: {record['mean_return']:.2f} | "
                    f"Loss: {float(loss):.4f}"
                )

    finally:
        if owns_vec_env:
            vec_env.close()

    print(
        f"\nTraining finished: "
        f"{steps_done} transitions, "
        f"{update_count} PPO updates, "
        f"{len(history['episode_returns'])} episodes."
    )

    return history