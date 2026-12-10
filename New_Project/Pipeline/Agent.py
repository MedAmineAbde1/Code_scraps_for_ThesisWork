
import math as m
import numpy as np

import gymnasium as gym
import torch

import random 

from rl import ActorCritic,Policy_PPO ,PPO,Agent_PPO

from rl_reward_fns import reward_func_Human_Stand_v3

## I would uncomment everything after i organize the folder first 

# reward_func = reward_func_Human_Stand_v3 #import the reward function from the catalogue
# # also import 

# custom_obs = True
# custom_reward = False

# #env = gym.make("CartPole-v1")
# train_env = gym.make(env_id,)#render_mode = "human") 
# train_env = gym.wrappers.RecordEpisodeStatistics(train_env)
# #print(env.action_space)

# #/!\/!\ I think the wrapper would be put with the train func and not here /!\/!\

# ### space to plug in the reward function and observation function but how to ?

# # env = ObservationCustom(env, s2v_fn=my_s2v) # the function s2v is designed on a specific cell 
# # env = RewardCustom(env,reward_fn = my_reward) # the function reward is designed on a specific cell

# if custom_obs:
#     train_env = ObservationCustom(train_env,s2v=s2v_fn)
# if custom_reward:
#     train_env = RewardCustom(train_env,reward_fn = reward_func)


# ### Part to generate an env_vec from the base_env

# N_ENVS = 15

# vec_env = make_vec_env(train_env,n= N_ENVS)

# #### CartPole (discrete)
# # vec = gym.make_vec("CartPole-v1", num_envs=8, vectorization_mode="sync",
# #                   vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP})

# #### InvertedPendulum (continuous)
# #vec = gym.make_vec("InvertedPendulum-v5", num_envs=8, vectorization_mode="sync",
# #                   vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP})

# # sanity check: copies are independent
# obs, _ = vec_env.reset(seed=0)
# assert len({id(e.unwrapped) for e in vec_env.envs}) == N_ENVS, "sub-envs are not distinct"
# assert not np.allclose(obs[0], obs[1]), "sub-envs share the same RNG"

# print(obs.shape, vec_env.single_observation_space, vec_env.single_action_space)
# print("Action space:", train_env.action_space)
# print("Action low:", train_env.action_space.low)
# print("Action high:", train_env.action_space.high)

# #/!\/!\ I think the wrapper would be put with the train func and not here /!\/!\

# # ========================================================= 
# #  PPO AGENT 
# # ========================================================= 

# import configparser

# # Initialize the parser and read the file
# config = configparser.ConfigParser()
# config.read("config.ini")



# # Choose device
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# #device = torch.device("cpu")   # force CPU
# #device = torch.device("cuda")  # force CUDA



# print("Using ", device)

# #new
# #obs_norm = gym.wrappers.vector.NormalizeObservation(vec_env)
# #vec_env  = gym.wrappers.vector.NormalizeReward(obs_norm, gamma=0.99)
# #obs_rms  = obs_norm.obs_rms                                       # shared running stats

# import configparser

# # Initialize the parser and read the file
# config = configparser.ConfigParser()
# config.read("config.ini")

# # Access strings using dictionary-style brackets
# app_name = config["general"]["app_name"]
# host = config["server"]["host"]

# # Convert numbers and booleans using helper methods
# port = config.getint("server", "port")
# debug = config.getboolean("general", "debug_mode")

# hidden_dim  = config.getint("Network_Parameters","hidden_dim")
# action_mode = config["Network_Parameters"]["action_mode"]

# # agent (sizes from the spaces)
# n_features = train_env.observation_space.shape[0]
# action_dim = train_env.action_space.shape[0] # how to generalize this shit 
# net = ActorCritic( n_features=n_features, 
#                   action_dim=action_dim, 
#                   hidden_dim= hidden_dim, #128
#                   action_mode= action_mode #"continuous" 
#                   ).to(device)

# policy = Policy_PPO(net,state_to_vector_fn= lambda x:x )
# optimizer = torch.optim.Adam( net.parameters(), lr=3e-4 )



# ppo = PPO( 
#     optimizer=optimizer,
#     clip_epsilon=0.2, #0.2
#     gamma=0.99,  #0.9
#     lam=0.95, #0.95
#     cv=0.5, #0.5
#     ce=0.03, #0.01
#     n_epochs=10, #10
#     minibatch_size= 256 ) #256

# agent_gym = Agent_PPO( strategy=ppo, policy=policy )