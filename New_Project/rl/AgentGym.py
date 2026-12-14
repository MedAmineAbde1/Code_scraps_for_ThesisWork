### here , we are going to define the agent uploaded and used for the rl training 
from dataclasses import asdict
import torch
from rl import ActorCritic, Policy_PPO ,PPO , Agent_PPO
from rl import PPOConfig,NetworkConfig

# import the env from smwhere to extract the shape of obs&action dim 

# import the obs fn for how to encode the data in a the state vector phi , 
# but we would try to do it already to keep the implementation as simple as possible

#n_features = ....
#action_dim = ....


networkconfig = NetworkConfig()
ppoconfig = PPOConfig()

networkconfig = asdict(networkconfig)
ppoconfig = asdict(ppoconfig)

net = ActorCritic(**networkconfig)

policy = Policy_PPO( network= net,state_to_vector_fn= lambda x: x)
optimizer = torch.optim.Adam(net.parameters(), lr = 3e-4 )

ppo = PPO(optimizer=optimizer,**ppoconfig)

agent_gym = Agent_PPO(strategy= ppo , policy= policy)