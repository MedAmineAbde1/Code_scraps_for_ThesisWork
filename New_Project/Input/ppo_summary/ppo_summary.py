# make a simple fn to collect the implemented ppo data from agent gym

from rl.AgentGym import ppo
from rl import TrainingConfig

from pathlib import Path


def ppo_summary(ppo_obj, training_obj=None):

    # Extract attributes
    ppo_dict = vars(ppo_obj)

    training_obj = training_obj or TrainingConfig()
    training_details = vars(training_obj)

    summary = f"""
    =========================================
                 PPO SUMMARY
    =========================================

    Here are the following details that would
    be helpful for reward designing:

    PPO DETAILS:
    {ppo_dict}

    TRAINING DETAILS:
    {training_details}

    =========================================
    """

    TASK_DIR = Path(__file__).resolve().parent

    storage_file = TASK_DIR / "ppo_summary.txt"

    with open(storage_file, "w", encoding="utf-8") as file:
        file.write(summary)

    return summary

ppo_summary()