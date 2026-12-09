import os
from dotenv import load_dotenv
import json
from pathlib import Path
from gymnasium.vector import SyncVectorEnv, AutoresetMode
import copy

# can the following function maybe used for creating and storung the reward functions as a log lol . 
from datetime import datetime



def write_in_files(filename,content,store = False):
    with open(filename,"w",encoding="utf-8") as file:
        file.write(content)
    if store :
        time_t = datetime.today().ctime()
        with open("Project/RewardCatalogue.py","a",encoding="utf-8") as f:
            f.write(f"\n\n# Source: {filename} at time : {time_t} \n")
            f.write(content)
            f.write("\n")


def read_file(file_name):
    #need to add the parth of path to improve this func
    with open(file_name,"r") as f:
        data_code = f.read()
    return data_code
    
def write_json(filename,content):
    with open(f"{filename}.json", "w") as f:
            json.dump(content, f, indent=4)

def read_json(filename):
    with open(f"{filename}.json", "r") as f:
        file_dict = json.load(f)

    return file_dict


def save_rec(rec):
    folder = Path(f"Project/Experiments/{rec['experiment_id']}")
    folder.mkdir(parents=True, exist_ok=True)
    write_json(filename=str(folder / "context"), content=rec)


def make_vec_env(base_env, n, **extra):

    template = copy.deepcopy(base_env) # pristine snapshot; fails here if not copyable

    def clone(): return copy.deepcopy(template) # each sub-env gets its own copy

    return SyncVectorEnv([clone]*n,autoreset_mode=AutoresetMode.SAME_STEP, **extra)


