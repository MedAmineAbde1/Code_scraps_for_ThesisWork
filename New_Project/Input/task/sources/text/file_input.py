
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_DIR))

from Pipeline.helper_functions import write_in_files, read_file

Parent_list = Path(__file__).resolve().parents

TEXT_DIR = Parent_list[0]
SOURCES_DIR = Parent_list[1]
TASK_DIR = Parent_list[2]

TASK_FILE = TASK_DIR / "task.txt"

file_path = Path(input("The file path of the task: ")).expanduser() 
#New_Project/Input/task/sources/text/library_tasks/task_dummy.txt

if not file_path.exists():
    raise FileNotFoundError(f"Task file not found: {file_path}")

task_data = read_file(file_name=file_path)

meta_data = """==================================================
TRANSCRIPTION METADATA
==================================================
Source: file from library_tasks

==================================================
Task_data
==================================================

"""

data = meta_data + task_data

write_in_files(TASK_FILE, data)