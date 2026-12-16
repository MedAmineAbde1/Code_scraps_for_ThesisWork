# collect task description from terminal 

from pathlib import Path
from datetime import datetime


TEXT_DIR = Path(__file__).resolve().parent
TASK_DIR = TEXT_DIR.parents[1]

TASK_FILE = TASK_DIR / "task.txt"
LIBRARY_DIR = TEXT_DIR / "library_tasks"


def get_task():

    print("\n" + "=" * 50)
    print("TASK INPUT")
    print("=" * 50)

    print("Enter your task below.")
    print("Write END on a separate line when finished.\n")

    lines = []

    while True:
        try:
            line = input()
        except EOFError:
            break

        if line.strip() == "END":
            break

        lines.append(line)

    task_data = "\n".join(lines).strip()

    if not task_data:
        raise ValueError("No task was provided.")

    return task_data


def save_task(task_data):

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)

    archive_file = LIBRARY_DIR / f"{timestamp}.txt"

    metadata = f"""==================================================
TASK METADATA
==================================================
Source: text_terminal
Timestamp: {timestamp}

==================================================
Task_data
==================================================

"""

    archive_file.write_text(task_data, encoding="utf-8")

    TASK_FILE.write_text(
        metadata + task_data,
        encoding="utf-8"
    )

    print("\n" + "=" * 50)
    print("TASK RECORDED SUCCESSFULLY")
    print("=" * 50)

    print(f"\nArchived: {archive_file}")
    print(f"Active task: {TASK_FILE}")


if __name__ == "__main__":

    try:
        task_data = get_task()
        save_task(task_data)

    except (ValueError, OSError) as e:
        print(f"\nError: {e}")