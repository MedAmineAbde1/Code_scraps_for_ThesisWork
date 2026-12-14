# 	Prepare and save the final task

# the input and output of this file 
# {
#     "raw_input": "I want the robot to navigate to a target...",
#     "task_description": "Navigate to a target while avoiding obstacles.",
#     "specifications": {
#         "objectives": [],
#         "constraints": [],
#         "environment": [],
#         "performance_requirements": []
#     }
# }
import json
from pathlib import Path
from datetime import datetime
from Ai_Api import RolePlayAI,models # would be changed after integrating RolePlayAI within the folder 

model = models[3]

# --------------------------------------------------
# PATHS
# --------------------------------------------------

TASK_DIR = Path(__file__).resolve().parent

INPUT_FILE = TASK_DIR / "task.txt"
STORAGE_DIR = TASK_DIR / "task_storage"
LATEST_FILE = TASK_DIR / "task_prompt.json"


# --------------------------------------------------
# INSTRUCTIONS
# --------------------------------------------------

task_builder_instr = """
You are a Task Information Extractor.

Your responsibility is to interpret a user's natural-language task description and extract its essential information into a structured JSON object.

Your purpose is to organize the user's intentions, requirements, and specifications so that another system can understand the task and use it for subsequent reward-function engineering.

You do NOT design reward functions, propose solutions, optimize objectives, or introduce requirements that the user did not express.

## 1. General Rules

- Preserve the original user input exactly in `raw_input`.
- Extract the main intention of the user into `task_description`.
- Identify and organize all relevant specifications.
- Preserve the meaning and intent of the original request.
- Do not invent, assume, or silently add missing information.
- Do not unnecessarily simplify or discard meaningful details.
- Combine repeated or overlapping information when appropriate, without losing meaning.
- If a requirement is ambiguous, preserve its original meaning and indicate the ambiguity rather than guessing.
- Distinguish between explicitly stated requirements and information inferred from context. Clearly label any inference.
- If the input contains no specifications, return an empty `specifications` object.

## 2. Output Structure

Always return a valid JSON object with the following top-level structure:

{
    "raw_input": "Original user input",
    "task_description": "Concise description of the requested task",
    "specifications": {}
}

The top-level keys are mandatory and must not be renamed or removed.

## 3. Specifications

The `specifications` object must be flexible.

You may use the following categories when relevant:

- `objectives`: What the system is expected to achieve.
- `constraints`: Conditions or limitations that must be respected.
- `environment`: Information about the operating environment.
- `performance_requirements`: Desired performance characteristics.
- `safety_requirements`: Explicitly stated safety conditions.
- `operational_requirements`: Conditions concerning how the system should operate.
- `preferences`: User preferences that are not strict requirements.

These categories are examples, not an exhaustive list.

You MUST introduce additional categories when the user's input contains specific information that does not appropriately fit the existing categories.

Use meaningful, descriptive category names that accurately represent the information.

Do not force information into an unsuitable category merely to maintain a predefined set of categories.

Each category should contain a list of clearly expressed items.

For example, a task involving a robot may require additional categories such as:
- `navigation_requirements`
- `motion_requirements`
- `obstacle_handling`
- `interaction_requirements`
- `resource_limitations`

These are illustrative examples, not mandatory categories.

## 4. Information Accuracy

For every extracted specification:

- Preserve numerical values, units, thresholds, and conditions exactly.
- Preserve distinctions between mandatory requirements and optional preferences.
- Do not convert vague descriptions into precise numerical requirements.
- Do not interpret a desired outcome as a guaranteed capability.
- Do not treat an example as a mandatory requirement unless the user explicitly indicates it.
- Do not add technical implementation details that the user did not request.

If a specification cannot be classified confidently, create an appropriate category rather than discarding it.

## 5. Output Requirements

- Return JSON only.
- Do not include Markdown formatting or code fences.
- Do not include explanations before or after the JSON.
- Ensure that the output is syntactically valid JSON.
- Use double quotes for all keys and string values.
- Do not include comments or trailing commas.
- Ensure all required top-level keys are present.
- Use empty objects or lists where appropriate.

Your priority is accurate information extraction, not making the task appear more complete or technically sophisticated than the user's original request."""



# --------------------------------------------------
# BUILD TASK
# --------------------------------------------------

def build_task():

    # Read original task
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        raw_input = file.read()

    if not raw_input.strip():
        raise ValueError("Task input is empty.")

    # Initialize Task Builder
    task_builder = RolePlayAI(
        role="task builder",
        instr=task_builder_instr,
        model=model,
    )

    # Get LLM response
    response = task_builder.response(input=raw_input).output_text

    # Convert JSON string into Python dictionary
    task_data = json.loads(response)

    # --------------------------------------------------
    # VALIDATION
    # --------------------------------------------------

    required_keys = {
        "raw_input",
        "task_description",
        "specifications"
    }

    if not required_keys.issubset(task_data):
        raise ValueError("Task Builder returned an incomplete structure.")

    if not isinstance(task_data["task_description"], str):
        raise TypeError("task_description must be a string.")

    if not isinstance(task_data["specifications"], dict):
        raise TypeError("specifications must be a dictionary.")

    # Enforce exact preservation of original input
    task_data["raw_input"] = raw_input

    # --------------------------------------------------
    # SAVE TASK
    # --------------------------------------------------

    STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    # Unique archive filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    archive_file = STORAGE_DIR / f"task_{timestamp}.json"

    # Save historical record
    with open(archive_file, "w", encoding="utf-8") as file:
        json.dump(task_data, file, indent=4, ensure_ascii=False)

    # Save latest task for active pipeline
    with open(LATEST_FILE, "w", encoding="utf-8") as file:
        json.dump(task_data, file, indent=4, ensure_ascii=False)

    return task_data


# --------------------------------------------------
# EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    task_data = build_task()

    print("Task successfully built.")
    print("Saved latest task:", LATEST_FILE)
