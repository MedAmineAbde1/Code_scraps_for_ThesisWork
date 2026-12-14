
from openai import OpenAI
import json


with open("Scrap_Notebooks/token.json") as file:
    data = json.load(file)

api_key = data["keys"]["test_key_1"]


client = OpenAI(api_key=api_key)

model_1 = "gpt-6.3-astra" # good for hard projects
model_2 = "gpt-6.2-sol" # good for coding
model_3 = "gpt-6.1-terra" # fast and efficient
model_4 = "gpt-6-luna" # good for high volume tasks 
model_mini = "gpt-5-mini"

models = [model_1,model_2, model_3 , model_4 , model_mini]

class RolePlayAI:

    def __init__(
        self,
        role,
        instr,
        model="YOUR_MODEL",
        vs=None,
        api_config=None
    ):
        """
        Initialize a specialized AI agent.

        Parameters:
            role:
                Name or purpose of the AI agent.

            instr:
                Instructions defining the agent's behavior.

            model:
                OpenAI model used for API calls.

            vs:
                Optional Vector Store ID or list of IDs.
                Used to give the AI access to external knowledge.

            api_config:
                Dictionary containing default Responses API parameters.
                Example: temperature, max_output_tokens, reasoning, etc.
        """

        self.role = role
        self.instruction = instr
        self.model = model
        self.vs = vs

        # Store additional API parameters.
        # These will be applied to every request unless overridden.
        self.api_config = api_config or {}


    def response(
        self,
        input,
        tools=None,
        tool_choice=None,
        **kwargs
    ):
        """
        Send a prompt to the OpenAI Responses API.

        Parameters:
            input:
                The actual prompt or conversation input.

            tools:
                Optional list of tools available to the AI.
                Example: function calling or web search.

            tool_choice:
                Controls how the model uses available tools.
                Examples: "auto", "none", "required".

            **kwargs:
                Additional Responses API parameters.
                These override the default api_config parameters.

        Returns:
            The complete OpenAI Response object.
        """

        # --------------------------------------------------
        # 1. Build the basic API configuration
        # --------------------------------------------------

        # Start with the default parameters defined during initialization.
        params = self.api_config.copy()

        # Add the agent's core configuration.
        # These values define which AI is making the request.
        params.update({
            "model": self.model,
            "instructions": self.instruction,
            "input": input
        })


        # --------------------------------------------------
        # 2. Configure tools and Vector Store access
        # --------------------------------------------------

        # Start with the custom tools provided for this request.
        active_tools = list(tools or [])

        # If Vector Stores are configured, add file_search.
        if self.vs:

            # Allow either one Vector Store ID or multiple IDs.
            vector_store_ids = (
                [self.vs]
                if isinstance(self.vs, str)
                else self.vs
            )

            active_tools.append({
                "type": "file_search",
                "vector_store_ids": vector_store_ids
            })

        # Only include tools if at least one is configured.
        if active_tools:
            params["tools"] = active_tools

            # Configure tool selection.
            if tool_choice is not None:
                params["tool_choice"] = tool_choice


        # --------------------------------------------------
        # 3. Apply request-specific parameters
        # --------------------------------------------------

        # kwargs allows additional API parameters without
        # having to modify the class itself.
        #
        # These parameters override the defaults in api_config.
        params.update(kwargs)


        # --------------------------------------------------
        # 4. Execute the API request
        # --------------------------------------------------

        response = client.responses.create(**params)

        return response