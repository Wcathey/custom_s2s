from dataclasses import dataclass, field


@dataclass
class GeminiApiLanguageModelHandlerArguments:
    gemini_api_model_name: str = field(
        default="gemma-3-27b-it",
        metadata={
            "help": "The Gemini model to use. Options: 'gemini-1.5-pro', 'gemini-1.5-flash', 'gemini-pro'. Default is 'gemma-3-27b-it'."
        },
    )
    gemini_api_user_role: str = field(
        default="user",
        metadata={
            "help": "Role assigned to the user in the chat context. Default is 'user'."
        },
    )
    gemini_api_init_chat_role: str = field(
        default="system",
        metadata={
            "help": "Initial role for setting up the chat context. Default is 'system'."
        },
    )
    gemini_api_init_chat_prompt: str = field(
        default="You are a helpful and friendly AI assistant. You are polite, respectful, and aim to provide concise responses of less than 20 words.",
        metadata={
            "help": "The initial chat prompt to establish context for the language model."
        },
    )
    gemini_api_chat_size: int = field(
        default=2,
        metadata={
            "help": "Number of interactions assistant-user to keep for the chat. None for no limitations."
        },
    )
    gemini_api_api_key: str = field(
        default=None,
        metadata={
            "help": "Gemini API key. If not provided, will use GEMINI_API_KEY environment variable."
        },
    )
    gemini_api_stream: bool = field(
        default=False,
        metadata={
            "help": "Whether to use streaming responses. Default is False."
        },
    )
    gemini_api_temperature: float = field(
        default=0.7,
        metadata={
            "help": "Temperature for response generation (0.0 to 1.0). Higher values make output more random. Default is 0.7."
        },
    )
    gemini_api_max_output_tokens: int = field(
        default=1024,
        metadata={
            "help": "Maximum number of tokens in the response. Default is 1024."
        },
    )