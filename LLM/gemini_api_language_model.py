import logging
import time
import os
from dotenv import load_dotenv

from nltk import sent_tokenize
from rich.console import Console
import google.generativeai as genai

from baseHandler import BaseHandler
from LLM.chat import Chat

# Load environment variables from .env file
load_dotenv()

logger = logging.getLogger(__name__)

console = Console()

WHISPER_LANGUAGE_TO_LLM_LANGUAGE = {
    "en": "english",
    "fr": "french",
    "es": "spanish",
    "zh": "chinese",
    "ja": "japanese",
    "ko": "korean",
}

class GeminiApiModelHandler(BaseHandler):
    """
    Handles the language model part using Google Gemini API.
    """
    def setup(
        self,
        model_name="gemma-3-27b-it",
        device="cuda",  # Not used for API but kept for compatibility
        gen_kwargs={},
        api_key=None,
        stream=False,
        user_role="user",
        chat_size=1,
        init_chat_role="system",
        init_chat_prompt="You are a helpful AI assistant.",
        temperature=0.7,
        max_output_tokens=1024,
    ):
        self.model_name = model_name
        self.stream = stream
        self.chat = Chat(chat_size)
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        
        if init_chat_role:
            if not init_chat_prompt:
                raise ValueError(
                    "An initial prompt needs to be specified when setting init_chat_role."
                )
            self.chat.init_chat({"role": init_chat_role, "content": init_chat_prompt})
        
        self.user_role = user_role
        
        # Configure Gemini API
        if api_key is None:
            api_key = os.getenv('GEMINI_API_KEY')
            if api_key is None:
                raise ValueError("GEMINI_API_KEY environment variable not set and no api_key provided")
        
        genai.configure(api_key=api_key)
        
        # Initialize the model
        generation_config = genai.types.GenerationConfig(
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
        )
        
        self.model = genai.GenerativeModel(
            model_name=self.model_name,
            generation_config=generation_config,
        )
        
        # Initialize chat session with system prompt
        self.chat_session = self.model.start_chat(history=[])
        if init_chat_role and init_chat_prompt:
            # Send system prompt as first message
            self.chat_session.send_message(f"System: {init_chat_prompt}")
        
        self.warmup()

    def warmup(self):
        logger.info(f"Warming up {self.__class__.__name__}")
        start = time.time()
        try:
            response = self.model.generate_content("Hello")
            logger.debug(f"Warmup response: {response.text[:50]}...")
        except Exception as e:
            logger.warning(f"Warmup failed: {e}")
        end = time.time()
        logger.info(
            f"{self.__class__.__name__}: warmed up! time: {(end - start):.3f} s"
        )

    def process(self, prompt):
        logger.debug("call gemini api language model...")
        self.chat.append({"role": self.user_role, "content": prompt})

        language_code = None
        if isinstance(prompt, tuple):
            prompt, language_code = prompt
            if language_code[-5:] == "-auto":
                language_code = language_code[:-5]
                prompt = f"Please reply to my message in {WHISPER_LANGUAGE_TO_LLM_LANGUAGE[language_code]}. " + prompt
        
        try:
            if self.stream:
                # For streaming responses
                response = self.model.generate_content(
                    prompt,
                    stream=True
                )
                
                generated_text, printable_text = "", ""
                for chunk in response:
                    if chunk.text:
                        new_text = chunk.text
                        generated_text += new_text
                        printable_text += new_text
                        sentences = sent_tokenize(printable_text)
                        if len(sentences) > 1:
                            yield sentences[0], language_code
                            printable_text = new_text
                
                self.chat.append({"role": "assistant", "content": generated_text})
                # Don't forget last sentence
                if printable_text.strip():
                    yield printable_text, language_code
            else:
                # For non-streaming responses
                response = self.chat_session.send_message(prompt)
                generated_text = response.text
                self.chat.append({"role": "assistant", "content": generated_text})
                yield generated_text, language_code
                
        except Exception as e:
            logger.error(f"Error calling Gemini API: {e}")
            error_response = "I apologize, but I'm having trouble processing your request right now."
            self.chat.append({"role": "assistant", "content": error_response})
            yield error_response, language_code