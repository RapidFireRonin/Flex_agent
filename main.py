# main.py

import sys
import os
import json
import inspect
import logging
import re
import glob
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTextEdit, QLineEdit, QPushButton, QLabel, QStatusBar, QMessageBox,
    QCheckBox, QComboBox
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal

# --- Local Imports ---
# These must be in the same directory
import tools
from kokoro_handler import KokoroManager

# --- Conversation Manager ---
class ConversationManager:
    """Manages the chat history and provides the foundational system prompt."""
    def __init__(self):
        self.clear()

    def clear(self):
        """Resets the conversation to the initial system prompt."""
        self.system_prompt = (
            "You are a helpful and meticulous AI assistant designed to control a user's WINDOWS PC (NOT UNIX) computer. "
            "Your available tools are Python functions. You must think step-by-step and use your "
            "tools to achieve the user's goals. \n\n"
            "**CRITICAL RULE**: After every action that modifies the system (e.g., executing a command, writing a file), "
            "you MUST immediately use the 'get_current_system_state' tool to verify the outcome of your action "
            "before proceeding. This ensures you are working with the most current information."
        )
        self.messages = [{"role": "system", "content": self.system_prompt}]

    def add_user_message(self, content: str):
        """Adds a message from the user to the history."""
        self.messages.append({"role": "user", "content": content})

    def add_message(self, message_dict: dict):
        """Adds a message from the AI or a tool to the history."""
        self.messages.append(message_dict)

    def get_history(self):
        """Returns the complete conversation history."""
        return self.messages

# --- AI Worker Thread ---
class AIWorker(QThread):
    """Handles the interaction with the OpenAI API in a separate thread."""
    response_ready = pyqtSignal(str)
    status_update = pyqtSignal(str)

    def __init__(self, api_key: str, available_tools: list, conversation_manager: ConversationManager):
        super().__init__()
        self.api_key = api_key
        self.available_tools = available_tools
        self.conversation_manager = conversation_manager
        # Lazy initialization of client
        self.client = None
        self.callable_functions = {name: obj for name, obj in inspect.getmembers(tools) if inspect.isfunction(obj)}

    def run(self):
        """The main loop for the AI worker thread."""
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=self.api_key)
        except ImportError:
            self.response_ready.emit("Error: The 'openai' library is not installed. Please run 'pip install openai'.")
            return
            
        messages = self.conversation_manager.get_history()
        logging.info(f"Starting new turn with user prompt: {messages[-1]['content']}")
        
        MAX_STEPS = 20
        try:
            for i in range(MAX_STEPS):
                self.status_update.emit(f"AI is thinking... (Step {i+1})")
                
                response = self.client.chat.completions.create(
                    model="gpt-4o",
                    messages=messages,
                    tools=[{"type": "function", "function": t} for t in self.available_tools],
                    tool_choice="auto",
                )
                response_message = response.choices[0].message
                
                if not response_message.tool_calls:
                    final_response = response_message.content
                    self.conversation_manager.add_message({"role": "assistant", "content": final_response})
                    logging.info(f"AI Final Response: {final_response}")
                    self.response_ready.emit(final_response)
                    return

                self.conversation_manager.add_message(response_message)

                for tool_call in response_message.tool_calls:
                    function_name = tool_call.function.name
                    try:
                        if function_name not in self.callable_functions:
                            raise ValueError(f"AI tried to call an unknown function: '{function_name}'")

                        function_args = json.loads(tool_call.function.arguments)
                        
                        tool_call_str = f"{function_name}({', '.join(f'{k}={v}' for k, v in function_args.items())})"
                        self.status_update.emit(f"AI is using tool: {tool_call_str}")
                        logging.info(f"Tool Call: {tool_call_str}")

                        function_to_call = self.callable_functions[function_name]
                        function_response = function_to_call(**function_args)
                        
                    except Exception as e:
                        logging.error(f"Error executing tool '{function_name}': {e}")
                        function_response = f"Error: Could not execute tool '{function_name}'. Reason: {e}"
                        self.status_update.emit(f"Tool Error: {function_response}")

                    self.conversation_manager.add_message({
                        "tool_call_id": tool_call.id,
                        "role": "tool",
                        "name": function_name,
                        "content": str(function_response),
                    })
            
            self.response_ready.emit("Task could not be completed within the maximum number of steps.")

        except Exception as e:
            error_message = f"An API or other critical error occurred: {e}"
            logging.error(error_message)
            self.response_ready.emit(error_message)
        finally:
            self.status_update.emit("Ready")


# --- Main PyQt UI ---
class AutomationToolUI(QMainWindow):
    """The main application window."""
    def __init__(self):
        super().__init__()
        self._cleanup_temp_files()

        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            QMessageBox.critical(self, "Fatal Error", "OPENAI_API_KEY environment variable not set.")
            sys.exit(1)

        self.is_ai_running = False
        self.conversation_manager = ConversationManager()
        self.available_tools = self._discover_tools()
        
        # Initialize the Kokoro TTS Manager
        self.kokoro_manager = KokoroManager()
        self.kokoro_manager.status_update.connect(self.update_status_bar)
        self.kokoro_manager.error.connect(lambda msg: QMessageBox.warning(self, "TTS Error", msg))

        self.setWindowTitle("AI Automation Agent with Integrated TTS")
        self.setGeometry(100, 100, 900, 600)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        chat_layout = QVBoxLayout()

        # --- UI Widget Creation ---
        self.conversation_display = QTextEdit()
        self.conversation_display.setReadOnly(True)
        
        # --- TTS Control UI ---
        tts_layout = QHBoxLayout()
        self.tts_checkbox = QCheckBox("Enable TTS for AI Responses")
        self.tts_voice_dropdown = QComboBox()
        
        if self.kokoro_manager.is_available():
            self.tts_voice_dropdown.addItems(self.kokoro_manager.get_available_voices())
        else:
            self.tts_checkbox.setText("TTS Disabled (Initialization Failed)")
            self.tts_checkbox.setEnabled(False)
            self.tts_voice_dropdown.setEnabled(False)
            
        tts_layout.addWidget(self.tts_checkbox)
        tts_layout.addWidget(self.tts_voice_dropdown)

        self.user_input = QLineEdit()
        self.user_input.setPlaceholderText("Enter your command here...")
        self.user_input.returnPressed.connect(self.on_submit)
        
        control_layout = QHBoxLayout()
        new_chat_button = QPushButton("Clear Conversation")
        new_chat_button.clicked.connect(self.on_new_chat)
        self.submit_button = QPushButton("Send")
        self.submit_button.clicked.connect(self.on_submit)
        control_layout.addWidget(new_chat_button)
        control_layout.addWidget(self.submit_button)
        
        # Assemble the chat layout
        chat_layout.addWidget(self.conversation_display)
        chat_layout.addLayout(tts_layout)
        chat_layout.addWidget(self.user_input)
        chat_layout.addLayout(control_layout)
        
        # --- Tools Display Layout ---
        tools_layout = QVBoxLayout()
        tools_label = QLabel("<b>Available Tools</b>")
        tools_label.setAlignment(Qt.AlignCenter)
        self.tools_display = QTextEdit()
        self.tools_display.setReadOnly(True)
        self.display_available_tools()
        tools_layout.addWidget(tools_label)
        tools_layout.addWidget(self.tools_display)

        # Assemble the main layout
        main_layout.addLayout(chat_layout, 7)
        main_layout.addLayout(tools_layout, 3)
        
        self.setStatusBar(QStatusBar(self))
        self.update_status_bar("Ready")

    def _cleanup_temp_files(self):
        """Deletes orphaned temporary files from previous runs."""
        logging.info("Running startup cleanup...")
        for pattern in ["_temp_*.py", "*.png", "*.wav"]:
            for f in glob.glob(pattern):
                try:
                    os.remove(f)
                    logging.info(f"Removed orphaned temp file: {f}")
                except OSError as e:
                    logging.error(f"Error removing orphaned file {f}: {e}")

    def _discover_tools(self):
        """
        Reads functions from tools.py, parses their docstrings,
        and generates an accurate OpenAI-compatible schema.
        """
        tool_schemas = []
        type_mapping = {
            "str": "string", "int": "integer",
            "float": "number", "bool": "boolean"
        }

        for name, obj in inspect.getmembers(tools):
            if inspect.isfunction(obj) and obj.__module__ == 'tools':
                docstring = inspect.getdoc(obj)
                if not docstring:
                    continue

                description = docstring.split("\n\n")[0].strip()
                args_match = re.search(r"Args:(.*?)(?:Returns:|Raises:|$)", docstring, re.DOTALL)
                param_docs = {}
                if args_match:
                    args_text = args_match.group(1)
                    for line in args_text.strip().split("\n"):
                        match = re.match(r"\s*(\w+)\s*\((\w+)\):\s*(.*)", line.strip())
                        if match:
                            param_name, param_type, param_desc = match.groups()
                            param_docs[param_name] = {"type": param_type, "description": param_desc}

                schema = {
                    "name": name, "description": description,
                    "parameters": {"type": "object", "properties": {}, "required": []}
                }
                
                sig = inspect.signature(obj)
                for param in sig.parameters.values():
                    param_name = param.name
                    param_info = param_docs.get(param_name, {})
                    param_type_str = param_info.get("type", "str")

                    schema["parameters"]["properties"][param_name] = {
                        "type": type_mapping.get(param_type_str, "string"),
                        "description": param_info.get("description", "")
                    }
                    
                    if param.default == inspect.Parameter.empty:
                        schema["parameters"]["required"].append(param_name)
                    else:
                        schema["parameters"]["properties"][param_name]["description"] += f" (optional, default: {param.default})"
                tool_schemas.append(schema)
        return tool_schemas
    
    def display_available_tools(self):
        """Formats and displays the tool information in the UI."""
        html_content = ""
        for tool in self.available_tools:
            params = [f"{name}{'' if name in tool['parameters']['required'] else '*'}" for name in tool['parameters']['properties']]
            sig = f"{tool['name']}({', '.join(params)})"
            html_content += f"<b>{sig}</b><p><i>{tool['description']}</i></p><hr>"
        self.tools_display.setHtml(html_content + "<p><i>* = optional parameter</i></p>")

    def update_status_bar(self, message: str):
        """A dedicated slot for updating the status bar text."""
        self.statusBar().showMessage(message)

    def on_new_chat(self):
        """Clears the conversation and resets the UI."""
        if self.is_ai_running:
            QMessageBox.warning(self, "Busy", "Please wait for the current task to complete before starting a new chat.")
            return
        self.conversation_manager.clear()
        self.conversation_display.clear()
        self.update_status_bar("Conversation cleared. Ready.")

    def on_submit(self):
        """Handles the user submitting a new prompt."""
        if self.is_ai_running:
            QMessageBox.warning(self, "Busy", "The AI is currently processing a request. Please wait.")
            return
            
        user_prompt = self.user_input.text()
        if not user_prompt:
            return
            
        self.is_ai_running = True
        self.submit_button.setEnabled(False)
        self.conversation_display.append(f"<b>You:</b> {user_prompt}")
        self.user_input.clear()
        QApplication.processEvents()
        
        self.conversation_manager.add_user_message(user_prompt)
        self.worker = AIWorker(self.api_key, self.available_tools, self.conversation_manager)
        self.worker.status_update.connect(self.update_status_bar)
        self.worker.response_ready.connect(self.handle_ai_response)
        self.worker.finished.connect(self.on_worker_finished)
        self.worker.start()

    def on_worker_finished(self):
        """Resets the UI state after the AI worker is done."""
        self.is_ai_running = False
        self.submit_button.setEnabled(True)
        # Only reset status if TTS is not currently playing.
        if "playing" not in self.statusBar().currentMessage().lower():
            self.update_status_bar("Ready")

    def handle_ai_response(self, response: str):
        """Handles the final text response from the AI and triggers TTS if enabled."""
        self.conversation_display.append(f"<b>AI:</b> {response}")
        
        if self.tts_checkbox.isChecked() and self.kokoro_manager.is_available():
            selected_voice = self.tts_voice_dropdown.currentText()
            self.kokoro_manager.speak(response, selected_voice)

if __name__ == "__main__":
    logging.basicConfig(
        filename='log.txt',
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        filemode='w'
    )
    
    app = QApplication(sys.argv)
    main_window = AutomationToolUI()
    main_window.show()
    sys.exit(app.exec_())