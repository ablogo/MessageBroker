""" Using Ollama with the model gemma4.

Generate unit test using pytest and an LLM model.
Define tools with strict type hints and docstrings (Gemini reads these as schemas).
"""
import os
import subprocess
from ollama import chat

project_path = ""

def read_file(filepath: str):
    """Reads and returns the source code of a Python file.

    Args:
        filepath: The path to the Python file to read.
    """
    try:
        if "Code" in filepath:
            print(f"[Tool] Reading {filepath}...")
        else:
            filepath = project_path + filepath
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        print(e)

def write_file(filepath: str, content: str):
    """Writes raw Python test code to a file. Do not include markdown backticks.

    Args:
        filepath: Destination path for the test file (e.g., test_calculator.py).
        content: Raw, valid Python code to write to the file.
    """
    try:
        print(f"[Tool] Writing tests to {filepath}...")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
            return f"Successfully wrote {len(content)} characters to {filepath}."
    except Exception as e:
        print(e)

def run_pytest(test_filepath: str):
    """Executes pytest on a test file and returns the exit code and output.

    Args:
        test_filepath: Path to the pytest file to execute.
    """
    try:
        print(f"[Tool] Running pytest on {test_filepath}...")
        result = subprocess.run(
            ["pytest", "-v", test_filepath],
            capture_output=True,
            text=True,
        )

        return (
            f"Exit Code: {result.returncode}\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        )
    except Exception as e:
        print(e)

available_tools = {
    "read_file": read_file,
    "write_file": write_file,
    "run_pytest": run_pytest,
}

# Configure the agent"s instructions, tools, and safety cap
def run_agent(project_path: str, target_file: str, max_turns: int = 10):
    test_file = f"test_{os.path.basename(target_file)}"
    system_prompt = (
            "As a senior Python QA engineer. Your job is to write thorough pytest "
            "unit tests covering normal behavior, edge cases, and exceptions.\n"
            "Follow these exact steps:\n"
            "1. Call `read_file` on the target file to understand its functions and imports.\n"
            "2. Call `write_file` to save raw Python test code (no ```python markdown fences).\n"
            "3. Call `run_pytest` on the newly created test file.\n"
            "4. If pytest fails because of an issue in your test code, fix it with `write_file` "
            "and re-run `run_pytest` until Exit Code is 0.\n"
            "5. Each imported package that begins with `src.` is a local project file that can be accessed "
            " the `read file` tool, the other packages are external packages that cannot be accessed."
    )
    user_prompt = (
                f"Write and verify comprehensive pytest unit tests for `{project_path + target_file}` "
                f"and save them to `{test_file}`."
    )

    messages = [
        { "role": "system", "content": system_prompt},
        { "role": "user", "content": user_prompt}
    ]

    while True:
        response = chat(model="gemma4:26b-mlx", messages=messages, tools=[read_file, write_file, run_pytest], think=True)

        messages.append(response.message.model_dump())
        print("Thinking: ", response.message.thinking)
        print("Content: ", response.message.content)

        if response.message.tool_calls:
            for tc in response.message.tool_calls:
                if tc.function.name in available_tools:
                    print(f"Calling {tc.function.name} with arguments {tc.function.arguments}")
                    result = available_tools[tc.function.name](**tc.function.arguments)
                    print(f"Result: {result}")
                    # add the tool result to the messages
                    messages.append({"role": "tool", "tool_name": tc.function.name, "content": str(result)})
                else:
                    # end the loop when there are no more tool calls
                    break

    print("\n--- Agent Summary ---")
    print(response.text)

def main():
    try:
        #if len(sys.argv) != 2:
        # return

        project_path = ""
        file_path_from_args = "src/routers/auth_router.py"

        file_path = file_path_from_args # input("File path: ")

        run_agent(project_path, file_path)
    except Exception as e:
        print(e)

if __name__ == "__main__":
    main()
