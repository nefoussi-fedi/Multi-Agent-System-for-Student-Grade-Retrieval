import os
import json
import textwrap
from google import genai
from google.genai import types
from dotenv import load_dotenv
from tools import TOOL_DECLARATIONS, TOOL_FUNCTIONS

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

MODEL = "gemini-2.5-flash-lite"
MAX_STEPS = 20  # hard ceiling — agent cannot loop forever

# ── Logging helpers ───────────────────────────────────────────────────────────

RESET  = "\033[0m"
BOLD   = "\033[1m"
PURPLE = "\033[95m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
GRAY   = "\033[90m"

def log(agent: str, msg: str, color: str = RESET, detail: dict = None):
    tag = f"{BOLD}{color}[{agent.upper()}]{RESET}"
    print(f"\n{tag} {msg}")
    if detail:
        try:
            dumped = json.dumps(detail, indent=2, ensure_ascii=False)
            for line in dumped.splitlines():
                print(f"  {GRAY}{line}{RESET}")
        except TypeError:
            print(f"  {GRAY}{detail}{RESET}")

def separator():
    print(f"\n{GRAY}{'-' * 60}{RESET}")

# ── Agent roles ───────────────────────────────────────────────────────────────


def planner_agent(user_message: str, conversation: list) -> str:
    """
    Planner: Converts user request into a clear tool instruction for Worker.
    """
    log("planner", "Generating task directive...", PURPLE)

    prompt = textwrap.dedent(f"""
        You are a Student Score System Planner.

        Your job is to analyze the user request and convert it into ONE clear instruction for a Worker agent.

        The Worker has access to these tools:

        1. get_user_scores(student_name, cin)
           → returns all subject scores of a student

        2. get_subject_score(student_name, cin, subject)
           → returns the score of a specific subject for a student

        ----------------------------
        RULES:
        - Output ONLY the instruction string.
        - Always choose the MOST SPECIFIC tool possible.
        - If user asks for ONE subject → use get_subject_score
        - If user asks for ALL scores → use get_user_scores
        - Always extract:
            - student_name
            - CIN
            - subject (ONLY if needed)

        ----------------------------
        EXAMPLES:

        User: "What is John Doe Math score with CIN 12345678"
        Output:
        use get_subject_score with student_name="John Doe", cin="12345678", subject="Math"

        User: "Give me all scores of Ali Ben with CIN 87654321"
        Output:
        use get_user_scores with student_name="Ali Ben", cin="87654321"

        ----------------------------

        User Message:
        {user_message}

        Output ONLY the instruction string.
    """)

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    directive = response.text.strip()
    log("planner", f"Directive: {BOLD}{directive}{RESET}", PURPLE)

    return directive


def worker_agent(task_directive: str, conversation: list) -> tuple[dict, object]:
    """
    Worker: LLM-powered agent that uses tools to fulfill the directive.
    """
    log("worker", f"Fulfilling directive: {BOLD}{task_directive}{RESET}", GREEN)

    config = types.GenerateContentConfig(
        tools=[{"function_declarations": TOOL_DECLARATIONS}],
        system_instruction=textwrap.dedent(f"""
            You are a Student Score Specialist. 
            Your goal is to fulfill this specific instruction: "{task_directive}"
            Use the available tools to get the data or update the records.
            Once you have the tool result, return it as it is.
        """),
    )

    # We start a fresh "chat" for the tool call logic to keep it focused on the directive
    worker_contents = [
        types.Content(role="user", parts=[types.Part.from_text(text=f"Please execute: {task_directive}")])
    ]
    
    response = client.models.generate_content(
        model=MODEL,
        contents=worker_contents,
        config=config
    )
    
    # Process tool calls if any
    if response.function_calls:
        fc = response.function_calls[0]
        tool_name = fc.name
        tool_args = dict(fc.args) if fc.args else {}
        
        log("worker", f"Decided to call tool: {BOLD}{tool_name}{RESET}", GREEN, tool_args)
        
        # Execute the tool
        if tool_name in TOOL_FUNCTIONS:
            try:
                result = TOOL_FUNCTIONS[tool_name](**tool_args)
            except Exception as e:
                result = {"error": str(e)}
        else:
            result = {"error": f"Tool {tool_name} not found."}
            
        log("worker", "Tool output received.", GREEN, result)
        return result, response
    else:
        return {"error": "Worker did not call any tool."}, response


def critic_agent(user_message: str, worker_result: dict) -> dict:
    """
    Critic: LLM-powered agent that validates the result.
    Returns: {"valid": bool, "reason": str}
    """
    log("critic", "Analyzing worker result...", YELLOW)
    
    prompt = textwrap.dedent(f"""
        You are a QA Quality Critic for a Student Score System.
        Evaluate if the Worker's tool result correctly fulfills the original user request.
        
        user resquest: "{user_message}"
        Tool Result: {json.dumps(worker_result)}
        
        Check for:
        1. Does the result contain the requested data?
        2. Are there any errors reported in the result? (e.g., student not found or CIN mismatch)
        
        
        Output your verdict strictly as a JSON object:
        {{
            "valid": true or false,
            "reason": "Detailed explanation of why it is valid or invalid"
        }}
    """)
    
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json"
        )
    )
    
    try:
        verdict = json.loads(response.text)
    except:
        verdict = {"valid": False, "reason": "Critic failed to output valid JSON."}
        
    if verdict.get("valid"):
        log("critic", "VALIDATED: " + verdict["reason"], YELLOW)
    else:
        log("critic", "REJECTED: " + verdict["reason"], RED)
        
    return verdict


# ── Orchestrator ──────────────────────────────────────────────────────────────

def run_agent(user_message: str):
    separator()
    print(f"\n{BOLD}{CYAN}USER:{RESET} {user_message}")
    separator()

    conversation = [] # Global history for the Planner
    steps = 0
    
    # 1. Planner generates a directive
    directive = planner_agent(user_message, conversation)
    
    while steps < MAX_STEPS:
        steps += 1
        log("orchestrator", f"Cycle {steps}/{MAX_STEPS}", CYAN)

        # 2. Worker tries to fulfill the directive
        result, worker_response = worker_agent(directive, conversation)
        
        # 3. Critic evaluates the result
        verdict = critic_agent(user_message, result)
        
        if verdict.get("valid"):
            # Success! Now generate a final answer for the user
            log("orchestrator", "Task complete. Generating final response.", CYAN)
            
            final_prompt = textwrap.dedent(f"""
                You are a friendly Student Score Assistant. 
                Based on the following data, answer the user's original question.
                Original Question: {user_message}
                Data Found: {json.dumps(result)}
                
                Respond in friendly plain English.
            """)
            
            final_response = client.models.generate_content(
                model=MODEL,
                contents=final_prompt
            )
            
            separator()
            print(f"\n{BOLD}{CYAN}AGENT:{RESET} {final_response.text.strip()}")
            separator()
            return final_response.text.strip()
        else:
            # Failure.
            log("orchestrator", "Rejection detected.", RED)
            
            # If we've tried a few times and it's still invalid because of a "not found" error,
            # let's just let the agent explain the failure.
            if steps == 2 :
                log("orchestrator", "Persistent 'Not Found' error. Generating final explanation.", YELLOW)
                final_explanation = client.models.generate_content(
                    model=MODEL,
                    contents=f"The user asked: '{user_message}'. this the reason behind the failure given by the critic verdict: {verdict.get('reason')}. Explain that to the user in a human language and DO NOT DISCLOSE ANY SENSITIVE DATA LIKE THE CIN FOR ANY STUDENT. If the error is about a student not found, just explain that the student was not found and to check the name and CIN provided without mentioning the CIN value.",
                )
                separator()
                print(f"\n{BOLD}{CYAN}AGENT:{RESET} {final_explanation.text.strip()}")
                separator()
                return final_explanation.text.strip()

            log("orchestrator", "Retrying with feedback...", RED)
            # We modify the directive to include the critic's feedback
            directive = f"PREVIOUS ATTEMPT FAILED: {verdict['reason']}. TASK: {directive}"
            
    log("orchestrator", "MAX_STEPS reached without validation.", RED)



# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"\n{BOLD}Student Score Multi-Agent System (FULL LLM EDITION){RESET}")
    print(f"{GRAY}Model: {MODEL} | Max steps: {MAX_STEPS}{RESET}")
    print(f"{GRAY}Type 'quit' to exit.{RESET}")

    while True:
        try:
            user_input = input(f"\n{BOLD}You:{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("Bye!")
            break
        run_agent(user_input)
