import os
import json
import re
import time
from typing import List, TypedDict, Optional, Dict, Any

from dotenv import load_dotenv
import asyncio
import google.generativeai as genai
from google.generativeai.types import GenerationConfig
from tavily import TavilyClient
from linkup import LinkupClient
from langgraph.graph import StateGraph, END

# Load environment variables from a .env file
load_dotenv()

# --- State Definition (Same as original) ---
class ProfileAnalysisState(TypedDict):
    """
    Represents the shared state of the multi-agent system.
    This dictionary is passed between agents, who read from and write to it.
    """
    input_profile: Dict[str, str]
    icp_description: str
    
    # --- Internal State & Logs ---
    agent_log: List[str]
    reasoning_log: List[Dict[str, Any]]
    log_dir: str
    log_counter: int
    
    # --- Data Fields for Fetched Information ---
    tavily_results: List[Dict[str, Any]]
    linkup_results: List[Dict[str, Any]]
    
    # --- Fields for Evaluation and Consensus ---
    eval_agent1_conclusion: Optional[Dict[str, Any]]
    eval_agent2_conclusion: Optional[Dict[str, Any]]
    eval_conversation_log: List[Dict[str, Any]]
    consensus_reached: bool
    evaluation_attempts: int
    final_job_data: Optional[Dict[str, str]]

    # --- Final Output Fields ---
    is_job_change: Optional[bool]
    is_an_icp: Optional[bool]
    current_company: Optional[str]
    probable_business_email: Optional[str]
    final_title: Optional[str]
    task_complete: bool

# --- API Clients & Helper Functions (Unchanged from original) ---
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
linkup_client = LinkupClient(api_key=os.getenv("LINKUP_API_KEY")) 

def setup_logging_directory(input_data: Dict) -> str:
    """Creates a unique logging directory for the current run."""
    sanitized_parts = []
    for key in ["fn", "ln", "company", "title", "location", "email"]:
        value = str(input_data.get(key, "") or "")
        sanitized_value = re.sub(r'[^a-zA-Z0-9]', '_', value).strip('_')
        sanitized_parts.append(sanitized_value or "none")
        
    dir_name = "_".join(sanitized_parts)
    base_log_dir = os.path.join(os.getcwd(), "logs")
    run_log_dir = os.path.join(base_log_dir, dir_name)
    os.makedirs(run_log_dir, exist_ok=True)
    
    print(f"---Logs for this run will be saved in: {run_log_dir}---")
    return run_log_dir

async def log_agent_activity(state: ProfileAnalysisState, agent_name: str, data_to_log: Dict):
    """Logs the activity of an agent to a JSON file in the run's log directory."""
    log_dir = state["log_dir"]
    log_counter = state["log_counter"]
    filename = f"{log_counter:02d}_{agent_name}.json"
    filepath = os.path.join(log_dir, filename)
    
    log_content = {
        "agent": agent_name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        **data_to_log
    }
    
    def write_log():
        with open(filepath, 'w') as f:
            json.dump(log_content, f, indent=4)
            
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, write_log)
    # Return the new counter value to be updated in the state
    return state["log_counter"] + 1

async def call_gemini_llm(prompt: str, model_name: str, is_json: bool = False) -> str:
    """Calls the Gemini API with a given prompt, using the specified model."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return '{"error": "API Key not found"}' if is_json else "Error: API Key not found"

    try:
        genai.configure(api_key=api_key)
    except Exception as e:
        return f'{{"error": "Failed to configure Gemini client: {e}"}}' if is_json else "Error"

    generation_config = GenerationConfig(
        temperature=0.1,
        max_output_tokens=2048,
        response_mime_type="application/json" if is_json else "text/plain"
    )
    
    model = genai.GenerativeModel(
        model_name=model_name,
        generation_config=generation_config
    )

    max_retries = 5
    delay = 1

    for attempt in range(max_retries):
        try:
            loop = asyncio.get_running_loop()
            response = await loop.run_in_executor(
                None, 
                lambda: model.generate_content(prompt)
            )
            return response.text
        except Exception as e:
            if attempt < max_retries - 1:
                await asyncio.sleep(delay)
                delay *= 2
            else:
                return '{"error": "API call failed after multiple retries"}' if is_json else "Error"

# --- Agent Functions (Refactored for LangGraph) ---
# Each agent function is now wrapped in a node function.
# The core logic remains the same, but they return a dictionary of state updates
# instead of modifying the state directly.

async def run_tavily_searches(state: ProfileAnalysisState) -> Dict[str, Any]:
    """Runs Tavily searches and prepares the state update."""
    profile = state["input_profile"]
    fn, ln = profile.get("fn"), profile.get("ln")
    
    prompts = [
        f"Find the CURRENT/LATEST company and title of the professional {fn} {ln} who previously worked at {profile['company']}" if profile.get("company") else None,
        f"Find the CURRENT/LATEST company and title of the professional {fn} {ln} whose last known location was {profile['location']}" if profile.get("location") else None,
        f"Find the CURRENT/LATEST company and title of the professional {fn} {ln} whose last known designation was {profile['title']}" if profile.get("title") else None,
        f"Find the CURRENT/LATEST company and title of the professional {fn} {ln} whose last known email was {profile['email']}" if profile.get("email") else None,
    ]
    
    valid_prompts = [p for p in prompts if p]
    
    async def search(prompt):
        try:
            return tavily_client.search(
                query=prompt, max_results=5, include_answer=True, 
                include_raw_content=True, search_depth="basic"
            )
        except Exception as e:
            return {"error": f"Tavily search failed: {e}"}

    results = await asyncio.gather(*(search(p) for p in valid_prompts))
    tavily_answers = [d.get("answer", "") for d in results if isinstance(d, dict)]
    
    new_log_counter = await log_agent_activity(state, "tavily_searches", {"prompts": valid_prompts, "results": results})
    
    return {
        "tavily_results": {"tavily_answers": tavily_answers},
        "agent_log": state["agent_log"] + ["tavily_searches"],
        "log_counter": new_log_counter
    }

async def run_linkup_searches(state: ProfileAnalysisState) -> Dict[str, Any]:
    """Runs LinkUp searches and prepares the state update."""
    profile = state["input_profile"]
    fn, ln = profile.get("fn"), profile.get("ln")

    prompts = [
        f"Find the CURRENT/LATEST job (company and title) for professional {fn} {ln}, who previously worked at {profile['company']}" if profile.get("company") else None,
        f"Find the CURRENT/LATEST job (company and title) for professional {fn} {ln}, whose last known location was {profile['location']}" if profile.get("location") else None,
        f"Find the CURRENT/LATEST job (company and title) for professional {fn} {ln}, whose last known title was {profile['title']}" if profile.get("title") else None,
        f"Find the CURRENT/LATEST job (company and title) for professional {fn} {ln}, associated with the email {profile['email']}" if profile.get("email") else None,
    ]
    valid_prompts = [p for p in prompts if p]

    if not valid_prompts:
        new_log_counter = await log_agent_activity(state, "linkup_search_skipped", {"reason": "Insufficient input data"})
        return {
            "linkup_results": [{"info": "Skipped LinkUp search due to insufficient input data."}],
            "agent_log": state["agent_log"] + ["linkup_searches_skipped"],
            "log_counter": new_log_counter
        }

    async def search(prompt: str):
        try:
            loop = asyncio.get_running_loop()
            linkup_response = await loop.run_in_executor(
                None,
                lambda: linkup_client.search(query=prompt, depth="standard", output_type="sourcedAnswer")
            )
            return {"linkup_answers": str(linkup_response.answer)}
        except Exception as e:
            return {"error": f"LinkUp search failed for prompt '{prompt}': {e}"}

    results = await asyncio.gather(*(search(p) for p in valid_prompts))
    new_log_counter = await log_agent_activity(state, "linkup_searches", {"prompts": valid_prompts, "results": results})
    
    return {
        "linkup_results": results,
        "agent_log": state["agent_log"] + ["linkup_searches"],
        "log_counter": new_log_counter
    }

async def eval_agent(state: ProfileAnalysisState, agent_id: int, model_name: str, other_agent_analysis: Optional[Dict]) -> Dict[str, Any]:
    """Analyzes data and returns its conclusion as a state update dictionary."""
    external_data = state["tavily_results"] if agent_id == 1 else state["linkup_results"]
    source_name = "Tavily" if agent_id == 1 else "LinkUp"
    # print(json.dumps(external_data))
    # print("\n")
    prompt = f"""
    Analyze the following data from the '{source_name}' API to determine the current company and title for {state['input_profile']['fn']} {state['input_profile']['ln']}.
    
    Your Data Source:
    - {source_name} API Result: {json.dumps(external_data)}
    
    Previous Analysis from Other Agent (if any): {json.dumps(other_agent_analysis)}
    
    Review your data and the other agent's analysis (if provided). Form your own conclusion.
    
    Return a single JSON object with your analysis. It MUST have two keys:
    1. "reasoning": A brief, one-sentence explanation of your thought process.
    2. "conclusion": A JSON object with "company" and "title" keys.
    
    Example format:
    {{"reasoning": "The LinkUp data clearly states the most recent role is at the new company.", "conclusion": {{"company": "New Company Inc", "title": "Senior Developer"}}}}
    """
    
    response_str = await call_gemini_llm(prompt, model_name, is_json=True)
    print(response_str)
    print("\n")
    try:
        analysis = json.loads(response_str)
        if "reasoning" not in analysis or "conclusion" not in analysis:
            raise json.JSONDecodeError("Missing keys", response_str, 0)
    except (json.JSONDecodeError, TypeError):
        analysis = {
            "reasoning": "Failed to produce valid JSON.",
            "conclusion": {"company": None, "title": None},
            "error": "Eval agent failed to produce valid structured JSON",
            "raw_response": response_str
        }

    conversation_log_entry = {
        "attempt": state['evaluation_attempts'] + 1, # +1 because this is the current attempt
        "agent_id": agent_id,
        "reasoning": analysis.get("reasoning"),
        "conclusion": analysis.get("conclusion")
    }
    
    return {
        f"eval_agent{agent_id}_conclusion": analysis,
        "reasoning_log": state["reasoning_log"] + [{f"eval_agent_{agent_id}": analysis}],
        "eval_conversation_log": state["eval_conversation_log"] + [conversation_log_entry]
    }

# --- LangGraph Nodes ---
# These nodes orchestrate the agent calls.

async def parallel_data_fetch_node(state: ProfileAnalysisState) -> Dict[str, Any]:
    """Node to run Tavily and LinkUp searches in parallel."""
    print("\n---PHASE 1: Parallel Data Fetching---")
    tavily_task = run_tavily_searches(state)
    linkup_task = run_linkup_searches(state)
    
    tavily_updates, linkup_updates = await asyncio.gather(tavily_task, linkup_task)
    
    # Merge the updates. Note: This assumes log_counter is updated sequentially in the gather result.
    # A more robust approach would be to manage the counter update separately.
    return {
        **tavily_updates,
        **linkup_updates,
        "log_counter": tavily_updates["log_counter"] # This is a simplification; for true parallelism, atomicity would be needed
    }

async def parallel_evaluation_node(state: ProfileAnalysisState) -> Dict[str, Any]:
    """Node for the two evaluation agents to run in parallel and check for consensus."""
    eval_model = "gemini-2.5-flash-lite"
    current_attempt = state['evaluation_attempts'] + 1
    print(f"\n---PHASE 2: Iterative Evaluation (Attempt: {current_attempt})---")

    eval1_task = eval_agent(state, 1, eval_model, state["eval_agent2_conclusion"])
    eval2_task = eval_agent(state, 2, eval_model, state["eval_agent1_conclusion"])

    eval1_updates, eval2_updates = await asyncio.gather(eval1_task, eval2_task)
    
    # Merge updates from both agents
    updates = {**eval1_updates, **eval2_updates, "evaluation_attempts": current_attempt}

    c1 = updates.get("eval_agent1_conclusion", {})
    c2 = updates.get("eval_agent2_conclusion", {})
    c1_conclusion = c1.get("conclusion") if isinstance(c1, dict) else {}
    c2_conclusion = c2.get("conclusion") if isinstance(c2, dict) else {}

    # Check for consensus
    # if (c1_conclusion and c2_conclusion and 
    #     c1_conclusion.get("company") == c2_conclusion.get("company") and 
    #     c1_conclusion.get("title") == c2_conclusion.get("title")):
        
    #     updates["consensus_reached"] = True
    #     updates["final_job_data"] = c1_conclusion

    # --- FIX STARTS HERE ---
    # Get the company and title from each conclusion
    company1 = c1_conclusion.get("company")
    title1 = c1_conclusion.get("title")
    company2 = c2_conclusion.get("company")
    title2 = c2_conclusion.get("title")

    # Check for consensus ONLY if the data is valid (not None) and matches.
    if (company1 is not None and title1 is not None and
        company1 == company2 and 
        title1 == title2):
        
        updates["consensus_reached"] = True
        updates["final_job_data"] = c1_conclusion
    # --- FIX ENDS HERE ---

    return updates

async def final_resolution_node(state: ProfileAnalysisState) -> Dict[str, Any]:
    """Final evaluation agent to resolve conflicts if consensus is not reached."""
    print("---EXECUTING: Eval Agent 3 (Final Resolution)---")
    
    prompt = f"""
    Consensus was not reached. You are the final arbiter. Analyze all available information to make a definitive conclusion on the current company and title.
    Input Profile: {json.dumps(state['input_profile'])}
    Tavily Search Results: {json.dumps(state['tavily_results'])}
    LinkUp Search Results: {json.dumps(state['linkup_results'])}
    Eval Agent 1 Final Analysis (from Tavily): {json.dumps(state['eval_agent1_conclusion'])}
    Eval Agent 2 Final Analysis (from LinkUp): {json.dumps(state['eval_agent2_conclusion'])}
    Weigh the evidence from both Tavily and LinkUp and their corresponding analyses. Provide the most accurate final determination as a single JSON object: {{"company": "...", "title": "..."}}.
    """
    
    model_name = "gemini-2.5-pro"
    response_str = await call_gemini_llm(prompt, model_name, is_json=True)
    
    try:
        final_data = json.loads(response_str)
    except (json.JSONDecodeError, TypeError):
        final_data = {"company": None, "title": None, "error": "Final resolution failed", "raw_response": response_str}
        
    log_data = {
        "model_name": model_name,
        "inputs": {
            "tavily_results": state['tavily_results'], "linkup_results": state['linkup_results'],
            "eval_agent1_analysis": state['eval_agent1_conclusion'], "eval_agent2_analysis": state['eval_agent2_conclusion'],
        },
        "prompt": prompt, "response_text": response_str, "final_data": final_data
    }
    new_log_counter = await log_agent_activity(state, "eval_agent_3_final_resolution", log_data)

    return {
        "final_job_data": final_data,
        "agent_log": state["agent_log"] + ["eval_agent3"],
        "log_counter": new_log_counter
    }

async def job_change_detection_node(state: ProfileAnalysisState) -> Dict[str, Any]:
    """Node to determine if a job change occurred."""
    print("---EXECUTING: Job Change Detection Agent---")
    input_company = state["input_profile"].get("company")
    found_company = state.get("final_job_data", {}).get("company")

    if not input_company or not found_company:
        updates = {"is_job_change": False, "current_company": found_company or input_company}
        new_log_counter = await log_agent_activity(state, "job_change_detection", {"reason": "Insufficient company data", **updates})
        return {**updates, "log_counter": new_log_counter}

    prompt = f"""
    Analyze if the company '{found_company}' is the same as '{input_company}'.
    Consider direct matches, known rebranding, mergers, or acquisitions. For example, 'BuyerAssist' is a known rebrand of 'getboomerang.ai'.
    Answer with a single JSON object: {{"is_same": boolean}}.
    """
    response_str = await call_gemini_llm(prompt, "gemini-2.0-flash", is_json=True)
    
    try:
        is_same = json.loads(response_str).get("is_same", True)
    except (json.JSONDecodeError, TypeError):
        is_same = input_company.lower() == found_company.lower()

    updates = {"is_job_change": not is_same, "current_company": found_company}
    log_data = {"input_company": input_company, "found_company": found_company, "prompt": prompt, "response_text": response_str, "is_same": is_same, **updates}
    new_log_counter = await log_agent_activity(state, "job_change_detection", log_data)

    return {**updates, "log_counter": new_log_counter}

async def icp_matching_node(state: ProfileAnalysisState) -> Dict[str, Any]:
    """Node to check if the final job title matches the ICP criteria."""
    print("---EXECUTING: ICP Matching Agent---")
    title = state.get("final_job_data", {}).get("title")
    icp = state["icp_description"]

    if not title:
        updates = {"is_an_icp": False, "final_title": None}
        new_log_counter = await log_agent_activity(state, "icp_matching", {"reason": "No final title found", **updates})
        return {**updates, "log_counter": new_log_counter}

    prompt = f"Does the job title '{title}' match the Ideal Customer Profile description: '{icp}'? Answer with a single JSON object: True/False."
    response_str = await call_gemini_llm(prompt, "gemini-2.0-flash", is_json=True)
    
    try:
        is_match = json.loads(response_str).get("is_match", False)
    except (json.JSONDecodeError, TypeError):
        is_match = False

    updates = {"is_an_icp": is_match, "final_title": title}
    log_data = {"title": title, "icp_description": icp, "prompt": prompt, "response_text": response_str, **updates}
    new_log_counter = await log_agent_activity(state, "icp_matching", log_data)
    
    return {**updates, "log_counter": new_log_counter}

async def email_validation_node(state: ProfileAnalysisState) -> Dict[str, Any]:
    """Node to generate a probable business email if a job change occurred."""
    print("---EXECUTING: Email Validation Agent---")
    if not state.get("is_job_change"):
        email = state["input_profile"]["email"]
        new_log_counter = await log_agent_activity(state, "email_generation", {"reason": "No job change detected", "email": email})
        return {"probable_business_email": email, "log_counter": new_log_counter}
        
    fn, ln = state["input_profile"]["fn"], state["input_profile"]["ln"]
    company = state.get("current_company")

    if not company:
        new_log_counter = await log_agent_activity(state, "email_generation", {"reason": "No current company found", "email": None})
        return {"probable_business_email": None, "log_counter": new_log_counter}

    prompt = f"Based on the name '{fn} {ln}' and the company '{company}', what is the most probable business email address format (e.g., first.last@company.com)? Then, generate the email. Return only the final email address."
    email = (await call_gemini_llm(prompt, "gemini-2.0-flash")).strip()
    
    log_data = {"reason": "Job change detected", "first_name": fn, "last_name": ln, "company": company, "prompt": prompt, "generated_email": email}
    new_log_counter = await log_agent_activity(state, "email_generation", log_data)

    return {"probable_business_email": email, "log_counter": new_log_counter}

# --- Conditional Edges for Graph Routing ---

def should_continue_evaluating(state: ProfileAnalysisState) -> str:
    """Router function to decide the next step after an evaluation attempt."""
    MAX_EVAL_ATTEMPTS = 4
    if state["consensus_reached"]:
        print(f"---CONSENSUS REACHED in {state['evaluation_attempts']} attempts.---")
        # Log the full conversation now that it's complete
        asyncio.run(log_agent_activity(state, "eval_agent_conversation", {"conversation": state["eval_conversation_log"]}))
        return "proceed_to_analysis"
    
    if state["evaluation_attempts"] >= MAX_EVAL_ATTEMPTS:
        print(f"---CONSENSUS FAILED after {MAX_EVAL_ATTEMPTS} attempts. Escalating to Final Resolution.---")
        asyncio.run(log_agent_activity(state, "eval_agent_conversation", {"conversation": state["eval_conversation_log"]}))
        return "resolve_conflict"
    
    return "continue_evaluating"

# --- Main Execution using LangGraph ---

async def run_graph(name: str, input_data: Dict):
    """Initializes and runs the LangGraph simulation."""
    print(f"\n{'='*25} RUNNING SCENARIO: {name.upper()} {'='*25}")
    
    # 1. Define the workflow
    workflow = StateGraph(ProfileAnalysisState)

    # 2. Add nodes
    workflow.add_node("parallel_fetch", parallel_data_fetch_node)
    workflow.add_node("parallel_eval", parallel_evaluation_node)
    workflow.add_node("final_resolution", final_resolution_node)
    workflow.add_node("job_change_detection", job_change_detection_node)
    workflow.add_node("icp_matching", icp_matching_node)
    workflow.add_node("email_validation", email_validation_node)

    # 3. Define the graph structure (edges)
    workflow.set_entry_point("parallel_fetch")
    workflow.add_edge("parallel_fetch", "parallel_eval")
    
    # Add the conditional edge for the evaluation loop
    workflow.add_conditional_edges(
        "parallel_eval",
        should_continue_evaluating,
        {
            "continue_evaluating": "parallel_eval",
            "resolve_conflict": "final_resolution",
            "proceed_to_analysis": "job_change_detection"
        }
    )

    # Add edges for the final sequential analysis phase
    workflow.add_edge("final_resolution", "job_change_detection")
    workflow.add_edge("job_change_detection", "icp_matching")
    workflow.add_edge("icp_matching", "email_validation")
    workflow.add_edge("email_validation", END)

    # 4. Compile the graph into a runnable app
    app = workflow.compile()

    # 5. Initialize the state and run the graph
    log_dir = setup_logging_directory(input_data)
    initial_state: ProfileAnalysisState = {
        "input_profile": input_data, "icp_description": input_data.get("icp", ""),
        "agent_log": [], "reasoning_log": [], "log_dir": log_dir, "log_counter": 1,
        "tavily_results": [], "linkup_results": [], "eval_agent1_conclusion": None, 
        "eval_agent2_conclusion": None, "eval_conversation_log": [],
        "consensus_reached": False, "evaluation_attempts": 0, "final_job_data": None,
        "is_job_change": None, "is_an_icp": None, "current_company": None,
        "probable_business_email": input_data.get("email"),
        "final_title": input_data.get("title"), "task_complete": False,
    }
    
    final_state = await app.ainvoke(initial_state)

    # Format and print the final output
    output = {
        "fn": final_state["input_profile"]["fn"], "ln": final_state["input_profile"]["ln"],
        "probableBusinessEmail": final_state.get("probable_business_email"),
        "title": final_state.get("final_title"),
        "isAJobChange": final_state.get("is_job_change"),
        "isAnICP": final_state.get("is_an_icp"),
        "currentCompany": final_state.get("current_company")
    }
    
    print("\n---FINAL OUTPUT---")
    print(json.dumps(output, indent=2))
    print(f"\n{'='*25} SCENARIO COMPLETE: {name.upper()} {'='*25}\n")


async def main():
    """Main function to run the simulations asynchronously."""
    if not os.getenv("GEMINI_API_KEY") or not os.getenv("TAVILY_API_KEY") or not os.getenv("LINKUP_API_KEY"):
        print("\nWARNING: Ensure GEMINI_API_KEY, TAVILY_API_KEY, and LINKUP_API_KEY are set in your .env file.")
        return

    input_3 = {
        "fn": "Rohan", "ln": "Bhagwat", "company": "BDO in India", "location": "pune",
        "email": "", "title": "",
        "icp": "The person must be in a senior software engineering or management role."
    }

    await run_graph("Example 3: Incomplete Data", input_3)

if __name__ == "__main__":
    asyncio.run(main())