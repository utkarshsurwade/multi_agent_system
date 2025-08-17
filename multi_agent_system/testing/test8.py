# works but need to check how evaluater are interacting with each other
# linkups expanded similar to tavily
# null null eval_agents consensus reached problem?
# works good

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

# Load environment variables from a .env file
load_dotenv()

# --- State Definition ---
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

# --- API Clients ---
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
linkup_client = LinkupClient(api_key=os.getenv("LINKUP_API_KEY")) 

# --- Logging Utilities ---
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
    state["log_counter"] += 1

# --- Gemini API Tool ---
async def call_gemini_llm(prompt: str, model_name: str, is_json: bool = False) -> str:
    """
    Calls the Gemini API with a given prompt, using the specified model.
    Retries with exponential backoff.
    """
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

# --- Data Fetching Agents ---
async def run_tavily_searches(state: ProfileAnalysisState) -> ProfileAnalysisState:
    """Runs Tavily searches in parallel based on available profile data."""
    print("---EXECUTING: Tavily Searches---")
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
                query=prompt, 
                max_results=5, 
                include_answer=True, 
                include_raw_content=True, 
                search_depth="basic"
            )
        except Exception as e:
            return {"error": f"Tavily search failed: {e}"}

    results = await asyncio.gather(*(search(p) for p in valid_prompts))
    # state["tavily_results"] = results
    tavily_answers = [dictt["answer"] for dictt in results]
    tavily_citatios=[citations_dictt["title"]+citations_dictt["content"] for dictt in results for citations_dictt in dictt["results"] ]
    state["tavily_results"] = {"tavily_answers":tavily_answers}#,"tavily_citations":tavily_citations}
    state["agent_log"].append("tavily_searches")
    
    await log_agent_activity(state, "tavily_searches", {"prompts": valid_prompts, "results": results})
    return state

async def run_linkup_searches(state: ProfileAnalysisState) -> ProfileAnalysisState:
    """
    Runs LinkUp searches in parallel using targeted prompts for each piece of available profile data,
    similar to the Tavily search agent.
    """
    print("---EXECUTING: LinkUp Searches ---")
    state["agent_log"].append("linkup_searches")
    
    profile = state["input_profile"]
    fn, ln = profile.get("fn"), profile.get("ln")

    # Create a list of targeted prompts, filtering out any where the data is missing.
    prompts = [
        f"Find the CURRENT/LATEST job (company and title) for professional {fn} {ln}, who previously worked at {profile['company']}" if profile.get("company") else None,
        f"Find the CURRENT/LATEST job (company and title) for professional {fn} {ln}, whose last known location was {profile['location']}" if profile.get("location") else None,
        f"Find the CURRENT/LATEST job (company and title) for professional {fn} {ln}, whose last known title was {profile['title']}" if profile.get("title") else None,
        f"Find the CURRENT/LATEST job (company and title) for professional {fn} {ln}, associated with the email {profile['email']}" if profile.get("email") else None,
    ]
    
    valid_prompts = [p for p in prompts if p]

    # If no valid information is available to form a prompt, skip the search.
    if not valid_prompts:
        print("---SKIPPING: LinkUp Searches - Not enough information provided.---")
        state["linkup_results"] = [{"info": "Skipped LinkUp search due to insufficient input data."}]
        await log_agent_activity(state, "linkup_search_skipped", {"reason": "Insufficient input data"})
        return state

    async def search(prompt: str):
        """Inner function to perform a single LinkUp search with error handling."""
        try:
            loop = asyncio.get_running_loop()
            # The LinkUp client may be synchronous, so we run it in an executor.
            linkup_response = await loop.run_in_executor(
                None,
                lambda: linkup_client.search(query=prompt, depth="standard", output_type="sourcedAnswer")
            )
            # Convert response to string to ensure it's JSON serializable for logging
            # return str(linkup_response)
            return {"linkup_answers":str(linkup_response.answer)}#,"linkup_citations":str(linkup_response.sources)}
        except Exception as e:
            # Return an error dictionary if a specific search fails
            return {"error": f"LinkUp search failed for prompt '{prompt}': {e}"}

    # Run all valid searches in parallel
    results = await asyncio.gather(*(search(p) for p in valid_prompts))
    state["linkup_results"] = results

    # print(f"---SUCCESS: LinkUp Search Complete ({len(results)} queries executed)---")
    await log_agent_activity(state, "linkup_searches", {"prompts": valid_prompts, "results": results})
        
    return state

# --- Evaluation Agents ---
async def eval_agent(state: ProfileAnalysisState, agent_id: int, model_name: str, other_agent_analysis: Optional[Dict]) -> ProfileAnalysisState:
    """
    Analyzes data, forms a conclusion with reasoning, and adds a concise summary to the conversation log.
    """
    print(f"---EXECUTING: Eval Agent {agent_id} ({model_name}) (Attempt: {state['evaluation_attempts']})---")
    
    external_data = state["tavily_results"] if agent_id == 1 else state["linkup_results"]
    source_name = "Tavily" if agent_id == 1 else "LinkUp"
    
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
        
    state[f"eval_agent{agent_id}_conclusion"] = analysis
    state["reasoning_log"].append({f"eval_agent_{agent_id}": analysis})
    
    # MODIFICATION: Create a concise entry for the conversation log file.
    conversation_log_entry = {
        "attempt": state['evaluation_attempts'],
        "agent_id": agent_id,
        "reasoning": analysis.get("reasoning"),
        "conclusion": analysis.get("conclusion")
    }
    state["eval_conversation_log"].append(conversation_log_entry)
    
    return state

async def eval_agent3_final_resolution(state: ProfileAnalysisState) -> ProfileAnalysisState:
    """Final evaluation agent to resolve conflicts between Tavily and LinkUp interpretations."""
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
    print(f"---Using Final Resolution Model: {model_name}---")
    response_str = await call_gemini_llm(prompt, model_name, is_json=True)
    
    try:
        final_data = json.loads(response_str)
    except (json.JSONDecodeError, TypeError):
        final_data = {"company": None, "title": None, "error": "Final resolution failed", "raw_response": response_str}
        
    state["final_job_data"] = final_data
    state["agent_log"].append("eval_agent3")
    
    await log_agent_activity(state, "eval_agent_3_final_resolution", {
        "model_name": model_name,
        "inputs": {
            "tavily_results": state['tavily_results'],
            "linkup_results": state['linkup_results'],
            "eval_agent1_analysis": state['eval_agent1_conclusion'],
            "eval_agent2_analysis": state['eval_agent2_conclusion'],
        },
        "prompt": prompt, "response_text": response_str, "final_data": final_data
    })
    return state

# --- Functional Agents (Post-Consensus) ---
async def job_change_detection_agent(state: ProfileAnalysisState) -> ProfileAnalysisState:
    """Determines job change based on the final, agreed-upon data."""
    print("---EXECUTING: Job Change Detection Agent---")
    input_company = state["input_profile"].get("company")
    found_company = state.get("final_job_data", {}).get("company")

    if not input_company or not found_company:
        state["is_job_change"] = False
        state["current_company"] = found_company or input_company
        await log_agent_activity(state, "job_change_detection", {"reason": "Insufficient company data", "is_job_change": state["is_job_change"]})
        return state

    prompt = f"""
    Analyze if the company '{found_company}' is the same as '{input_company}'.
    Consider direct matches, known rebranding, mergers, or acquisitions.
    For example, 'BuyerAssist' is a known rebrand of 'getboomerang.ai'.
    Answer with a single JSON object: {{"is_same": boolean}}.
    """
    response_str = await call_gemini_llm(prompt, "gemini-2.0-flash-lite", is_json=True)
    
    try:
        is_same = json.loads(response_str).get("is_same", True)
    except (json.JSONDecodeError, TypeError):
        is_same = input_company.lower() == found_company.lower()

    state["is_job_change"] = not is_same
    state["current_company"] = found_company
    
    await log_agent_activity(state, "job_change_detection", {
        "input_company": input_company, "found_company": found_company, "prompt": prompt, 
        "response_text": response_str, "is_same": is_same, "is_job_change": state["is_job_change"]
    })
    return state

async def icp_matching_agent(state: ProfileAnalysisState) -> ProfileAnalysisState:
    """Checks if the final job title matches the ICP criteria."""
    print("---EXECUTING: ICP Matching Agent---")
    title = state.get("final_job_data", {}).get("title")
    icp = state["icp_description"]

    if not title:
        state["is_an_icp"] = False
        state["final_title"] = None
        await log_agent_activity(state, "icp_matching", {"reason": "No final title found", "is_an_icp": False})
        return state

    prompt = f"""
    Does the job title '{title}' match the Ideal Customer Profile description: '{icp}'?
    Answer with a single JSON object: {{"is_match": boolean}}.
    """
    response_str = await call_gemini_llm(prompt, "gemini-1.5-flash", is_json=True)
    
    try:
        is_match = json.loads(response_str).get("is_match", False)
    except (json.JSONDecodeError, TypeError):
        is_match = False

    state["is_an_icp"] = is_match
    state["final_title"] = title
    
    await log_agent_activity(state, "icp_matching", {
        "title": title, "icp_description": icp, "prompt": prompt, 
        "response_text": response_str, "is_match": is_match
    })
    return state

async def email_validation_agent(state: ProfileAnalysisState) -> ProfileAnalysisState:
    """Generates a probable business email if a job change occurred."""
    print("---EXECUTING: Email Validation Agent---")
    if not state.get("is_job_change"):
        state["probable_business_email"] = state["input_profile"]["email"]
        await log_agent_activity(state, "email_generation", {"reason": "No job change detected", "email": state["probable_business_email"]})
        return state
        
    fn, ln = state["input_profile"]["fn"], state["input_profile"]["ln"]
    company = state.get("current_company")

    if not company:
        state["probable_business_email"] = None
        await log_agent_activity(state, "email_generation", {"reason": "No current company found", "email": None})
        return state

    prompt = f"Based on the name '{fn} {ln}' and the company '{company}', what is the most probable business email address format (e.g., first.last@company.com)? Then, generate the email. Return only the final email address."
    email = (await call_gemini_llm(prompt, "gemini-2.0-flash")).strip()
    state["probable_business_email"] = email
    
    await log_agent_activity(state, "email_generation", {
        "reason": "Job change detected", "first_name": fn, "last_name": ln, 
        "company": company, "prompt": prompt, "generated_email": email
    })
    return state

# --- Orchestrator ---
async def run_simulation(name: str, input_data: Dict):
    """Initializes and runs the multi-agent simulation."""
    print(f"\n{'='*25} RUNNING SCENARIO: {name.upper()} {'='*25}")
    
    log_dir = setup_logging_directory(input_data)
    
    initial_state: ProfileAnalysisState = {
        "input_profile": input_data, "icp_description": input_data.get("icp", ""),
        "agent_log": [], "reasoning_log": [],
        "log_dir": log_dir, "log_counter": 1,
        "tavily_results": [], "linkup_results": [],
        "eval_agent1_conclusion": None, "eval_agent2_conclusion": None,
        "eval_conversation_log": [],
        "consensus_reached": False, "evaluation_attempts": 0, "final_job_data": None,
        "is_job_change": None, "is_an_icp": None, "current_company": None,
        "probable_business_email": input_data.get("email"),
        "final_title": input_data.get("title"), "task_complete": False,
    }

    print("\n---PHASE 1: Parallel Data Fetching---")
    results = await asyncio.gather(
        run_tavily_searches(initial_state),
        run_linkup_searches(initial_state)
    )
    current_state = {k: v for d in results for k, v in d.items()}

    print("\n---PHASE 2: Iterative Evaluation for Consensus---")
    MAX_EVAL_ATTEMPTS = 5
    eval_model = "gemini-2.5-flash"

    for i in range(MAX_EVAL_ATTEMPTS):
        current_state["evaluation_attempts"] += 1
        
        eval1_task = eval_agent(current_state, 1, eval_model, current_state["eval_agent2_conclusion"])
        eval2_task = eval_agent(current_state, 2, eval_model, current_state["eval_agent1_conclusion"])
        
        eval_results = await asyncio.gather(eval1_task, eval2_task)
        current_state.update(eval_results[0])
        current_state.update(eval_results[1])

        c1 = current_state["eval_agent1_conclusion"]
        c2 = current_state["eval_agent2_conclusion"]
        c1_conclusion = c1.get("conclusion") if isinstance(c1, dict) else None
        c2_conclusion = c2.get("conclusion") if isinstance(c2, dict) else None

        if (c1_conclusion and c2_conclusion and 
            c1_conclusion.get("company") == c2_conclusion.get("company") and 
            c1_conclusion.get("title") == c2_conclusion.get("title")):
            
            print(f"---CONSENSUS REACHED in {current_state['evaluation_attempts']} attempts.---")
            current_state["consensus_reached"] = True
            current_state["final_job_data"] = c1_conclusion
            break
        else:
            print(f"---No consensus on attempt {current_state['evaluation_attempts']}. Re-evaluating.---")
            
    if not current_state["consensus_reached"]:
        print("\n---PHASE 2a: Consensus Failed. Escalating to Final Resolution Agent.---")
        current_state = await eval_agent3_final_resolution(current_state)

    await log_agent_activity(
        current_state,
        "eval_agent_conversation",
        {"conversation": current_state["eval_conversation_log"]}
    )

    print("\n---PHASE 3: Final Analysis---")
    current_state = await job_change_detection_agent(current_state)
    current_state = await icp_matching_agent(current_state)
    current_state = await email_validation_agent(current_state)

    output = {
        "fn": current_state["input_profile"]["fn"], "ln": current_state["input_profile"]["ln"],
        "probableBusinessEmail": current_state.get("probable_business_email"),
        "title": current_state.get("final_title"),
        "isAJobChange": current_state.get("is_job_change"),
        "isAnICP": current_state.get("is_an_icp"),
        "currentCompany": current_state.get("current_company")
    }
    
    print("\n---FINAL OUTPUT---")
    print(json.dumps(output, indent=2))
    print(f"\n{'='*25} SCENARIO COMPLETE: {name.upper()} {'='*25}\n")

# --- Main Execution ---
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

    await run_simulation("Example 3: Incomplete Data", input_3)

if __name__ == "__main__":
    asyncio.run(main())