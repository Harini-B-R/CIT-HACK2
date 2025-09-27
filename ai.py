import streamlit as st
import pandas as pd
import numpy as np
import time
import json
import random
import sqlite3
from openai import OpenAI
import plotly.express as px
from typing import Optional, Tuple

# Set page config early for wide layout and title
st.set_page_config(
    page_title="AI Onboarding System",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- NEW: Inject CSS for custom styling (Requires .streamlit/styles.css) ---
try:
    with open(".streamlit/styles.css") as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)
except FileNotFoundError:
    st.warning("⚠️ styles.css not found in .streamlit/ directory. Using default Streamlit styles.")
# --- END NEW CODE ---

# --- 1. CONFIGURATION & DATA LOADING ---

DB_FILE = 'onboarding_db.db'
CSV_FILE = 'training_data.csv'

ONBOARDING_STAGES = {}

def load_onboarding_stages():
    global ONBOARDING_STAGES
    try:
        # Load training data
        df = pd.read_csv(CSV_FILE)
        df.columns = df.columns.str.strip().str.lower()
        MANDATORY_COLS = ['action', 'name', 'title']
        if not all(col in df.columns for col in MANDATORY_COLS):
            missing = [col for col in MANDATORY_COLS if col not in df.columns]
            raise ValueError(f"Missing mandatory columns: {missing}.")
        
        # Aggregate microlearning points for the AI knowledge base
        all_knowledge_points = []
        for _, row in df.iterrows():
            main_topic = row.get('topic', row['title'])
            all_knowledge_points.append(f"**Source Topic:** {main_topic}")
            for col in df.columns:
                if pd.notna(row[col]):
                    if col not in MANDATORY_COLS and col != 'step': 
                        display_col_name = col.replace('_', ' ').title()
                        if col.startswith('microlearning'):
                            all_knowledge_points.append(f"- {row[col]}")
                        else:
                            all_knowledge_points.append(f"- **{display_col_name}:** {row[col]}")
            all_knowledge_points.append("---")
        if all_knowledge_points and all_knowledge_points[-1] == "---":
            all_knowledge_points.pop()

        # Split knowledge into 5 modules for the 5-step flow
        num_points = len(all_knowledge_points)
        chunk_size = max(1, num_points // 5)
        module_chunks = [all_knowledge_points[i:i + chunk_size] for i in range(0, num_points, chunk_size)]
        module_chunks = module_chunks[:5] # Limit to 5 chunks

        FIVE_MILESTONES = {
            1: {"name": "Contract & Compliance", "action": "Confirm Contract Review", "topic": "Legal Documents & Terms"},
            2: {"name": "Tool Access & Setup", "action": "Confirm Tools Provisioned", "topic": "Slack, Portal, and Logins"},
            3: {"name": "Core Product Training", "action": "Finish Course", "topic": "Product Knowledge & Certification"},
            4: {"name": "Launch Readiness Review", "action": "Submit Readiness Check", "topic": "Marketing & Sales Strategy"},
            5: {"name": "Initial Order Placement", "action": "Place First Order", "topic": "Logistics & Payment Terms"},
        }

        stages = {}
        total_steps = len(FIVE_MILESTONES)
        for step_num, milestone in FIVE_MILESTONES.items():
            percent = int((step_num / total_steps) * 100)
            current_chunk = module_chunks[step_num - 1] if step_num <= len(module_chunks) else []
            summary_points = current_chunk
            if current_chunk:
                summary_points.insert(0, f"**Summary of all original lessons related to {milestone['topic']}**:")
            else:
                summary_points = [f"No detailed lessons aggregated for {milestone['topic']} yet. Ask the chatbot!"]

            stages[step_num] = {
                "name": milestone["name"], 
                "percent": percent, 
                "action": milestone["action"], 
                "topic": milestone["topic"],
                "module_content": {
                    "title": f"Module {step_num}: {milestone['name']}",
                    "microlearning": summary_points
                }
            }
        ONBOARDING_STAGES = stages
        return True
    except FileNotFoundError:
        st.error(f"Error: The training file '{CSV_FILE}' was not found. Please create a file with columns like 'action', 'name', 'title', and 'microlearning_point_1'.")
        st.stop()
    except Exception as e:
        st.error(f"Error loading training data: {e}")
        st.stop()

load_onboarding_stages()

# Mock data for Vendor View, includes distributors not in the DB yet
MOCK_DISTRIBUTORS = [
    {"id": "D-NY-101", "name": "Global Tech NYC", "city": "New York", "email": "distributor@gt.com", "last_action_days_ago": 7, "chat_sessions": 12, "avg_pms": 65, "status": "In Progress"},
    {"id": "D-BER-205", "name": "Euro Connect Berlin", "city": "Berlin", "email": "berlin@ec.com", "last_action_days_ago": 2, "chat_sessions": 2, "avg_pms": 85, "status": "Pending Contract"},
    {"id": "D-TOK-312", "name": "Pacific Sales Tokyo", "city": "Tokyo", "email": "tokyo@ps.com", "last_action_days_ago": 0, "chat_sessions": 25, "avg_pms": 100, "status": "Complete"},
    {"id": "D-NY-440", "name": "Coastal Dist. NY", "city": "New York", "email": "coastal@cd.com", "last_action_days_ago": 15, "chat_sessions": 0, "avg_pms": 40, "status": "Tool Delay"},
]

TOOL_LINKS = {
    "Contract": "https://secure-esign.vendor.com/agreement",
    "Slack": "https://slack.com/vendor-invite-free",
    "Portal": "https://portal.vendor.com/login?temp_pass=ABCD123",
    "Training": "https://notion.so/vendor-academy-course",
}

# --- 1.1 DATABASE FUNCTIONS ---

def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            email TEXT PRIMARY KEY,
            password TEXT NOT NULL,
            name TEXT NOT NULL,
            role TEXT NOT NULL,
            distributor_step INTEGER DEFAULT 1
        )
    ''')
    conn.commit()
    conn.close()

init_db()

def register_user(email, password, name, role):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    try:
        default_step = 1 if role == 'distributor' else 0
        c.execute("INSERT INTO users (email, password, name, role, distributor_step) VALUES (?, ?, ?, ?, ?)",
                  (email, password, name, role, default_step))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()

def authenticate_user(email, password):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT email, name, role, distributor_step FROM users WHERE email=? AND password=?", (email, password))
    user_data = c.fetchone()
    conn.close()
    if user_data:
        return {"email": user_data[0], "name": user_data[1], "role": user_data[2], "distributor_step": user_data[3]}
    return None

def update_distributor_step_in_db(email, new_step):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("UPDATE users SET distributor_step = ? WHERE email = ?", (new_step, email))
    conn.commit()
    conn.close()

# --- 2. SESSION & AUTHENTICATION MANAGEMENT ---

def initialize_session_state():
    if 'logged_in' not in st.session_state: st.session_state.logged_in = False
    if 'user_role' not in st.session_state: st.session_state.user_role = None
    if 'user_name' not in st.session_state: st.session_state.user_name = None
    if 'user_email' not in st.session_state: st.session_state.user_email = None
    if 'auth_mode' not in st.session_state: st.session_state.auth_mode = 'login' # Default to login
    if 'distributor_step' not in st.session_state: st.session_state.distributor_step = 0
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = [{"role": "agent", "content": "Hello! I am your AI Onboarding Agent. Ask me anything about the training modules, contracts, or portal access."}]
    # Cache for AI module outputs so vendor and distributor share same guidance
    if 'ai_module_cache' not in st.session_state:
        st.session_state.ai_module_cache = {}  # keys: (email_or_id, step) -> [module1,...,module5]

def handle_login(email, password):
    user_data = authenticate_user(email, password)
    if user_data:
        st.session_state.logged_in = True
        st.session_state.user_role = user_data["role"]
        st.session_state.user_name = user_data["name"]
        st.session_state.user_email = user_data["email"]
        st.session_state.distributor_step = user_data["distributor_step"] if user_data["role"]=='distributor' else 0
        st.toast(f"Welcome back, {st.session_state.user_name}!", icon="👋")
        time.sleep(0.5)
        st.rerun()
    else:
        st.error("Invalid email or password.")

def handle_logout():
    for key in ['logged_in', 'user_role', 'user_name', 'user_email', 'distributor_step', 'chat_history', 'auth_mode']:
        if key in st.session_state: del st.session_state[key]
    # keep ai_module_cache across sessions? we will remove as well for simplicity
    if 'ai_module_cache' in st.session_state: del st.session_state['ai_module_cache']
    st.toast("Logged out successfully.", icon='👋')
    time.sleep(1)
    st.rerun()


# --- UPDATED: Dedicated Auth Page Function (No Radio Button) ---
def auth_page():
    # Use columns to center the login/register box
    col_empty1, col_form, col_empty2 = st.columns([1, 1.5, 1])

    with col_form:
        st.title("🤝 Vendor Onboarding Portal")
        st.markdown('<div class="auth-container">', unsafe_allow_html=True)
        
        # --- Authentication Mode Toggle (Replaced Radio Button) ---
        col_login, col_register = st.columns(2)
        
        mode = st.session_state.auth_mode

        # Toggle buttons
        with col_login:
            if st.button("I Have an Account (Login)", key='btn_login_mode', use_container_width=True, type='primary' if mode == 'login' else 'secondary'):
                st.session_state.auth_mode = 'login'
                st.rerun()
        with col_register:
            if st.button("I'm New (Register)", key='btn_register_mode', use_container_width=True, type='primary' if mode == 'register' else 'secondary'):
                st.session_state.auth_mode = 'register'
                st.rerun()

        st.subheader(f"{mode.capitalize()}")
        
        with st.form("auth_form"):
            email = st.text_input("Email", key='auth_email_input')
            password = st.text_input("Password", type='password', key='auth_password_input')

            name = None
            role = None

            if mode == "register":
                name = st.text_input("Full Name", key='reg_name')
                role = st.selectbox("Role", ["distributor", "vendor"], key='reg_role')

            submitted = st.form_submit_button(mode.capitalize())

            if submitted:
                if mode == "login":
                    handle_login(email, password)
                else:
                    if not name or not role:
                        st.error("Name and Role are required for registration.")
                    elif register_user(email, password, name, role):
                        st.success("✅ Registered successfully. Please switch to Login mode.")
                        st.session_state.auth_mode = 'login' 
                    else:
                        st.error("Email already exists!")

        st.markdown('</div>', unsafe_allow_html=True)
    
    # Hide the default sidebar when on the auth page
    st.sidebar.empty()

# --- 3. OPENAI GPT INTEGRATION ---

@st.cache_resource
def get_openai_client():
    try:
        # Assumes openai_api_key is set in .streamlit/secrets.toml
        return OpenAI(api_key=st.secrets["openai_api_key"])
    except KeyError:
        st.error("Missing OpenAI API key in `.streamlit/secrets.toml`. Chatbot functionality is disabled.")
        # Return a mock client object with compatible interface
        class MockOpenAI:
            class Chat:
                class Completions:
                    def create(self, **kwargs):
                        class MockResponse:
                            class Choice:
                                def __init__(self): 
                                    self.message = type('obj', (), {'content': "GPT is disabled: Please provide a valid OpenAI API key in .streamlit/secrets.toml"})
                            def __init__(self):
                                self.choices = [MockOpenAI.Chat.Completions.create.__self__.Choice()] if hasattr(MockOpenAI.Chat.Completions.create, "__self__") else [type('x',(),{'message': type('y',(),{'content':"GPT is disabled: Please provide a valid OpenAI API key in .streamlit/secrets.toml"})})()]
                        return MockResponse()
                def __init__(self):
                    self.completions = MockOpenAI.Chat.Completions()
            def __init__(self):
                self.chat = MockOpenAI.Chat()
        return MockOpenAI()
    except Exception as e:
        st.error(f"Error initializing OpenAI client: {e}")
        return None

# We will produce structured 5-module outputs. Cache by (key, step).
@st.cache_data(ttl=60*60)  # cache for 1 hour (adjust as desired)
def generate_ai_modules_for_step(step: int, identity_key: str, role_view: str, knowledge_points: list) -> Tuple[str, list]:
    """
    Generate AI output for a step and return (raw_text, [module1,...,module5]).
    identity_key: a string identifying the distributor or vendor view (e.g., email or vendor_id)
    role_view: "distributor" or "vendor" to slightly modify prompt
    knowledge_points: list of microlearning strings to include in prompt
    """
    client = get_openai_client()
    # Build a compact knowledge base text from microlearning bullet points
    kb_text = "\n".join(knowledge_points) if knowledge_points else "No microlearning points available."

    # The system instruction enforces 5 modules and asks to separate modules with the marker ===MODULE===
    system_prompt = (
        "You are a Vendor Onboarding Assistant. For the given onboarding step, produce "
        "exactly 5 small modules. Each module should be short (1-4 sentences) and focused. "
        "Separate modules with the line: ===MODULE===\n\n"
        "Modules required:\n"
        "1) Brief: What this step is\n"
        "2) Brief: Why it matters\n"
        "3) Brief: What to do now (actionable steps)\n"
        "4) Key microlearning points (use the provided knowledge base bullets; keep it short)\n"
        "5) AI tips / best practices (practical quick tips)\n\n"
        "Keep language simple and direct. Do NOT add extra modules. Do NOT output JSON—just the five modules separated by ===MODULE===."
    )

    user_message = f"""
    Role view: {role_view}
    Identity key: {identity_key}
    Step number: {step}
    Knowledge base (microlearning bullet points):
    {kb_text}

    Please create the 5 modules following the instructions above.
    """

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            temperature=0.2,
            max_tokens=500,
        )

        raw = resp.choices[0].message.content.strip()
        # Split by marker
        parts = [p.strip() for p in raw.split("===MODULE===") if p.strip()]
        # If the model didn't use markers, attempt splitting by double newlines and pad/truncate to 5
        if len(parts) != 5:
            alt_parts = [p.strip() for p in raw.split("\n\n") if p.strip()]
            # Normalize to 5 parts:
            if len(alt_parts) >= 5:
                parts = alt_parts[:5]
            else:
                # pad with empty strings
                while len(alt_parts) < 5:
                    alt_parts.append("")
                parts = alt_parts
        # Ensure length exactly 5
        if len(parts) > 5:
            parts = parts[:5]
        elif len(parts) < 5:
            parts += [""] * (5 - len(parts))

        return raw, parts
    except Exception as e:
        err_text = f"⚠️ GPT Error: {e}"
        return err_text, [err_text]*5

def get_cached_or_generate_modules(step: int, identity_key: str, role_view: str) -> list:
    """
    Returns a list of 5 module strings for given (identity_key, step).
    Uses st.session_state.ai_module_cache to avoid repeated generation calls during app runtime.
    Also uses generate_ai_modules_for_step (which is cached at function level).
    """
    cache_key = f"{identity_key}::step::{step}::view::{role_view}"
    if 'ai_module_cache' not in st.session_state:
        st.session_state.ai_module_cache = {}
    if cache_key in st.session_state.ai_module_cache:
        return st.session_state.ai_module_cache[cache_key]

    # Acquire microlearning points from ONBOARDING_STAGES to pass to the model
    knowledge_points = []
    if step in ONBOARDING_STAGES:
        knowledge_points = ONBOARDING_STAGES[step]['module_content'].get('microlearning', [])
    else:
        knowledge_points = ["No step-specific microlearning available."]

    _, modules = generate_ai_modules_for_step(step=step, identity_key=identity_key, role_view=role_view, knowledge_points=knowledge_points)
    st.session_state.ai_module_cache[cache_key] = modules
    return modules

# --- 4. DISTRIBUTOR VIEW (Chatbot at Bottom) ---

def distributor_view():
    st.title(f"🤖 Welcome, {st.session_state.user_name}! Your Guided AI Onboarding Assistant")

    current_step_num = st.session_state.distributor_step
    max_steps = len(ONBOARDING_STAGES)

    # --- AI STATUS SUMMARY ---
    if current_step_num <= max_steps:
        step_data = ONBOARDING_STAGES[current_step_num]
        st.subheader("📌 Your Current Onboarding Status")
        st.progress(step_data['percent']/100.0, text=f"Step {current_step_num}/{max_steps}: {step_data['name']}")

        # Use caching function to fetch/generate 5 modules
        identity_key = st.session_state.user_email or st.session_state.user_name or "anonymous_distributor"
        modules = get_cached_or_generate_modules(step=current_step_num, identity_key=identity_key, role_view="distributor")

        st.markdown("### 🧩 AI Guidance — 5 Modules")
        for idx, mod in enumerate(modules, start=1):
            with st.expander(f"Module {idx}"):
                # The microlearning bullets may be present in module 4; show raw content
                st.markdown(mod)
    else:
        st.success("🎉 You have completed all onboarding steps! You are now a certified partner.")
        identity_key = st.session_state.user_email or st.session_state.user_name or "anonymous_distributor"
        # Use step = max_steps + 1 to generate a final guidance set
        modules = get_cached_or_generate_modules(step=max_steps+1, identity_key=identity_key, role_view="distributor")
        st.markdown("### 🧩 AI Final Guidance")
        for idx, mod in enumerate(modules, start=1):
            with st.expander(f"Module {idx}"):
                st.markdown(mod)

    st.markdown("---")

    # --- ACTION BUTTON (Advance Step) ---
    if current_step_num in ONBOARDING_STAGES:
        action_text = ONBOARDING_STAGES[current_step_num]['action']
        if st.button(f"✅ {action_text}", key=f"btn_step_{current_step_num}", use_container_width=True):
            simulate_step_completion(current_step_num)

        # Helpful quick links for certain steps (keep your existing TOOL_LINKS behavior)
        if current_step_num == 1:
            st.link_button("Go to Contract e-Sign", TOOL_LINKS['Contract'])
        elif current_step_num == 2:
            st.caption(f"Temporary Access Granted (Valid for 48 hrs):")
            st.link_button("Access Slack Workspace", TOOL_LINKS['Slack'])
            st.link_button("Access Distributor Portal", TOOL_LINKS['Portal'])
        elif current_step_num == 3:
            st.link_button("Go to Training Course (Notion/Google Site)", TOOL_LINKS['Training'])
            st.caption("Complete the course, then click the action above.")

    # --- AI CHATBOT ---
    st.markdown("---")
    st.subheader("💬 Training Q&A Chatbot")
    st.markdown("_Trained on the company's onboarding modules. Ask your questions below._")

    # Display chat history in a scrollable container
    chat_container = st.container()
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    # Input box
    if prompt := st.chat_input("Ask a doubt about your training/access...", key='distributor_chat_input'):
        st.session_state.chat_history.append({"role":"user","content":prompt})
        st.rerun() 

    # Handle API call if the last message was from the user
    if st.session_state.chat_history and st.session_state.chat_history[-1]["role"] == "user":
        user_prompt = st.session_state.chat_history[-1]["content"]
        # Build a more contextual user prompt that informs the model it must rely on onboarding modules
        contextual_prompt = (
            f"You are speaking to distributor {st.session_state.user_name}. The company's onboarding modules are the only allowed knowledge source. "
            f"User question: {user_prompt}\n\n"
            f"Use the relevant step's microlearning content if applicable and answer concisely."
        )
        with st.chat_message("agent"):
            with st.spinner("AI Agent is checking the Company Modules..."):
                client = get_openai_client()
                try:
                    resp = client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[
                            {"role": "system", "content": "You are a Vendor Onboarding Assistant. Be concise and reference only the provided modules."},
                            {"role": "user", "content": contextual_prompt}
                        ],
                        temperature=0.2,
                        max_tokens=400,
                    )
                    answer = resp.choices[0].message.content.strip()
                except Exception as e:
                    answer = f"⚠️ GPT Error: {e}"
                time.sleep(0.5)
                st.session_state.chat_history.append({"role":"agent","content":answer})
        st.rerun()

def simulate_step_completion(step_num):
    max_steps = len(ONBOARDING_STAGES)
    with st.spinner(f"Validating {ONBOARDING_STAGES[step_num]['name']}..."):
        time.sleep(1.5)
    new_step = step_num+1 if step_num<max_steps else max_steps+1
    st.toast("Success! Step complete. Next milestone unlocked." if step_num<max_steps else "Training validated! Onboarding complete!", icon='🥳')
    if st.session_state.user_role=='distributor':
        update_distributor_step_in_db(st.session_state.user_email, new_step)
    st.session_state.distributor_step = new_step
    # Also update ai_module_cache keys association if needed:
    # For simplicity, we keep cached outputs; a new step will generate fresh modules on demand.
    st.rerun()

# --- 5. VENDOR VIEW & STATS (Updated with Graphs) ---

def calculate_pms(distributor):
    max_steps = len(ONBOARDING_STAGES)
    current_step = distributor.get('current_step', 1) 
    last_action_days_ago = distributor.get('last_action_days_ago', 0)
    chat_sessions = distributor.get('chat_sessions', 0)
    city = distributor.get('city', 'Virtual')

    if current_step > max_steps: return 100
    
    base_score = 90
    city_factor = 1.0
    if city == 'Tokyo': city_factor=1.15
    elif city == 'New York': city_factor=0.95
    
    days_delayed = last_action_days_ago
    delay_penalty_base = days_delayed * 2
    delay_penalty_factor = (max_steps - current_step + 1) / max_steps 
    delay_penalty = delay_penalty_base * delay_penalty_factor
    
    step_weight = current_step * (100 / max_steps) 
    engagement_bonus = chat_sessions * 0.5 
    
    pms = (base_score * city_factor) * (step_weight / 100) + engagement_bonus - delay_penalty
    
    return max(0,min(100,int(pms)))


def fetch_distributor_progress():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT email, name, distributor_step FROM users WHERE role='distributor'")
    db_distributors = c.fetchall()
    conn.close()
    distributors_list=[]
    
    for email,name,current_step in db_distributors:
        match=next((d for d in MOCK_DISTRIBUTORS if d['email']==email), None)
        
        # Use mock data if available, otherwise randomize
        last_action = match['last_action_days_ago'] if match else random.randint(0,30)
        chat_s = match['chat_sessions'] if match else random.randint(0,10)
        city_name = match['city'] if match else random.choice(['Virtual','San Jose','London'])
        status_text = "Complete" if current_step>len(ONBOARDING_STAGES) else (match['status'] if match else "In Progress")

        dist_data = {
            "id": match['id'] if match else f"D-AUTO-{random.randint(100,999)}",
            "name": name,
            "city": city_name,
            "email": email,
            "current_step": current_step,
            "last_action_days_ago": last_action,
            "chat_sessions": chat_s,
            "status": status_text,
        }
        dist_data['PMS'] = calculate_pms(dist_data)
        distributors_list.append(dist_data)

    return distributors_list

def calculate_stats(df, max_steps):
    total_distributors = len(df)
    avg_progress = df['Progress %'].mean() if total_distributors > 0 else 0
    avg_pms = df['PMS'].mean() if total_distributors > 0 else 0
    # Use sum of boolean for completion count
    completed_distributors = (df['current_step'] > max_steps).sum() 
    
    stuck_at_step_1 = (df['current_step'] == 1).sum()
    percent_stuck_at_step_1 = (stuck_at_step_1 / total_distributors) * 100 if total_distributors > 0 else 0
    
    return {
        "total_distributors": total_distributors,
        "avg_progress": f"{avg_progress:.1f}%",
        "avg_pms": f"{avg_pms:.0f}",
        "completed": completed_distributors,
        "stuck_at_step_1": f"{percent_stuck_at_step_1:.0f}%"
    }

def vendor_view():
    st.title("👁️ Vendor Cockpit: AI Onboarding Agent Overview")
    st.subheader(f"Hello, {st.session_state.user_name}. Global Distributor Network Tracking.")
    
    current_distributors_data = fetch_distributor_progress()
    max_steps = len(ONBOARDING_STAGES)
    
    if not current_distributors_data: 
        st.info("No distributors registered in the database yet."); 
        return
    
    df = pd.DataFrame(current_distributors_data)
    
    df['Progress %'] = df['current_step'].apply(
        lambda s: ONBOARDING_STAGES.get(s, {'percent':100})['percent'] if s<=max_steps else 100
    )
    
    stats = calculate_stats(df, max_steps)

    st.markdown("### 📊 Key Performance Indicators")
    col1, col2, col3, col4 = st.columns(4)
    
    col1.metric("Total Distributors", stats["total_distributors"])
    col2.metric("Avg. Onboarding Progress", stats["avg_progress"])
    col3.metric("Avg. Performance Score (PMS)", stats["avg_pms"], delta=f"of {stats['total_distributors'] * 100:.0f} max")
    col4.metric("Stuck at Step 1 (Contract)", stats["stuck_at_step_1"], delta_color="inverse")
    
    st.markdown("---")
    
    st.markdown("### 📈 Visual Analytics")
    
    # Use two columns for the graphs
    col_graph1, col_graph2 = st.columns(2)

    # 1. Progress Distribution Histogram
    with col_graph1:
        st.markdown("##### Progress Distribution by Step")
        # Ensure 'current_step' is displayed nicely
        df['Current Step Name'] = df['current_step'].apply(
            lambda s: ONBOARDING_STAGES[s]['name'] if s in ONBOARDING_STAGES else "Complete"
        )
        fig_hist = px.histogram(
            df, 
            x='Current Step Name', 
            title='Distributors by Current Onboarding Step',
            color='Current Step Name', # Color by the name for better distinction
            template="plotly_white"
        )
        fig_hist.update_layout(showlegend=False, xaxis_title="Onboarding Step")
        st.plotly_chart(fig_hist, use_container_width=True)

    # 2. PMS vs. Progress Scatter Plot
    with col_graph2:
        st.markdown("##### Performance Score (PMS) vs. Progress")
        fig_scatter = px.scatter(
            df, 
            x='Progress %', 
            y='PMS', 
            color='city', 
            hover_name='name',
            title='PMS Score by Progress % and Location',
            template="plotly_white",
            labels={'Progress %': 'Onboarding Progress (%)', 'PMS': 'Performance Score (PMS)'}
        )
        # Note: avoid setting explicit colors per your product constraint; small styling allowed
        fig_scatter.update_traces(marker=dict(size=12, opacity=0.8, line=dict(width=1, color='DarkSlateGrey')))
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown("---")
    
    display_df = df[['id','name','city','current_step','Progress %','last_action_days_ago','chat_sessions','PMS','status']]
    
    st.markdown("### 📋 Distributor Detail View")
    # Sort the table to show the most stuck distributors at the top
    display_df = display_df.sort_values(by=['current_step', 'last_action_days_ago'], ascending=[True, False])
    st.dataframe(display_df, use_container_width=True)
    st.markdown("---")
    st.info("💡 **PMS (Performance Milestone Score):** AI-Calculated from step completion, engagement (chat sessions), geographical factor, and delays (last action days ago).")

    st.markdown("---")
    st.subheader("🤖 AI Guidance Snapshot (per Distributor)")

    # Show AI guidance modules for top N distributors (or all)
    for dist in current_distributors_data:
        dist_key = dist['email'] or dist['id'] or dist['name']
        step = dist['current_step']
        st.markdown(f"#### {dist['name']} — Step {step}")
        if step <= max_steps:
            modules = get_cached_or_generate_modules(step=step, identity_key=dist_key, role_view="vendor")
            with st.expander("Open AI Guidance for this distributor"):
                for idx, mod in enumerate(modules, start=1):
                    st.markdown(f"**Module {idx}:** {mod}")
        else:
            st.success("✅ Completed onboarding")

# --- 6. MAIN APP EXECUTION ---

initialize_session_state()

# Control flow to show Auth Page or App Content
if not st.session_state.logged_in:
    auth_page()
else:
    # Sidebar only appears when logged in
    with st.sidebar:
        st.title("📌 Onboarding System")
        st.success(f"Logged in as {st.session_state.user_name} ({st.session_state.user_role})")
        if st.button("Logout", use_container_width=True): 
            handle_logout()
    
    # Main content view based on role
    if st.session_state.user_role=='distributor':
        distributor_view()
    else:
        vendor_view()
