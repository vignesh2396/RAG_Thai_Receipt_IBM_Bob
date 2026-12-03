"""
app.py — Thai Recipe Generator Agent
=====================================
A production-ready Streamlit application that wraps an IBM Watsonx Orchestrate
RAG agent specialised in authentic Thai cuisine.  The agent is backed by a
proprietary knowledge base of Thai recipes and culinary techniques, covering:

  • Central Thai  • Northern (Lanna)  • Isaan  • Royal Thai  • Southern Thai

Key capabilities surfaced through this UI:
  - Recipe retrieval & generation from the RAG knowledge base
  - Ingredient substitution advice
  - Portion scaling for any number of covers
  - Dish cost estimation for restaurant kitchen use
  - Step-by-step training guides for kitchen staff
  - Full conversation history within a session

IBM Cloud integration:
  1. IBM IAM — exchange IBM_CLOUD_API_KEY for a short-lived bearer token
  2. Watsonx Orchestrate Chat API — send user messages to the deployed agent
     and stream/receive structured responses

All credentials are loaded from a .env file (never hard-coded).

Usage:
    streamlit run app.py
"""

# ---------------------------------------------------------------------------
# Standard-library imports
# ---------------------------------------------------------------------------
import os
import uuid
import json
import time
import logging
from datetime import datetime
from typing import Optional

# ---------------------------------------------------------------------------
# Third-party imports
# ---------------------------------------------------------------------------
import requests
import streamlit as st
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# ---------------------------------------------------------------------------
# Logging setup — writes to stdout so Cloud Foundry / container logs capture it
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("thai_recipe_agent")

# ---------------------------------------------------------------------------
# Load environment variables from .env (silently ignored if file absent,
# e.g. when env-vars are injected directly by the container platform)
# ---------------------------------------------------------------------------
load_dotenv()

# ---------------------------------------------------------------------------
# Configuration — read once at module level so hot-reload doesn't re-fetch
# ---------------------------------------------------------------------------
IBM_CLOUD_API_KEY: str       = os.getenv("IBM_CLOUD_API_KEY", "")
IBM_CLOUD_PROJECT_ID: str    = os.getenv("IBM_CLOUD_PROJECT_ID", "")
IBM_CLOUD_REGION_URL: str    = os.getenv("IBM_CLOUD_REGION_URL", "https://us-south.ml.cloud.ibm.com")
WXO_API_KEY: str             = os.getenv("WATSONX_ORCHESTRATE_API_KEY", "")
WXO_URL: str                 = os.getenv("WATSONX_ORCHESTRATE_URL", "").rstrip("/")
AGENT_UUID: str              = os.getenv("AGENT_UUID", "")
APP_TITLE: str               = os.getenv("APP_TITLE", "Thai Recipe AI Chef")
DEFAULT_COVERS: int          = int(os.getenv("DEFAULT_COVERS", "4"))
MAX_HISTORY_TURNS: int       = int(os.getenv("MAX_HISTORY_TURNS", "50"))

# IBM IAM token endpoint (global — not region-specific)
IAM_TOKEN_URL: str = "https://iam.cloud.ibm.com/identity/token"

# Watsonx Orchestrate runs endpoint
# POST /v1/orchestrate/runs  (SaaS — agent selected via agent_id in the request body)
# The SDK appends /v1/orchestrate automatically; WXO_URL must be the bare instance base URL.
WXO_CHAT_ENDPOINT: str = f"{WXO_URL}/v1/orchestrate/runs"

# ---------------------------------------------------------------------------
# Thai cuisine region metadata — used for the quick-access pill buttons
# ---------------------------------------------------------------------------
CUISINE_REGIONS = [
    {"label": "Central Thai",   "emoji": "🏙️", "example": "Pad Thai, Green Curry, Tom Kha Gai"},
    {"label": "Northern (Lanna)","emoji": "🏔️", "example": "Khao Soi, Sai Oua, Nam Prik Ong"},
    {"label": "Isaan",          "emoji": "🌾", "example": "Som Tam, Larb, Sticky Rice"},
    {"label": "Royal Thai",     "emoji": "👑", "example": "Miang Kham, Chuchee Curry, Thong Yip"},
    {"label": "Southern Thai",  "emoji": "🌊", "example": "Massaman Curry, Gaeng Tai Pla, Roti"},
]

# Quick-prompt templates shown as suggestion chips
QUICK_PROMPTS = [
    "🍜  Give me an authentic Pad Thai recipe for {covers} covers",
    "🌿  Substitute galangal — what can I use instead?",
    "📐  Scale my green curry recipe to {covers} covers",
    "💰  Estimate the food cost for Tom Yum Goong per cover",
    "👨‍🍳  Write a training guide for making Som Tam correctly",
    "🌶️  What makes Southern Thai curries different from Central?",
]

# ---------------------------------------------------------------------------
# ── IBM Cloud / Watsonx Orchestrate API layer ──────────────────────────────
# ---------------------------------------------------------------------------

class IBMAuthError(Exception):
    """Raised when IAM token acquisition fails."""

class WatsonxOrchestrateError(Exception):
    """Raised when the Orchestrate Chat API returns a non-2xx status."""


@retry(
    retry=retry_if_exception_type(requests.exceptions.ConnectionError),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    reraise=True,
)
def fetch_iam_token(api_key: str) -> str:
    """
    Exchange an IBM Cloud API key for a short-lived IAM bearer token.

    IBM IAM tokens are valid for ~60 minutes.  We cache the token and its
    expiry in Streamlit session state to avoid re-fetching on every message.

    Args:
        api_key: IBM Cloud API key (from .env → IBM_CLOUD_API_KEY)

    Returns:
        Bearer token string (without the "Bearer " prefix)

    Raises:
        IBMAuthError: when IAM returns a non-200 response
    """
    logger.info("Fetching IAM bearer token from %s", IAM_TOKEN_URL)
    response = requests.post(
        IAM_TOKEN_URL,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data={
            "grant_type":   "urn:ibm:params:oauth:grant-type:apikey",
            "apikey":        api_key,
        },
        timeout=15,
    )
    if response.status_code != 200:
        raise IBMAuthError(
            f"IAM token fetch failed — HTTP {response.status_code}: {response.text[:200]}"
        )
    payload = response.json()
    # 'access_token' is the JWT bearer token; 'expiration' is a Unix timestamp
    return payload["access_token"], int(payload.get("expiration", time.time() + 3600))


def get_valid_iam_token() -> str:
    """
    Return a cached IAM token, refreshing it when fewer than 5 minutes remain.

    Tokens are stored in st.session_state so they survive Streamlit re-runs
    within the same browser session but are not shared across users.
    """
    now = int(time.time())
    cached_token   = st.session_state.get("iam_token")
    cached_expiry  = st.session_state.get("iam_token_expiry", 0)

    # Refresh if no token or expiring within 5 minutes (300 seconds)
    if not cached_token or now >= cached_expiry - 300:
        token, expiry = fetch_iam_token(IBM_CLOUD_API_KEY)
        st.session_state["iam_token"]        = token
        st.session_state["iam_token_expiry"] = expiry
        logger.info("IAM token refreshed; expires at epoch %d", expiry)
    return st.session_state["iam_token"]


def _get_auth_headers() -> dict:
    """
    Return Authorization headers for the Watsonx Orchestrate SaaS API.

    The SaaS platform (watson-orchestrate.cloud.ibm.com) is an IBM Cloud
    service and uses IAM-based authentication.  The IBM Cloud API key must be
    exchanged for a short-lived IAM JWT at iam.cloud.ibm.com; that JWT is then
    sent as a Bearer token.  This matches the official ibm-watsonx-orchestrate
    SDK: ServiceInstance._get_authenticator() selects IAMAuthenticator for
    .cloud.ibm.com URLs, and instantiate_client() passes the resulting JWT
    into BaseAPIClient as api_key, which sends "Bearer <jwt>".

    Raises:
        WatsonxOrchestrateError: if the IAM token exchange fails.
    """
    try:
        token = get_valid_iam_token() if IBM_CLOUD_API_KEY else WXO_API_KEY
    except IBMAuthError as exc:
        raise WatsonxOrchestrateError(f"IAM token exchange failed: {exc}") from exc
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type":  "application/json",
        "Accept":        "application/json",
    }


def _extract_text_from_content(content) -> str:
    """
    Extract plain text from an Orchestrate message content field.

    The content field may be:
      - a plain string
      - a list of response objects: [{"response_type": "text", "text": "..."}]
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("response_type") == "text" and item.get("text"):
                    parts.append(item["text"])
                elif "text" in item:
                    parts.append(item["text"])
        return "\n\n".join(parts)
    return str(content)


@retry(
    retry=retry_if_exception_type(requests.exceptions.ConnectionError),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    reraise=True,
)
def call_orchestrate_agent(
    user_message: str,
    thread_id: str | None,
    covers: int,
) -> tuple[str, str]:
    """
    Send a user message to the Watsonx Orchestrate agent and return the reply.

    The SaaS Runs API is asynchronous — POST /runs returns a job ticket, not
    the answer.  The correct 3-step flow (from the official SDK chat_controller):

      1. POST /v1/orchestrate/runs
             body: { agent_id, thread_id, message: {role, content} }
             → returns { thread_id, run_id, ... }

      2. Poll GET /v1/orchestrate/runs/{run_id}
             → wait until status is "completed" or "failed"

      3. GET /v1/orchestrate/threads/{thread_id}/messages
             → find last assistant message → extract content text

    Args:
        user_message: The raw text typed by the user
        thread_id:    Session-scoped UUID for conversation continuity
        covers:       Current portion count from the sidebar slider

    Returns:
        The assistant's reply as a plain string

    Raises:
        WatsonxOrchestrateError: on HTTP errors or unexpected response shapes
    """
    logger.info(
        "Calling Orchestrate agent [thread=%s, covers=%d]",
        thread_id, covers,
    )

    headers = _get_auth_headers()

    # ── Step 1: create the run ────────────────────────────────────────────────
    # Omit thread_id on the first turn so Orchestrate creates a new thread.
    # On subsequent turns pass the server-issued thread_id for continuity.
    run_body: dict = {
        "agent_id": AGENT_UUID,
        "message": {
            "role":    "user",
            "content": user_message,
        },
    }
    if thread_id:
        run_body["thread_id"] = thread_id

    r = requests.post(WXO_CHAT_ENDPOINT, headers=headers, json=run_body, timeout=30)
    if r.status_code not in (200, 201):
        raise WatsonxOrchestrateError(
            f"Orchestrate API returned HTTP {r.status_code}: {r.text[:500]}"
        )

    run_data    = r.json()
    run_id      = run_data.get("run_id")
    returned_thread_id = run_data.get("thread_id", thread_id)
    logger.debug("Run created: run_id=%s thread_id=%s", run_id, returned_thread_id)

    if not run_id:
        raise WatsonxOrchestrateError(
            f"POST /runs did not return a run_id. Response: {json.dumps(run_data)[:300]}"
        )

    # ── Step 2: poll until the run completes ──────────────────────────────────
    poll_url      = f"{WXO_URL}/v1/orchestrate/runs/{run_id}"
    poll_interval = 2    # seconds between polls
    max_wait      = 120  # seconds total timeout
    elapsed       = 0

    while elapsed < max_wait:
        time.sleep(poll_interval)
        elapsed += poll_interval

        p = requests.get(poll_url, headers=headers, timeout=15)
        if p.status_code not in (200, 201):
            raise WatsonxOrchestrateError(
                f"Run status poll returned HTTP {p.status_code}: {p.text[:300]}"
            )

        status_data = p.json()
        run_status  = status_data.get("status", "").lower()
        logger.debug("Run %s status: %s (elapsed %ds)", run_id, run_status, elapsed)

        if run_status == "failed":
            error_msg = status_data.get("error", "unknown error")
            raise WatsonxOrchestrateError(f"Run failed: {error_msg}")

        if run_status == "completed":
            break
    else:
        raise WatsonxOrchestrateError(
            f"Run {run_id} did not complete within {max_wait}s"
        )

    # ── Step 3: fetch the thread messages and return the last assistant reply ─
    msgs_url = f"{WXO_URL}/v1/orchestrate/threads/{returned_thread_id}/messages"
    m = requests.get(msgs_url, headers=headers, timeout=15)
    if m.status_code not in (200, 201):
        raise WatsonxOrchestrateError(
            f"Thread messages returned HTTP {m.status_code}: {m.text[:300]}"
        )

    msgs_data = m.json()
    if isinstance(msgs_data, list):
        messages = msgs_data
    elif isinstance(msgs_data, dict) and "data" in msgs_data:
        messages = msgs_data["data"]
    else:
        messages = []

    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            text = _extract_text_from_content(msg.get("content", ""))
            if text:
                return text, returned_thread_id

    raise WatsonxOrchestrateError(
        f"No assistant reply found in thread {returned_thread_id}. "
        f"Messages: {json.dumps(msgs_data)[:300]}"
    )


# ---------------------------------------------------------------------------
# ── Streamlit page configuration ──────────────────────────────────────────
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🍜",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": (
            "**Thai Recipe AI Chef** — Powered by IBM Watsonx Orchestrate RAG.\n\n"
            "An expert culinary assistant for authentic Thai cuisine."
        ),
    },
)

# ---------------------------------------------------------------------------
# ── Global CSS — responsive, mobile-first design ──────────────────────────
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    /* ── Google Font import via data-safe inline style ── */
    @import url('https://fonts.googleapis.com/css2?family=Sarabun:wght@300;400;600;700&display=swap');

    /* ── Root variables ── */
    :root {
        --thai-red:     #C0392B;
        --thai-gold:    #D4A017;
        --thai-green:   #1A6B3C;
        --thai-cream:   #FDF6E3;
        --surface:      #FFFFFF;
        --surface-alt:  #F8F4EE;
        --border:       #E8DCC8;
        --text-primary: #1C1C1C;
        --text-muted:   #6B6560;
        --shadow-sm:    0 1px 4px rgba(0,0,0,0.08);
        --shadow-md:    0 4px 16px rgba(0,0,0,0.12);
        --radius:       12px;
        --radius-sm:    8px;
    }

    /* ── Base typography ── */
    html, body, [class*="css"] {
        font-family: 'Sarabun', -apple-system, 'Segoe UI', system-ui, sans-serif;
        color: var(--text-primary);
    }

    /* ── Hide default Streamlit chrome ── */
    #MainMenu { visibility: hidden; }
    footer    { visibility: hidden; }
    header    { visibility: hidden; }

    /* ── App background ── */
    .stApp {
        background: linear-gradient(160deg, #FDF6E3 0%, #FFF9F0 60%, #F8F4EE 100%);
        min-height: 100vh;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1C1C1C 0%, #2D1810 100%) !important;
        border-right: 2px solid var(--thai-gold) !important;
    }
    [data-testid="stSidebar"] * { color: #F5F0E8 !important; }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 { color: var(--thai-gold) !important; }
    [data-testid="stSidebar"] .stMarkdown a { color: var(--thai-gold) !important; }

    /* ── Sidebar sliders & selects ── */
    [data-testid="stSidebar"] [data-baseweb="slider"] div[role="slider"] {
        background: var(--thai-gold) !important;
    }
    [data-testid="stSidebar"] .stSlider > div > div > div > div {
        background: var(--thai-gold) !important;
    }

    /* ── Chat message bubbles ── */
    [data-testid="stChatMessage"] {
        border-radius: var(--radius) !important;
        margin-bottom: 0.75rem !important;
        box-shadow: var(--shadow-sm) !important;
    }

    /* User bubble */
    [data-testid="stChatMessage"][data-testid*="user"],
    div[data-testid="stChatMessageContent"]:has(+ div [aria-label="user"]) {
        background: linear-gradient(135deg, #FEF3C7, #FDE68A) !important;
        border-left: 4px solid var(--thai-gold) !important;
    }

    /* Assistant bubble */
    [data-testid="stChatMessage"]:not([data-testid*="user"]) {
        background: var(--surface) !important;
        border-left: 4px solid var(--thai-red) !important;
    }

    /* ── Chat input ── */
    [data-testid="stChatInput"] textarea {
        border: 2px solid var(--border) !important;
        border-radius: var(--radius-sm) !important;
        font-family: inherit !important;
        font-size: 15px !important;
        background: var(--surface) !important;
        transition: border-color 0.2s;
    }
    [data-testid="stChatInput"] textarea:focus {
        border-color: var(--thai-red) !important;
        box-shadow: 0 0 0 3px rgba(192,57,43,0.12) !important;
    }

    /* ── Quick-prompt chips ── */
    .chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 1rem;
    }
    .chip {
        display: inline-block;
        padding: 6px 14px;
        background: var(--surface);
        border: 1.5px solid var(--border);
        border-radius: 20px;
        font-size: 13px;
        color: var(--text-primary);
        cursor: pointer;
        transition: all 0.18s;
        white-space: nowrap;
        box-shadow: var(--shadow-sm);
    }
    .chip:hover {
        background: var(--thai-red);
        color: white;
        border-color: var(--thai-red);
        transform: translateY(-1px);
        box-shadow: var(--shadow-md);
    }

    /* ── Region pill buttons ── */
    .region-pill {
        background: var(--surface-alt);
        border: 1.5px solid var(--border);
        border-radius: 24px;
        padding: 8px 16px;
        font-size: 13px;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        gap: 6px;
        transition: all 0.18s;
        cursor: pointer;
        box-shadow: var(--shadow-sm);
    }
    .region-pill:hover {
        background: var(--thai-green);
        color: white;
        border-color: var(--thai-green);
        transform: translateY(-1px);
    }

    /* ── Info cards (sidebar stats) ── */
    .info-card {
        background: rgba(255,255,255,0.08);
        border: 1px solid rgba(212,160,23,0.3);
        border-radius: var(--radius-sm);
        padding: 10px 14px;
        margin-bottom: 8px;
        font-size: 13px;
    }
    .info-card strong { color: var(--thai-gold); }

    /* ── Header banner ── */
    .app-header {
        background: linear-gradient(135deg, #1C1C1C 0%, #3D1A0D 50%, #1A6B3C 100%);
        border-radius: var(--radius);
        padding: 24px 32px;
        margin-bottom: 1.5rem;
        box-shadow: var(--shadow-md);
        position: relative;
        overflow: hidden;
    }
    .app-header::before {
        content: "🍜 🌿 🌶️";
        position: absolute;
        right: 24px;
        top: 50%;
        transform: translateY(-50%);
        font-size: 2rem;
        opacity: 0.4;
        letter-spacing: 8px;
    }
    .app-header h1 {
        color: var(--thai-gold) !important;
        font-size: clamp(1.4rem, 3vw, 2rem) !important;
        font-weight: 700 !important;
        margin: 0 !important;
        line-height: 1.2;
    }
    .app-header p {
        color: #D0C8BC !important;
        font-size: 14px !important;
        margin: 6px 0 0 !important;
    }

    /* ── Section dividers ── */
    .section-title {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        color: var(--text-muted);
        margin: 1.5rem 0 0.6rem;
        border-bottom: 1px solid var(--border);
        padding-bottom: 4px;
    }

    /* ── Responsive adjustments ── */
    @media (max-width: 768px) {
        .app-header { padding: 16px 20px; }
        .app-header::before { display: none; }
        .chip { font-size: 12px; padding: 5px 10px; }
        [data-testid="stChatInput"] textarea { font-size: 14px !important; }
    }

    /* ── Streamlit button overrides ── */
    .stButton > button {
        border-radius: var(--radius-sm) !important;
        font-family: inherit !important;
        font-weight: 600 !important;
        transition: all 0.18s !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: var(--shadow-md) !important;
    }

    /* ── Spinner / status ── */
    .stSpinner { color: var(--thai-red) !important; }

    /* ── Expander ── */
    [data-testid="stExpander"] {
        border: 1.5px solid var(--border) !important;
        border-radius: var(--radius-sm) !important;
        background: var(--surface) !important;
    }

    /* ── Success / error / warning banners ── */
    .stAlert {
        border-radius: var(--radius-sm) !important;
        font-family: inherit !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# ── Session state initialisation ──────────────────────────────────────────
# ---------------------------------------------------------------------------

def init_session_state() -> None:
    """
    Initialise all Streamlit session-state keys on first load.
    Called once per browser session before any UI renders.
    """
    defaults = {
        "chat_history":       [],       # list of {"user": str, "assistant": str}
        "thread_id":          None,     # set by Orchestrate on first run; None = new thread
        "covers":             DEFAULT_COVERS,
        "region_filter":      "All",
        "iam_token":          None,
        "iam_token_expiry":   0,
        "pending_prompt":     None,     # filled by quick-prompt chips
        "total_messages":     0,
        "session_start":      datetime.now().strftime("%H:%M"),
        "config_checked":     False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ---------------------------------------------------------------------------
# ── Credential validation helper ──────────────────────────────────────────
# ---------------------------------------------------------------------------

def check_configuration() -> bool:
    """
    Verify that all required env-vars are present.
    Returns True if configuration is complete, False otherwise.
    Shows an actionable error banner in the UI when credentials are missing.
    """
    missing = []
    if not IBM_CLOUD_API_KEY:   missing.append("IBM_CLOUD_API_KEY")
    if not WXO_API_KEY:         missing.append("WATSONX_ORCHESTRATE_API_KEY")
    if not WXO_URL:             missing.append("WATSONX_ORCHESTRATE_URL")
    if not AGENT_UUID:          missing.append("AGENT_UUID")

    if missing:
        st.error(
            f"**Configuration incomplete** — the following environment variables are missing:\n\n"
            + "\n".join(f"- `{v}`" for v in missing)
            + "\n\nCopy `.env.template` to `.env` and fill in the values, then restart the app.",
            icon="🔑",
        )
        return False
    return True


# ---------------------------------------------------------------------------
# ── Sidebar ───────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def render_sidebar() -> None:
    """Render the full left-hand sidebar with controls and session info."""
    with st.sidebar:
        # Brand logo / title
        st.markdown(
            """
            <div style="text-align:center; padding: 12px 0 20px;">
                <div style="font-size:3rem; line-height:1;">🍜</div>
                <div style="font-size:1.1rem; font-weight:700; color:#D4A017; margin-top:4px;">
                    Thai Recipe AI
                </div>
                <div style="font-size:11px; color:#9A8E82; letter-spacing:1px; margin-top:2px;">
                    POWERED BY IBM WATSONX
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()

        # ── Kitchen settings ──────────────────────────────────────────────
        st.markdown('<div class="section-title">Kitchen Settings</div>', unsafe_allow_html=True)

        st.markdown(
            '<p style="font-size:13px; color:#9A8E82; margin:0 0 6px;">Number of Covers</p>',
            unsafe_allow_html=True,
        )

        # − / count display / + row
        btn_col_minus, num_col, btn_col_plus = st.columns([1, 2, 1])

        with btn_col_minus:
            # Decrease by 1 (floor at 1)
            if st.button(
                "➖",
                key="covers_minus",
                help="Decrease covers by 1",
                use_container_width=True,
            ):
                st.session_state["covers"] = max(1, st.session_state["covers"] - 1)
                st.rerun()

        with num_col:
            # Large centred count display
            st.markdown(
                f"""
                <div style="
                    text-align:center;
                    background:rgba(255,255,255,0.08);
                    border:1.5px solid rgba(212,160,23,0.5);
                    border-radius:10px;
                    padding:8px 4px;
                    font-size:1.6rem;
                    font-weight:700;
                    color:#D4A017;
                    line-height:1;
                ">{st.session_state['covers']}</div>
                """,
                unsafe_allow_html=True,
            )

        with btn_col_plus:
            # Increase by 1 (cap at 200)
            if st.button(
                "➕",
                key="covers_plus",
                help="Increase covers by 1",
                use_container_width=True,
            ):
                st.session_state["covers"] = min(200, st.session_state["covers"] + 1)
                st.rerun()

        # Fine-tune slider (secondary control — hidden label to avoid duplication)
        covers = st.slider(
            "covers_slider",
            min_value=1,
            max_value=200,
            value=st.session_state["covers"],
            step=1,
            label_visibility="collapsed",
            help="Drag to set a specific cover count quickly.",
        )
        # Keep slider and button state in sync
        if covers != st.session_state["covers"]:
            st.session_state["covers"] = covers
            st.rerun()

        covers = st.session_state["covers"]

        # Display formatted cover count
        st.markdown(
            f'<div class="info-card">🍽️ Planning for <strong>{covers} cover{"s" if covers != 1 else ""}</strong></div>',
            unsafe_allow_html=True,
        )

        # Cuisine region filter
        st.markdown('<div class="section-title">Cuisine Region</div>', unsafe_allow_html=True)
        region_options = ["All"] + [r["label"] for r in CUISINE_REGIONS]
        region = st.selectbox(
            "Filter by Region",
            options=region_options,
            index=region_options.index(st.session_state["region_filter"]),
            label_visibility="collapsed",
        )
        st.session_state["region_filter"] = region

        st.divider()

        # ── Session info ──────────────────────────────────────────────────
        st.markdown('<div class="section-title">Session</div>', unsafe_allow_html=True)

        msg_count = st.session_state["total_messages"]
        start_time = st.session_state["session_start"]
        st.markdown(
            f"""
            <div class="info-card">
                💬 <strong>{msg_count}</strong> message{"s" if msg_count != 1 else ""}<br>
                🕐 Started at <strong>{start_time}</strong><br>
                🔀 Thread: <strong>{st.session_state['thread_id'][:8] + '…' if st.session_state['thread_id'] else 'pending…'}</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Clear conversation button
        if st.button("🗑️  Clear Conversation", use_container_width=True, type="secondary"):
            # Reset chat history and generate a fresh Orchestrate thread ID
            st.session_state["chat_history"]     = []
            st.session_state["thread_id"]        = str(uuid.uuid4())
            st.session_state["total_messages"]   = 0
            st.session_state["pending_prompt"]   = None
            st.rerun()

        st.divider()

        # ── About / help ──────────────────────────────────────────────────
        with st.expander("ℹ️  About this App"):
            st.markdown(
                """
                **Thai Recipe AI Chef** retrieves authentic Thai recipes
                from a proprietary culinary knowledge base and provides
                expert cooking guidance via IBM Watsonx Orchestrate RAG.

                **Capabilities:**
                - 🍜 Recipe generation & retrieval
                - 🌿 Ingredient substitutions
                - 📐 Portion scaling
                - 💰 Dish cost estimation
                - 👨‍🍳 Kitchen staff training
                - 🌏 All Thai cuisine subtypes

                *Adjust the cover count above and the agent will
                automatically scale every response.*
                """
            )

        with st.expander("🔧  Connection"):
            # Show a masked view of configured endpoints — never the raw key
            orchestrate_host = WXO_URL.replace("https://", "").split(".")[0] if WXO_URL else "—"
            st.markdown(
                f"""
                **Orchestrate region:** `{orchestrate_host}`  
                **Agent UUID:** `{AGENT_UUID[:8]}…` if set  
                **IAM region:** `us-south` (global endpoint)
                """
            )
            st.caption("Credentials are loaded from `.env` and never exposed in the UI.")


# ---------------------------------------------------------------------------
# ── Main content area ──────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def render_header() -> None:
    """Render the top banner with app title and sub-heading."""
    st.markdown(
        f"""
        <div class="app-header">
            <h1>🍜 {APP_TITLE}</h1>
            <p>
                Expert AI culinary assistant — authentic Thai recipes, ingredient guidance,
                portion scaling, cost estimation &amp; kitchen training.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_region_pills() -> None:
    """
    Display clickable region pills.  Clicking one injects a quick prompt into
    the pending_prompt slot which is processed at the bottom of the main loop.
    """
    covers = st.session_state["covers"]
    st.markdown('<div class="section-title">Explore by Region</div>', unsafe_allow_html=True)

    cols = st.columns(len(CUISINE_REGIONS))
    for col, region in zip(cols, CUISINE_REGIONS):
        with col:
            if st.button(
                f"{region['emoji']} {region['label']}",
                key=f"region_btn_{region['label']}",
                use_container_width=True,
                help=f"e.g. {region['example']}",
            ):
                # Inject a region-scoped prompt
                st.session_state["pending_prompt"] = (
                    f"Give me a traditional {region['label']} Thai recipe for {covers} covers. "
                    f"Include ingredients, method, plating tips, and estimated food cost."
                )
                st.rerun()


def render_quick_prompts() -> None:
    """
    Render quick-prompt suggestion chips.  Clicking one pre-fills the
    pending_prompt so the main chat loop picks it up automatically.
    """
    covers = st.session_state["covers"]
    st.markdown('<div class="section-title">Quick Prompts</div>', unsafe_allow_html=True)

    # Lay out chips in rows of 3
    prompts = [p.format(covers=covers) for p in QUICK_PROMPTS]
    num_cols = 3
    for row_start in range(0, len(prompts), num_cols):
        row_prompts = prompts[row_start: row_start + num_cols]
        cols = st.columns(len(row_prompts))
        for col, prompt in zip(cols, row_prompts):
            with col:
                if st.button(
                    prompt,
                    key=f"chip_{hash(prompt)}",
                    use_container_width=True,
                ):
                    st.session_state["pending_prompt"] = prompt
                    st.rerun()


def render_chat_history() -> None:
    """
    Render the full conversation history using Streamlit's native chat message
    components.  Markdown in assistant replies is rendered automatically.
    """
    history = st.session_state.get("chat_history", [])

    if not history:
        # Empty-state illustration
        st.markdown(
            """
            <div style="text-align:center; padding: 48px 24px; color:#9A8E82;">
                <div style="font-size:4rem; margin-bottom:12px;">🌿</div>
                <div style="font-size:1.1rem; font-weight:600; margin-bottom:8px; color:#6B6560;">
                    Sawadee krap! Welcome to your Thai culinary assistant.
                </div>
                <div style="font-size:14px; max-width:420px; margin:0 auto; line-height:1.7;">
                    Ask me anything about authentic Thai cooking — recipes, techniques,
                    ingredient swaps, or how to train your kitchen team.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    for turn in history:
        # User message
        with st.chat_message("user", avatar="👨‍🍳"):
            st.markdown(turn["user"])

        # Assistant message — render full markdown (recipes use headers & lists)
        with st.chat_message("assistant", avatar="🍜"):
            st.markdown(turn["assistant"])


def send_message(user_input: str) -> None:
    """
    Process a user message: call the Orchestrate API, update history,
    and handle errors gracefully in the UI.

    Args:
        user_input: The message text to send to the agent
    """
    if not user_input.strip():
        return

    covers    = st.session_state["covers"]
    thread_id = st.session_state["thread_id"]

    # Optimistic rendering — show the user message immediately
    with st.chat_message("user", avatar="👨‍🍳"):
        st.markdown(user_input)

    # Show a spinner while the agent is working
    with st.chat_message("assistant", avatar="🍜"):
        with st.spinner("Consulting the culinary knowledge base…"):
            try:
                reply, server_thread_id = call_orchestrate_agent(
                    user_message=user_input,
                    thread_id=thread_id,
                    covers=covers,
                )
                # Persist the server-issued thread ID so subsequent turns
                # continue the same conversation in Orchestrate.
                st.session_state["thread_id"] = server_thread_id
                st.markdown(reply)

                # Persist to session history (capped at MAX_HISTORY_TURNS)
                st.session_state["chat_history"].append(
                    {"user": user_input, "assistant": reply}
                )
                if len(st.session_state["chat_history"]) > MAX_HISTORY_TURNS:
                    st.session_state["chat_history"] = (
                        st.session_state["chat_history"][-MAX_HISTORY_TURNS:]
                    )

                st.session_state["total_messages"] += 1

                # Rerun ONLY on success so the history re-renders cleanly.
                # On failure the error banner below stays visible — no rerun.
                st.rerun()

            except IBMAuthError as exc:
                logger.error("IAM authentication error: %s", exc)
                st.error(
                    f"**Authentication failed** — could not obtain an IBM Cloud IAM token.\n\n"
                    f"Check that `IBM_CLOUD_API_KEY` in your `.env` file is correct.\n\n"
                    f"Detail: `{exc}`",
                    icon="🔑",
                )

            except WatsonxOrchestrateError as exc:
                logger.error("Orchestrate API error: %s", exc)
                st.error(
                    f"**Watsonx Orchestrate error** — the agent returned an unexpected response.\n\n"
                    f"Detail: `{exc}`",
                    icon="⚠️",
                )

            except requests.exceptions.Timeout:
                st.warning(
                    "The request timed out. The RAG retrieval may be taking longer than usual. "
                    "Please try again.",
                    icon="⏱️",
                )

            except requests.exceptions.ConnectionError as exc:
                st.error(
                    f"**Network error** — could not reach the Watsonx Orchestrate API.\n\n"
                    f"**URL tried:** `{WXO_CHAT_ENDPOINT}`\n\n"
                    f"Check that `WATSONX_ORCHESTRATE_URL` in your `.env` is correct "
                    f"(e.g. `https://api.eu-gb.ws.watsonxorchestrate.ibm.com`).\n\n"
                    f"Detail: `{exc}`",
                    icon="🌐",
                )

            except Exception as exc:          # pylint: disable=broad-except
                logger.exception("Unexpected error processing message")
                st.error(
                    f"**Unexpected error:** `{exc}`\n\nPlease try again or restart the app.",
                    icon="💥",
                )


# ---------------------------------------------------------------------------
# ── Main application entry point ──────────────────────────────────────────
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Top-level render function called on every Streamlit re-run.

    Layout:
        Left sidebar  — kitchen settings, session controls
        Main column   — header, region pills, quick prompts, chat history,
                        chat input at the bottom
    """
    # Render sidebar first (independent of main area)
    render_sidebar()

    # Validate credentials — show error and halt if any are missing
    if not check_configuration():
        st.stop()

    # Header banner
    render_header()

    # Cuisine region explorer pills
    render_region_pills()

    st.divider()

    # Quick-prompt suggestion chips
    render_quick_prompts()

    st.divider()

    # ── Chat area ──────────────────────────────────────────────────────────
    st.markdown('<div class="section-title">Conversation</div>', unsafe_allow_html=True)

    # Render existing conversation history
    render_chat_history()

    # ── Handle pending prompts from chips / region pills ───────────────────
    # These are submitted programmatically (not via the chat input widget).
    # We do NOT call st.rerun() here unconditionally — send_message() calls it
    # internally only on success, so error banners remain visible on failure.
    if st.session_state.get("pending_prompt"):
        pending = st.session_state.pop("pending_prompt")
        send_message(pending)

    # ── Freeform chat input ───────────────────────────────────────────────
    covers = st.session_state["covers"]
    user_input = st.chat_input(
        placeholder=(
            f"Ask about Thai recipes, techniques, substitutions… "
            f"(currently scaling for {covers} cover{'s' if covers != 1 else ''})"
        ),
        key="chat_input",
    )

    if user_input:
        send_message(user_input)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
