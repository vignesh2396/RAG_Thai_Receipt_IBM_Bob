# 🍜 Thai Recipe Generator Agent

> **A premium Thai culinary AI assistant powered by IBM Watsonx Orchestrate RAG**

A production-ready Streamlit application that surfaces an IBM Watsonx Orchestrate RAG (Retrieval-Augmented Generation) agent as an expert Thai cuisine companion for restaurant professionals. The agent retrieves authentic recipes from a proprietary culinary knowledge base and provides real-time, context-aware cooking guidance scaled to any number of covers.

---

## ✨ Features

| Capability | Description |
|---|---|
| 🍜 **Recipe Retrieval & Generation** | Retrieves authentic Thai recipes from the RAG knowledge base and generates step-by-step guides |
| 🌿 **Ingredient Substitutions** | Suggests professional-grade alternatives for hard-to-source Thai ingredients |
| 📐 **Portion Scaling** | Scales recipes, ingredient quantities, and timings to any number of covers (1–200+) |
| 💰 **Dish Cost Estimation** | Estimates per-cover food cost based on current recipe and cover count |
| 👨‍🍳 **Kitchen Staff Training** | Generates structured training guides for kitchen teams across all skill levels |
| 🌏 **All Thai Cuisine Subtypes** | Covers Central Thai, Northern (Lanna), Isaan, Royal Thai, and Southern Thai cooking |
| 💬 **Multi-turn Conversations** | Maintains full conversation context within a session via Orchestrate thread IDs |
| 📱 **Responsive UI** | Mobile-first design that works on desktop, tablet, and smartphone |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Browser / Mobile                        │
│                  Streamlit Frontend (app.py)                │
│           Region Pills · Quick Prompts · Chat UI            │
└─────────────────────┬───────────────────────────────────────┘
                      │  HTTPS
                      ▼
┌─────────────────────────────────────────────────────────────┐
│              IBM Cloud IAM  (token exchange)                │
│    POST https://iam.cloud.ibm.com/identity/token            │
└─────────────────────┬───────────────────────────────────────┘
                      │  Bearer token
                      ▼
┌─────────────────────────────────────────────────────────────┐
│          IBM Watsonx Orchestrate Chat API                   │
│    POST /v1/chat/{agent_uuid}                               │
│                                                             │
│   ┌──────────────────────────────────────────────────┐     │
│   │        Thai Recipe RAG Agent                     │     │
│   │  ┌─────────────────┐  ┌───────────────────────┐ │     │
│   │  │  Vector Search  │  │  LLM (Granite / etc.) │ │     │
│   │  │  (Knowledge Base│  │  Response generation  │ │     │
│   │  │   Thai Recipes) │  │                       │ │     │
│   │  └─────────────────┘  └───────────────────────┘ │     │
│   └──────────────────────────────────────────────────┘     │
└─────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
thai-recipe-agent/
├── app.py               # Main Streamlit application
├── requirements.txt     # Python dependencies
├── .env.template        # Credential configuration template
├── .gitignore           # Prevents committing secrets/artefacts
└── README.md            # This file
```

---

## 🚀 Setup & Installation

### Prerequisites

- Python 3.10 or higher
- An active IBM Cloud account with:
  - An IBM Cloud API key
  - A Watsonx Orchestrate instance
  - A deployed Thai Recipe RAG agent (with its UUID)

### 1. Clone the repository

```bash
git clone https://github.com/your-org/thai-recipe-agent.git
cd thai-recipe-agent
```

### 2. Create a virtual environment

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure credentials

```bash
# Copy the template to a real .env file
cp .env.template .env
```

Open `.env` in your editor and fill in every value:

```dotenv
IBM_CLOUD_API_KEY=<your IBM Cloud API key>
IBM_CLOUD_PROJECT_ID=<your Watsonx project ID>
IBM_CLOUD_REGION_URL=https://us-south.ml.cloud.ibm.com

WATSONX_ORCHESTRATE_API_KEY=<your Orchestrate API key>
WATSONX_ORCHESTRATE_URL=https://api.us-south.ws.watsonxorchestrate.ibm.com

AGENT_UUID=<UUID of the deployed Thai Recipe agent>
```

> **Finding your credentials:**
> - **IBM_CLOUD_API_KEY** — IBM Cloud Console → Manage → Access → API keys
> - **IBM_CLOUD_PROJECT_ID** — Watsonx.ai project settings
> - **WATSONX_ORCHESTRATE_URL** — Your Orchestrate instance details page
> - **AGENT_UUID** — Watsonx Orchestrate UI → Agents → Select agent → Details

### 5. Run the application

```bash
streamlit run app.py
```

The app opens automatically at **http://localhost:8501**.

---

## ⚙️ Configuration Reference

All settings live in `.env` (never commit this file).

| Variable | Required | Default | Description |
|---|---|---|---|
| `IBM_CLOUD_API_KEY` | ✅ | — | IBM Cloud platform API key for IAM authentication |
| `IBM_CLOUD_PROJECT_ID` | ✅ | — | Watsonx project identifier |
| `IBM_CLOUD_REGION_URL` | ✅ | `https://us-south.ml.cloud.ibm.com` | IBM Cloud regional ML endpoint |
| `WATSONX_ORCHESTRATE_API_KEY` | ✅ | — | Watsonx Orchestrate instance API key |
| `WATSONX_ORCHESTRATE_URL` | ✅ | — | Watsonx Orchestrate base URL |
| `AGENT_UUID` | ✅ | — | UUID of the deployed RAG agent |
| `APP_TITLE` | ❌ | `Thai Recipe AI Chef` | Display name in the browser tab |
| `DEFAULT_COVERS` | ❌ | `4` | Default portion count on startup |
| `MAX_HISTORY_TURNS` | ❌ | `50` | Maximum conversation turns kept in memory |

---

## 🗺️ Usage Guide

### Adjusting Covers
Use the **Number of Covers** slider in the left sidebar. Every recipe, ingredient quantity, and cost estimate returned by the agent is automatically scaled to match.

### Exploring by Region
Click any **Region pill** (Central Thai, Northern, Isaan, Royal Thai, Southern) to instantly request a traditional recipe from that culinary school, scaled to your current cover count.

### Quick Prompts
Pre-built suggestion chips appear below the region pills. Click any chip to send a fully-formed request — covers are substituted automatically.

### Freeform Chat
Type any culinary question in the chat input at the bottom. The agent maintains the full conversation history so follow-up questions work naturally:

```
You:   Give me an authentic Tom Kha Gai recipe for 20 covers.
Agent: [full recipe with scaled quantities]

You:   Now substitute coconut milk with a dairy alternative.
Agent: [substitution advice in context of the same recipe]
```

### Clearing a Conversation
Click **🗑️ Clear Conversation** in the sidebar to start fresh. This generates a new Orchestrate thread ID, so the agent has no memory of the previous session.

---

## 🔐 Security Notes

- Credentials are loaded exclusively from the `.env` file — never hard-coded
- The `.gitignore` excludes `.env` from version control
- IAM tokens are cached in Streamlit session state (per-user, not shared) and refreshed automatically before expiry
- API keys are never echoed in the UI — only the first 8 characters of the agent UUID are shown in the sidebar

---

## 🛠️ IBM Cloud API Integration Details

### Authentication Flow

```
IBM_CLOUD_API_KEY
       │
       ▼  POST /identity/token (grant_type=apikey)
  IBM IAM ──► Bearer token (valid ~60 min, cached in session state)
                    │
                    └─► (used as proof-of-identity for IBM Cloud services)

WATSONX_ORCHESTRATE_API_KEY
       │
       └─► Authorization: Bearer header on every Orchestrate API call
```

> The application uses **two separate API keys**: the IBM Cloud API key is used to mint IAM tokens (for IBM Cloud service-level authentication), while the Watsonx Orchestrate API key authenticates directly against the Orchestrate Chat API endpoint.

### Orchestrate Chat API Request

```http
POST /v1/chat/{AGENT_UUID}
Host: api.us-south.ws.watsonxorchestrate.ibm.com
Authorization: Bearer {WATSONX_ORCHESTRATE_API_KEY}
Content-Type: application/json
X-IBM-Project-ID: {IBM_CLOUD_PROJECT_ID}

{
  "thread_id": "uuid-per-session",
  "messages": [
    {"role": "system",    "content": "You are an expert Thai chef… scaling for N covers."},
    {"role": "user",      "content": "Previous turn 1"},
    {"role": "assistant", "content": "Previous reply 1"},
    {"role": "user",      "content": "Current user message"}
  ]
}
```

### Response Schema

```json
{
  "choices": [
    {
      "message": {
        "role": "assistant",
        "content": "Here is an authentic Pad Thai recipe for 4 covers…"
      }
    }
  ]
}
```

---

## 🧩 Extending the Application

### Adding a new quick-prompt chip
Edit the `QUICK_PROMPTS` list in `app.py`:
```python
QUICK_PROMPTS = [
    ...
    "🫙  Give me a fermented shrimp paste (kapi) sourcing guide",
]
```

### Adding a new cuisine region
Edit the `CUISINE_REGIONS` list:
```python
CUISINE_REGIONS = [
    ...
    {"label": "Street Food", "emoji": "🛺", "example": "Hoi Tod, Moo Ping, Roti Mataba"},
]
```

### Switching LLM models
The model selection is controlled by the agent configuration inside Watsonx Orchestrate — no code changes required. Update the agent in the Orchestrate UI.

---

## 📦 Dependencies

| Package | Version | Purpose |
|---|---|---|
| `streamlit` | ≥1.35 | UI framework |
| `requests` | ≥2.31 | IBM IAM & Orchestrate HTTP calls |
| `python-dotenv` | ≥1.0 | `.env` file loading |
| `pydantic` | ≥2.5 | Data validation |
| `tenacity` | ≥8.2 | Retry logic for transient API failures |
| `python-dateutil` | ≥2.8 | Session timestamp utilities |

---

## 📄 License

This project is licensed under the MIT License.  
IBM Watsonx Orchestrate and IBM Cloud are trademarks of IBM Corporation.

---

*Built with ❤️ for authentic Thai cuisine, powered by IBM Watsonx Orchestrate RAG.*
