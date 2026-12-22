# AI Agents from Scratch

By Amit Shukla

> **About this book**
>
> This is the first edition of AI Agents from Scratch. It grows out of my GenAI lessons on GitHub (https://github.com/AmitXShukla/GenAI), where the notebook "AI Agents for ERP Applications" used local models and AutoGen to file, read and store invoices. This book builds those ideas again, step by step, on a working ERP.

Part of the **ERP from Scratch** series ([General ledger](https://amitxshukla.github.io/GeneralLedger/), [Procure to pay](https://amitxshukla.github.io/P2P/), [E-commerce](https://amitxshukla.github.io/ecommerce/), [AI agents](https://amitxshukla.github.io/erpagents/)): build AI agents in Python
that read the general ledger, purchasing and sales modules from books 1 to 3, answer questions in plain English,
and prepare journal entries, purchase orders and emails that a person approves. It starts from one
question: what if the month-end close had a helper that read every invoice?

The book is written in simple English for developers who know basic Python
and have no accounting or AI background. Every chapter is also a YouTube episode.

## What is in this repository

| Folder / file | What it holds |
|---------------|---------------|
| `book/` | The chapters, as Quarto files (`.qmd`): text, diagrams and Python code |
| `book/_quarto.yml` | Book settings: title, chapter list, website theme |
| `book/custom.scss` | The website theme: white pages with indigo and amber accents |
| `book/STYLE.md` | Writing style guide for the chapters |
| `src/erp_gl/` | The general ledger from book 1 (General Ledger from Scratch), copied here unchanged |
| `src/erp_p2p/` | The procure to pay module from book 2 (Procure to Pay from Scratch), copied here unchanged |
| `src/erp_o2c/` | The order to cash module from book 3 (E-commerce from Scratch), copied here unchanged |
| `src/erp_agents/` | The agents we build in this book: model clients (Ollama, OpenAI-compatible, Anthropic), the stand-in model, tools, the agent loop, the action log and approvals, and Pinecrest's January 2026 |
| `tests/` | Automatic checks for all four packages (run with `pytest`) |
| `pyproject.toml` | Package name and dependencies |
| `requirements.txt` | Tools for running the chapters (Jupyter, pytest) |
| `.github/workflows/publish-book.yml` | Builds the book website and publishes it to the `gh-pages` branch |

All company data in the book (Pinecrest Outfitters, its customers, suppliers and staff) is
sample data, generated with Python. It is not a real company.

## Run it on your computer

You need Python 3.10 or newer and [Quarto](https://quarto.org/docs/get-started/) 1.6 or newer.
You do **not** need an AI model or an API key: every chapter runs with the stand-in model.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
pip install -r requirements.txt

pytest -q                          # check the packages
quarto preview book                # open the book in your browser, live reload
quarto render book --to html       # or build the website into book/_book/
```

## Use a real model

Chapter 4 explains this in detail. In short, install [Ollama](https://ollama.com), download a model
that can call tools, and tell the chapters to use it:

```bash
ollama pull qwen3
export ERP_AGENT_MODEL=ollama:qwen3                 # Windows: set ERP_AGENT_MODEL=ollama:qwen3
quarto render book --to html
```

Hosted models work too: `ERP_AGENT_MODEL=openai:<model>` (key in `OPENAI_API_KEY`), any
OpenAI-compatible server with `openai:<model>@<base_url>`, or `anthropic:<model>` (key in
`ANTHROPIC_API_KEY`).

To show a real model's answers on the published website, record them once and commit the
recordings:

```bash
export ERP_AGENT_MODEL=ollama:qwen3 ERP_AGENT_RECORD=1
quarto render book --to html --cache-refresh        # writes book/partN/cassettes/chNN.json
```

The GitHub workflow uses the stand-in, which plays back any recorded answer it finds.

## Use the ERP from other AI apps (MCP)

Chapter 23 turns Pinecrest's read-only tools into an MCP server. To run it for an
app that can use MCP servers:

```bash
python -m erp_agents.mcp_server          # official MCP Python SDK, over stdio
python -m erp_agents.mcp_server --mini   # the small server written in chapter 23
```

The server builds the sample company and offers 17 read-only tools. Nothing it
offers can change the data.

## Publish the website with GitHub Pages

The workflow in `.github/workflows/publish-book.yml` runs on every push to
`main`. It installs the packages, runs the tests, starts a Postgres server for the
database chapters, renders the book and pushes the website to the `gh-pages` branch.

One-time setup in the GitHub repository:

1. **Settings > Actions > General > Workflow permissions**: choose
   "Read and write permissions" and save.
2. Push to `main` (or run the workflow by hand from the **Actions** tab).
   The first run creates the `gh-pages` branch.
3. **Settings > Pages > Build and deployment**: Source "Deploy from a branch",
   branch `gh-pages`, folder `/ (root)`. Save.

The site then appears at https://amitxshukla.github.io/erpagents/.

## Contents

**Part 1: The story and the basics**

1. The invoice nobody read
2. A first agent in 50 lines
3. What an agent is
4. Setting up Python, the packages and a model
5. The data the agents see
6. Tools and function calling

**Part 2: Reading the ERP safely**

7. Read-only access to the ERP database
8. A text-to-SQL finance assistant
9. Asking the ledger
10. Searching invoices, policies and contracts
11. A knowledge graph of suppliers, items, orders and accounts
12. Memory and context

**Part 3: Agents that act, with a person approving**

13. Proposals, not postings
14. The invoice processing agent
15. The duplicate and fraud alert agent
16. The collections and customer service agent
17. The stock monitoring and replenishment agent
18. The month-end close assistant

**Part 4: Many agents and production**

19. Planning multi-step tasks
20. Teams of agents across modules
21. Guardrails
22. The audit trail
23. The ERP as an MCP server
24. The same agent in a framework

**Part 5: Measuring and running agents**

25. Testing agents with question sets
26. Testing text-to-SQL and search
27. Cost, speed and caching
28. Local models and hosted models
29. Monitoring agents in production
30. An agent API and an approvals inbox
