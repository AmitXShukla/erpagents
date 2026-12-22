"""An agent API and an approvals inbox (chapter 30).

Everything so far ran in a notebook. Staff need it in their browser and
other systems need to call it, so we put a small web API in front of the
agent with FastAPI:

    GET  /health                      is it running?
    POST /ask                         ask the finance agent a question
    GET  /proposals?status=proposed   what waits for a decision
    POST /proposals/{id}/approve      a person approves (the policy decides who may)
    POST /proposals/{id}/reject       a person rejects, with a note
    GET  /log?run_id=RUN-0001         the audit trail of one run
    GET  /inbox                       a simple web page: the approvals inbox

Who is calling? Each request carries an X-Api-Key header, and DEMO_KEYS maps
keys to people. That is enough for a book. A real system signs people in
with the company's login (single sign-on) and keeps keys out of the code.

Run it:  python -m erp_agents.api      then open http://127.0.0.1:8000/inbox
"""

from __future__ import annotations

from datetime import datetime
from typing import Callable

from pydantic import BaseModel

from .agent import Agent
from .audit import ActionLog
from .tools import tool

DEMO_KEYS = {
    "demo-dana": "Dana Brooks",
    "demo-luis": "Luis Ortega",
    "demo-grace": "Grace Kim",
    "demo-priya": "Priya Raman",
    "demo-sam": "Sam Whitfield",
}

API_SYSTEM = """You are the finance assistant of Pinecrest Outfitters.
Use the tools to look up numbers; never guess a number. You may PROPOSE a
supplier voucher for an incoming invoice that passed every check; a person
approves it. Never say a proposal is posted until a person approved it."""


def inbox_tools(erp, queue, log: ActionLog, agent_name: str = "finance_agent") -> list:
    """Tools for the incoming supplier invoices: read, check, and propose a voucher if clean."""
    from .inbox import check_invoice, parse_invoice, supplier_inbox

    inbox = {d.doc_id: d for d in supplier_inbox()}
    counter = {"n": 200}

    @tool(keywords=("inbox", "incoming", "emails", "new"))
    def list_incoming_invoices() -> list[dict]:
        """List the supplier invoices that arrived by email and wait to be entered."""
        return [{"message_id": k, "title": d.title} for k, d in inbox.items()]

    @tool(keywords=("check", "incoming", "inbox"))
    def check_incoming_invoice(message_id: str) -> dict:
        """Read one incoming invoice email and run every check on it.

        Args:
            message_id: the inbox id, like INB-0001
        """
        if message_id not in inbox:
            return {"error": f"No incoming invoice {message_id}."}
        return check_invoice(erp, parse_invoice(inbox[message_id].text))

    @tool(writes=True, keywords=("propose", "voucher", "enter", "incoming"))
    def propose_voucher(message_id: str) -> dict:
        """Propose a supplier voucher for an incoming invoice. Only clean invoices are proposed.

        Args:
            message_id: the inbox id, like INB-0001
        """
        if message_id not in inbox:
            return {"error": f"No incoming invoice {message_id}."}
        fields = parse_invoice(inbox[message_id].text)
        checked = check_invoice(erp, fields)
        if not checked["clean"]:
            return {"proposed": False, "reason": "the invoice did not pass the checks",
                    "findings": checked["findings"]}
        counter["n"] += 1
        account = "6620" if checked["supplier_id"] == "SUP-0007" else "6630"
        payload = {"voucher_id": f"VCH-260{counter['n']}", "supplier_id": checked["supplier_id"],
                   "invoice_no": fields.invoice_no, "invoice_date": str(fields.invoice_date),
                   "lines": [{"amount": float(fields.total), "account": account}]}
        p = queue.propose(agent_name, "supplier_voucher",
                          f"Voucher {payload['voucher_id']} for {fields.supplier_name} invoice "
                          f"{fields.invoice_no}, {float(fields.total):,.2f}",
                          payload, amount=float(fields.total), run_id=log.current_run)
        return {"proposed": True, "proposal_id": p.proposal_id, "summary": p.summary,
                "can_approve": queue.policy.who_can_approve("supplier_voucher", p.amount) if queue.policy else []}

    return [list_incoming_invoices, check_incoming_invoice, propose_voucher]


class Ask(BaseModel):
    question: str


class Decision(BaseModel):
    note: str = ""


class AgentService:
    """Everything the API needs, without the web part (easy to test)."""

    def __init__(self, erp=None, model=None, clock: Callable[[], datetime] = datetime.now):
        from .actions import pinecrest_queue
        from .company import build_pinecrest
        from .llm import get_model
        from .mcp_server import pinecrest_read_toolbox

        self.erp = erp or build_pinecrest()
        self.model = model or get_model()
        self.log = ActionLog(clock=clock)
        self.queue, self.outbox = pinecrest_queue(self.erp, log=self.log, clock=clock)
        self.queue.log_refusals = True
        self.tools = list(pinecrest_read_toolbox(self.erp).tools.values()) + inbox_tools(self.erp, self.queue,
                                                                                         self.log)

    def agent_for(self, user: str) -> Agent:
        return Agent(self.model, self.tools, system=API_SYSTEM, name="finance_agent", log=self.log, user=user)

    def ask(self, user: str, question: str) -> dict:
        r = self.agent_for(user).run(question)
        return {"run_id": r.run_id, "answer": r.answer, "stopped": r.stopped,
                "tool_calls": [{"tool": s.tool, "arguments": s.arguments} for s in r.tool_calls]}

    def proposals(self, status: str | None = None) -> list[dict]:
        out = []
        for p in self.queue.proposals.values():
            if status and p.status != status:
                continue
            out.append({"proposal_id": p.proposal_id, "kind": p.kind, "summary": p.summary, "amount": p.amount,
                        "agent": p.agent, "status": p.status, "run_id": p.run_id, "decided_by": p.decided_by,
                        "can_approve": (self.queue.policy.who_can_approve(p.kind, p.amount)
                                        if self.queue.policy else []),
                        "result": p.result})
        return out


def create_app(service: AgentService | None = None, keys: dict[str, str] | None = None):
    """Build the FastAPI app. Pass your own AgentService (for example with a fixed clock) to test it."""
    from fastapi import Depends, FastAPI, Header, HTTPException
    from fastapi.responses import HTMLResponse
    svc = service or AgentService()
    keys = keys if keys is not None else DEMO_KEYS
    app = FastAPI(title="Pinecrest finance agent", version="0.1.0")
    app.state.service = svc

    def person(x_api_key: str = Header(default="")) -> str:
        if x_api_key not in keys:
            raise HTTPException(status_code=401, detail="Unknown or missing X-Api-Key.")
        return keys[x_api_key]

    @app.get("/health")
    def health():
        return {"status": "ok", "model": svc.model.name, "pending": len(svc.queue.pending())}

    @app.post("/ask")
    def ask(body: Ask, user: str = Depends(person)):
        if not body.question.strip():
            raise HTTPException(status_code=422, detail="The question is empty.")
        return svc.ask(user, body.question)

    @app.get("/proposals")
    def proposals(status: str | None = None, user: str = Depends(person)):
        return svc.proposals(status)

    def _decide(proposal_id: str, user: str, approve: bool, note: str):
        if proposal_id not in svc.queue.proposals:
            raise HTTPException(status_code=404, detail=f"No proposal {proposal_id}.")
        try:
            p = (svc.queue.approve if approve else svc.queue.reject)(proposal_id, user, note)
        except PermissionError as e:
            raise HTTPException(status_code=403, detail=str(e))
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e))
        return {"proposal_id": p.proposal_id, "status": p.status, "decided_by": p.decided_by, "result": p.result}

    @app.post("/proposals/{proposal_id}/approve")
    def approve(proposal_id: str, body: Decision | None = None, user: str = Depends(person)):
        return _decide(proposal_id, user, True, body.note if body else "")

    @app.post("/proposals/{proposal_id}/reject")
    def reject(proposal_id: str, body: Decision | None = None, user: str = Depends(person)):
        return _decide(proposal_id, user, False, body.note if body else "")

    @app.get("/log")
    def log(run_id: str | None = None, user: str = Depends(person)):
        f = svc.log.frame()
        if run_id:
            f = f[f["run_id"] == run_id]
        f = f.astype({"ts": str})
        return f.to_dict("records")

    @app.get("/inbox", response_class=HTMLResponse)
    def inbox_page():
        return INBOX_HTML

    return app


INBOX_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Pinecrest approvals inbox</title>
<style>
body { font-family: system-ui, sans-serif; margin: 2rem; color: #222; max-width: 900px; }
h1 { color: #34388f; } table { border-collapse: collapse; width: 100%; }
td, th { border-bottom: 1px solid #ddd; padding: .5rem; text-align: left; vertical-align: top; }
button { margin-right: .3rem; } .ok { color: #2e7d32; } .err { color: #b23b2e; }
</style></head><body>
<h1>Approvals inbox</h1>
<p>Your demo key: <input id="key" value="demo-dana" size="12">
<button onclick="load()">Show what waits</button></p>
<p id="msg"></p>
<table><thead><tr><th>Proposal</th><th>What the agent asks for</th><th>Amount</th><th>Who may approve</th><th></th></tr></thead>
<tbody id="rows"></tbody></table>
<script>
async function call(path, opts) {
  opts = opts || {};
  opts.headers = Object.assign({"X-Api-Key": document.getElementById("key").value,
                                "Content-Type": "application/json"}, opts.headers || {});
  const r = await fetch(path, opts);
  return [r.status, await r.json()];
}
async function load() {
  const [status, data] = await call("/proposals?status=proposed");
  const rows = document.getElementById("rows");
  rows.innerHTML = "";
  if (status !== 200) { show(data.detail, true); return; }
  if (!data.length) { show("Nothing waits for a decision.", false); }
  for (const p of data) {
    const tr = document.createElement("tr");
    [p.proposal_id, p.summary, p.amount === null ? "" : p.amount.toFixed(2),
     (p.can_approve || []).join(", ")].forEach(function (text) {
      const td = document.createElement("td"); td.textContent = text; tr.appendChild(td); });
    const td = document.createElement("td");
    const yes = document.createElement("button"); yes.textContent = "Approve";
    yes.onclick = function () { decide(p.proposal_id, "approve"); };
    const no = document.createElement("button"); no.textContent = "Reject";
    no.onclick = function () { decide(p.proposal_id, "reject"); };
    td.appendChild(yes); td.appendChild(no); tr.appendChild(td); rows.appendChild(tr);
  }
}
async function decide(id, action) {
  const [status, data] = await call("/proposals/" + id + "/" + action,
                                    {method: "POST", body: JSON.stringify({note: ""})});
  show(status === 200 ? id + ": " + data.status : id + ": " + data.detail, status !== 200);
  load();
}
function show(text, bad) { const m = document.getElementById("msg"); m.textContent = text;
  m.className = bad ? "err" : "ok"; }
</script></body></html>
"""


def main() -> None:
    import uvicorn
    uvicorn.run(create_app(), host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
