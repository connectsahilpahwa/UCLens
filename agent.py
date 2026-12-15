"""CrewAI agent: one specialist agent with two tools (semantic search + exact filter/count)."""
import os
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool
from data import UseCaseIndex, brief

MAX_ROWS = 8  # keeps prompts small for free-tier token limits


def build_crew(index: UseCaseIndex, question: str, history: str, model: str, api_key: str, base_url: str = "") -> Crew:
    @tool("search_usecases")
    def search_usecases(query: str, top_k: int = 5) -> str:
        """Semantic keyword search over use case names, descriptions, SAP T-codes, OCR/AI components and applications.
        Use for 'which use cases do X / use app Y / use T-code Z' questions. Returns the best matching records."""
        res = index.search(query, k=min(int(top_k), MAX_ROWS))
        if res.empty:
            return "NO MATCHES FOUND."
        return "\n".join(brief(r) for _, r in res.iterrows())

    @tool("filter_usecases")
    def filter_usecases(business_unit: str = "", use_case_type: str = "", phase: str = "", compliance: str = "",
                        geography: str = "", application: str = "", complexity: str = "", owner: str = "",
                        count_by: str = "") -> str:
        """Exact filtering and counting on structured columns. All arguments optional text (case-insensitive contains).
        phase examples: Production, Hypercare, Build, Design. compliance examples: SOX, GxP, Non-SOX.
        count_by (optional) = one column name, e.g. 'Business Unit', 'Current Phase', 'Use Case Type', to get counts and FTE totals."""
        d = index.filter(**{"Business Unit": business_unit, "Use Case Type": use_case_type, "Current Phase": phase,
                            "Compliance": compliance, "Geography": geography, "Applications Used": application,
                            "Complexity": complexity, "Process Owner": owner})
        if d.empty:
            return "NO MATCHES FOUND."
        head = f"TOTAL MATCHING USE CASES: {len(d)}; total FTE saved: {round(float(d['FTE Saved'].replace('', 0).astype(float).sum()), 1)}\n"
        if count_by and count_by in d.columns:
            g = d.groupby(count_by).size().sort_values(ascending=False)
            return head + "\n".join(f"{k}: {v}" for k, v in g.items())
        return head + f"(showing up to {MAX_ROWS})\n" + "\n".join(brief(r, 200) for _, r in d.head(MAX_ROWS).iterrows())

    llm = LLM(model=model, api_key=api_key or None, base_url=base_url or None, temperature=0.1, max_tokens=2500)
    agent = Agent(
        role="Intelligent Usecase Search Agent",
        goal="Find the use cases in the company tracker that answer the manager's question, using only tool results.",
        backstory=("You are a careful analyst for an automation Centre of Excellence. You never invent use cases, "
                   "numbers or dates. You always cite use case IDs (like IA.014)."),
        tools=[search_usecases, filter_usecases], llm=llm, verbose=False, allow_delegation=False, max_iter=5)
    task = Task(
        description=(f"Recent conversation (may be empty):\n{history}\n\nQuestion: {question}\n\n"
                     "Rules: 1) Use search_usecases for topic/description questions and filter_usecases for counts or "
                     "structured filters (you may use both). 2) Answer ONLY from tool output. 3) If tools return no "
                     "matches, say you could not find a matching use case and suggest a rephrase. 4) Never guess."),
        expected_output=("A concise markdown answer: one-line summary, then a bullet or table list of matching use cases "
                         "(ID, name, phase, owner, why it matches), ending with 'Sources: <IDs>'. Max 250 words."),
        agent=agent)
    return Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)


def ask(index, question, history, model, api_key, base_url="") -> str:
    result = build_crew(index, question, history, model, api_key, base_url).kickoff()
    return getattr(result, "raw", str(result))
