"""CrewAI agent that writes a short summary from records ALREADY retrieved by the query engine (no tool calls needed)."""
import os
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from crewai import Agent, Task, Crew, Process, LLM


def ask(question: str, context: str, model: str, api_key: str, base_url: str = "") -> str:
    llm = LLM(model=model, api_key=api_key or None, base_url=base_url or None, temperature=0.1, max_tokens=2500)
    agent = Agent(
        role="Intelligent Usecase Search Agent",
        goal="Summarise which tracker use cases answer the manager's question, using only the records provided.",
        backstory=("You are a careful analyst for an automation Centre of Excellence. You never invent use cases, "
                   "numbers or dates and you always cite use case IDs (like IA.014)."),
        llm=llm, verbose=False, allow_delegation=False)
    task = Task(
        description=(f"Question: {question}\n\nRecords from the tracker (the ONLY allowed source):\n{context}\n\n"
                     "Rules: answer only from these records; cite IDs; these are only the closest search matches, NOT the whole "
                     "tracker, so never count, total, rank or say that nothing else exists; if the records do not answer the question say "
                     "'No result found in the use case tracker details.'; do not add outside knowledge."),
        expected_output="A concise markdown summary (max 150 words) naming the best matching use cases with IDs and why they match.",
        agent=agent)
    result = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False).kickoff()
    return getattr(result, "raw", str(result))
