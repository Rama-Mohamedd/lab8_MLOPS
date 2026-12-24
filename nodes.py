import re
import sqlite3

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel

from tools import get_schema, run_query


class Claim(BaseModel):
    name: str
    number: float


class Claims(BaseModel):
    claims: list[Claim]


# Each specialist has its own model setting, so any of them can be swapped alone.
analyst_llm = ChatOllama(model="qwen2.5:3b", temperature=0, num_ctx=4096)
writer_llm = ChatOllama(model="qwen2.5:3b", temperature=0.3, num_ctx=4096)
reviewer_llm = ChatOllama(model="qwen2.5:3b", temperature=0, num_ctx=4096).with_structured_output(Claims)

MAX_ATTEMPTS = 8  # specialist calls allowed per question
KEY_ROWS = 5      # rows a report must mention


def supervisor_node(state):
    """Router: looks at the state and decides who works next."""
    if state["review_status"] == "approved" or state["attempts"] >= MAX_ATTEMPTS:
        step = "FINISH"
    elif not state["data"]:
        step = "Analyst"
    elif not state["report"] or state["review_status"] == "rejected":
        step = "Writer"
    else:
        step = "Reviewer"
    return {"next_step": step}


def extract_sql(text: str) -> str:
    match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return (match.group(1) if match else text).strip()


def analyst_node(state):
    """Specialist 1: turns the question into SQL and runs it."""
    system = f"""You are a data analyst. Write ONE SQLite SELECT query that answers the user's question.
Database schema (-> marks foreign keys):
{get_schema()}

Rules:
- Use only the tables and columns above.
- Select readable names together with the numbers, and give computed columns an alias.
- Output only the query inside ```sql ... ```."""

    # Memory: earlier questions and queries of this thread, so follow-up questions work.
    history = [m for m in state["messages"][:-1] if m.type == "human" or m.name == "Analyst"][-4:]
    prompt = state["question"]
    if state["feedback"]:
        prompt += f"\n\nYour previous query was:\n{state['sql']}\nIt was rejected: {state['feedback']}\nWrite a corrected query."

    response = analyst_llm.invoke([SystemMessage(system), *history, HumanMessage(prompt)])
    sql = extract_sql(response.content)

    try:
        data = run_query(sql)
        feedback = "" if data else "The query returned no rows."
    except (sqlite3.Error, sqlite3.Warning) as e:
        data, feedback = "", f"SQL error: {e}"

    return {
        "messages": [AIMessage(f"```sql\n{sql}\n```", name="Analyst")],
        "sql": sql,
        "data": data,
        "feedback": feedback,
        "attempts": state["attempts"] + 1,
    }


def writer_node(state):
    """Specialist 2: turns the rows into a short report."""
    row_count = state["data"].count("\n")
    limit = f" Mention only the first {KEY_ROWS} rows." if row_count > KEY_ROWS else ""
    messages = [HumanMessage(f"""You are a business report writer. Answer the question using ONLY the data below.
Question: {state['question']}
Data:
{state['data']}

Write a title and at most 4 sentences. Mention the rows in the order given.{limit}
Copy names and numbers exactly. Do not calculate new numbers or add facts that are not in the data.""")]
    if state["feedback"]:
        messages += [
            AIMessage(state["report"]),
            HumanMessage(f"Fix this mistake: {state['feedback']}\nReply with only the corrected report."),
        ]

    report = writer_llm.invoke(messages).content.strip()
    return {
        "messages": [AIMessage(report, name="Writer")],
        "report": report,
        "review_status": "",
        "feedback": "",
        "attempts": state["attempts"] + 1,
    }


def find_numbers(text: str) -> list:
    return [float(n.replace(",", "")) for n in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)]


def is_number(cell: str) -> bool:
    return re.fullmatch(r"-?\d+(\.\d+)?", cell) is not None


def check_report(report: str, claims: list, data: str, question: str) -> list:
    """Compare the report and the claims found in it with the rows. Returns the problems."""
    problems = []
    rows = [line.split(" | ") for line in data.splitlines()[1:]]

    # Every number must come from the data or the question (or be a rank / row count).
    known = find_numbers(data) + find_numbers(question) + list(range(1, len(rows) + 1))
    for n in find_numbers(report):
        if not any(abs(n - k) < 0.01 for k in known):
            problems.append(f"{n:g} is not in the data.")

    # Every claimed number must belong to the name it is paired with.
    for claim in claims:
        for row in rows:
            names = [c.lower() for c in row if not is_number(c)]
            numbers = [float(c) for c in row if is_number(c)]
            subject = claim.name.lower()
            if any(n in subject or subject in n for n in names) and not any(
                abs(claim.number - n) < 0.01 for n in numbers
            ):
                problems.append(f"{claim.number:g} is not the value of {claim.name}, its row is: {' | '.join(row)}.")

    # The main rows must all be mentioned, in the same order as the data.
    names = [next((c for c in row if not is_number(c)), None) for row in rows[:KEY_ROWS]]
    names = [n for n in names if n]
    positions = [report.lower().find(n.lower()) for n in names]
    if -1 in positions:
        problems.append(f"{names[positions.index(-1)]} is missing.")
    elif positions != sorted(positions):
        problems.append(f"Mention them in this order: {', '.join(names)}.")
    return list(dict.fromkeys(problems))  # no duplicates


def reviewer_node(state):
    """Specialist 3: the LLM extracts the claims, then Python verifies them.

    A small model is unreliable when asked "is this report correct?", but it is
    good at extraction, so the final verdict is left to check_report().
    """
    result = reviewer_llm.invoke(
        "List every (name, number) pair stated in this report, "
        f"where name is the person, item or place the number belongs to.\n\n{state['report']}"
    )
    problems = check_report(state["report"], result.claims, state["data"], state["question"])
    status = "rejected" if problems else "approved"
    review = " ".join(problems) or f"All {len(result.claims)} extracted claims match the data."

    return {
        "messages": [AIMessage(f"{status.upper()}: {review}", name="Reviewer")],
        "review_status": status,
        "feedback": " ".join(problems),
        "attempts": state["attempts"] + 1,
    }
