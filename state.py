from typing import Annotated, List, TypedDict
from langgraph.graph.message import add_messages


class TeamState(TypedDict):
    messages: Annotated[List, add_messages]  # full conversation, kept across questions
    question: str       # the question being worked on
    sql: str            # last query written by the Analyst
    data: str           # rows returned by that query ("" = no valid data yet)
    report: str         # last report written by the Writer
    review_status: str  # "", "approved" or "rejected"
    feedback: str       # why the last step was rejected (SQL error, human or Reviewer)
    attempts: int       # specialist calls so far, stops endless loops
    next_step: str      # routing decision made by the Supervisor
