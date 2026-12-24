import sys

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from nodes import analyst_node, reviewer_node, supervisor_node, writer_node
from state import TeamState

# --- 1. Build the graph ---
workflow = StateGraph(TeamState)
workflow.add_node("Supervisor", supervisor_node)
workflow.add_node("Analyst", analyst_node)
workflow.add_node("Writer", writer_node)
workflow.add_node("Reviewer", reviewer_node)

workflow.add_edge(START, "Supervisor")
workflow.add_conditional_edges(
    "Supervisor",
    lambda state: state["next_step"],
    {"Analyst": "Analyst", "Writer": "Writer", "Reviewer": "Reviewer", "FINISH": END},
)
# Every specialist reports back to the Supervisor, which creates the loop.
workflow.add_edge("Analyst", "Supervisor")
workflow.add_edge("Writer", "Supervisor")
workflow.add_edge("Reviewer", "Supervisor")

# --- 2. Compile with memory and a human check before the report is written ---
graph = workflow.compile(checkpointer=MemorySaver(), interrupt_before=["Writer"])


def run_until_pause(graph_input, config):
    """Stream the graph and print what each agent did."""
    for update in graph.stream(graph_input, config=config, stream_mode="updates"):
        for node, changes in update.items():
            if node == "Supervisor":
                print(f"\n[Supervisor] next -> {changes['next_step']}")
            elif node in ("Analyst", "Writer", "Reviewer"):
                print(f"\n[{node}]\n{changes['messages'][-1].content}")
                if node == "Analyst":
                    print(f"Result:\n{changes['data'] or changes['feedback']}")


def ask(question, config):
    # Reset the working fields; "messages" is kept by the checkpointer.
    run_until_pause(
        {
            "messages": [HumanMessage(question)],
            "question": question,
            "sql": "", "data": "", "report": "",
            "review_status": "", "feedback": "", "attempts": 0,
        },
        config,
    )

    # Human-in-the-loop: the graph is paused while snapshot.next is not empty.
    while (snapshot := graph.get_state(config)).next:
        if snapshot.values["review_status"] != "rejected":  # ask once per dataset, not per rewrite
            answer = input("\nUse this data? (yes, or say what is wrong): ").strip()
            if answer.lower() not in ("yes", "y"):
                # Discard the data and send the comment back to the Analyst.
                graph.update_state(
                    config,
                    {"data": "", "feedback": answer or "The data does not answer the question.",
                     "next_step": "Analyst"},
                    as_node="Supervisor",
                )
        run_until_pause(None, config)

    final = graph.get_state(config).values
    if final["review_status"] == "approved":
        print(f"\n=== FINAL REPORT ===\n{final['report']}")
    else:
        print("\n=== STOPPED: no approved report within the attempt limit ===")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print("--- Data Report Team (type 'quit' to exit) ---")
    config = {"configurable": {"thread_id": "session_1"}}
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in ("quit", "exit"):
            break
        if question:
            ask(question, config)
