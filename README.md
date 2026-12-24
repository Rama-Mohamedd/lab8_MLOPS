## The agents

- **Supervisor**: decides which agent works next.
- **Analyst**: writes a SQL query and gets the data.
- **Writer**: writes a short report from the data.
- **Reviewer**: checks the report and sends it back if something is wrong.

![Architecture](architecture.png)

## How it works

1. I ask a question, for example "Which 3 genres have the most tracks?"
2. The Analyst gets the data from the database.
3. The program pauses and asks me if the data is right.
4. The Writer writes the report and the Reviewer checks it.
5. If the report is rejected, the Writer fixes it. If it is approved, it is printed.

The system remembers earlier questions while it is running, using a LangGraph checkpointer (`MemorySaver`).

## Example run

See [run_log.txt](run_log.txt).
