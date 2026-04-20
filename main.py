# main.py

from app.agent import run_agent

while True:
    query = input("Ask: ")
    answer = run_agent(query)
    print("\n🤖", answer, "\n")