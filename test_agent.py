import agent

questions = [
    "What do I have this week?",
    "How many days until the COE 292 project deadline?",
    "When is the next ICS 202 quiz?",
    "When is the ICS 202 final exam?",
]

for q in questions:
    r = agent.run_agent(q)
    print("\nQ:", q)
    print("A:", r["answer"])
    print("Sources:", r["sources"])