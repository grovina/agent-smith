"""
Console entrypoint: a tiny chat loop (REPL) for our agent.

We keep I/O here and the tool orchestration inside Agent for clarity.
"""

import src.agent


def main() -> None:
    agent = src.agent.Agent()

    print("Agent is ready. Type your message.\n")
    while True:
        user_text = input("You: ").strip()
        answer = agent.run_turn(user_text)
        print(f"Agent: {answer}\n")

if __name__ == "__main__":
    main()


