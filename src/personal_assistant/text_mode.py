"""Text-only test loop: bypass STT/TTS and chat with the agent via stdin/stdout."""

from agent.graph import agent_graph
from agent.state import MessagesState
from langchain_core.messages import HumanMessage


def main():
    session_config = {"configurable": {"thread_id": "miku_text_session"}}
    print("Text mode. Type a command (or 'exit' to quit).")
    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input or user_input.lower() in {"exit", "quit"}:
            break
        state = MessagesState(messages=[HumanMessage(content=user_input)])
        response = agent_graph.invoke(state, config=session_config)
        result = response["messages"][-1].content
        print(f"[AGENT]: {result}")


if __name__ == "__main__":
    main()
