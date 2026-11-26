"""Text-only test loop: bypass STT/TTS and chat with the agent via stdin/stdout."""

from langchain_core.messages import HumanMessage

from personal_assistant.agent.graph import agent_graph
from personal_assistant.agent.graph import session_config as make_session_config
from personal_assistant.agent.state import MessagesState


def main(session_id: str = "miku_text_session"):
    config = make_session_config(session_id)
    print(f"Text mode. Session: {session_id}")
    print("Type a command (or 'exit' to quit).")
    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input or user_input.lower() in {"exit", "quit"}:
            break
        state = MessagesState(messages=[HumanMessage(content=user_input)])
        try:
            response = agent_graph.invoke(state, config=config)
        except Exception as exc:
            print(f"[AGENT] Error: {exc}")
            continue
        result = response["messages"][-1].content
        print(f"[AGENT]: {result}")


if __name__ == "__main__":
    main()
