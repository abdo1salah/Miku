from pathlib import Path
from agent.graph import agent_graph
from agent.state import MessagesState
from langchain_core.messages import HumanMessage
from personal_assistant.config import PROJECT_ROOT

def test_ocr_and_summarize():
    pdf_path = PROJECT_ROOT / "src" / "testing" / "files" / "Attention is all you need.pdf"
    
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at {pdf_path}")

    print(f"[*] Testing OCR and Summarization on: {pdf_path.name}")
    print("[*] Invoking agent graph...")

    prompt = (
        f"Please read and summarize the following PDF document: {pdf_path.resolve()}"
    )

    state = MessagesState(messages=[HumanMessage(content=prompt)])
    config = {"configurable": {"thread_id": "test_ocr_session"}}

    # Stream graph updates to monitor node-by-node execution
    for event in agent_graph.stream(state, config=config, stream_mode="updates"):
        for node_name, node_update in event.items():
            print(f"\n---> Finished Node: [{node_name}]")
            if "pdf_pages" in node_update and node_update.get("pdf_pages"):
                print(f"     Total pages loaded: {len(node_update['pdf_pages'])}")
            if "current_page_idx" in node_update:
                print(f"     Current page index: {node_update['current_page_idx']}")
            if "ocr_results" in node_update and node_update.get("ocr_results"):
                print(f"     Accumulated OCR pages: {len(node_update['ocr_results'])}")
            if "messages" in node_update:
                for msg in node_update["messages"]:
                    msg_preview = str(msg.content)[:120].replace('\n', ' ')
                    print(f"     Message [{type(msg).__name__}]: {msg_preview}...")

    # Fetch final state
    final_state = agent_graph.get_state(config)
    last_message = final_state.values["messages"][-1]
    
    print("\n" + "=" * 50)
    print("FINAL AGENT SUMMARY:")
    print("=" * 50)
    print(last_message.content)
    print("=" * 50)


if __name__ == "__main__":
    test_ocr_and_summarize()
