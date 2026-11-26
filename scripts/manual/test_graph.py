from langchain_core.messages import HumanMessage

from personal_assistant.agent.graph import agent_graph
from personal_assistant.agent.state import MessagesState

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "test_session_1"}}

    # Turn 1
    print("--- Turn 1 ---")
    state1 = MessagesState(messages=[HumanMessage(content="Hello! Remember that my favorite fruit is Mango.")])
    res1 = agent_graph.invoke(state1, config=config)
    print("Miku:", res1["messages"][-1].content)

    # Turn 2 (checking memory)
    print("\n--- Turn 2 (Testing Memory) ---")
    state2 = MessagesState(messages=[HumanMessage(content="What is my favorite fruit?")])
    res2 = agent_graph.invoke(state2, config=config)
    print("Miku:", res2["messages"][-1].content)