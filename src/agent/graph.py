import sqlite3
from pathlib import Path
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph, START, END
from agent.model_node import model_node
from agent.state import MessagesState
from tools.tool_node import tool_node, should_continue
from tools.ocr_node import ocr_node
from tools.ocr_loop import should_loop_ocr
agent_builder = StateGraph(MessagesState)

agent_builder.add_node("model", model_node)
agent_builder.add_node("tools", tool_node)
agent_builder.add_node("ocr", ocr_node)

agent_builder.add_edge(START, "model")
agent_builder.add_conditional_edges("model", should_continue, ["tools", END])
agent_builder.add_conditional_edges("ocr", should_loop_ocr, ["ocr", "model"])
agent_builder.add_conditional_edges("tools", should_loop_ocr, ["ocr", "model"])
_DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "checkpoints.db"
_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
_conn = sqlite3.connect(str(_DB_PATH), check_same_thread=False)
checkpointer = SqliteSaver(_conn)
agent_graph = agent_builder.compile(checkpointer=checkpointer)