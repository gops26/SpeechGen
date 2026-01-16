from utils.state import SpeechGen
from utils.nodes import generate_content, text_to_speech
from langgraph.graph import START,END, StateGraph


graph = StateGraph(SpeechGen)

graph.add_node("generate",generate_content)
graph.add_node("text2speech",text_to_speech)
graph.add_edge(START, "generate")
graph.add_edge("generate", "text2speech")
graph.add_edge("text2speech",END)

app = graph.compile()
