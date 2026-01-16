from typing import Annotated, Sequence,TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages 


class SpeechGen(TypedDict):
    input_instruction:str
    messages: Annotated[Sequence[BaseMessage], add_messages]
    speech_content:str | None