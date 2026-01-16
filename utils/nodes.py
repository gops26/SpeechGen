from utils.state import SpeechGen
from huggingface_hub import InferenceClient
from openai import OpenAI
from transformers import VitsModel, AutoTokenizer
import torch
import soundfile as sf
from IPython.display import Audio
import os
from dotenv import load_dotenv
load_dotenv()


def generate_content(state:SpeechGen):
    "generates the content to the speech"
    print("entered generate content")
    client = InferenceClient(
        model="moonshotai/Kimi-K2-Instruct",
        provider="novita",
        api_key=os.getenv("HF_TOKEN")

    )
    messages = [
        {"role":"system", "content":"you are an experienced speech writer only give what the speaker should speak, dont add other than that"},
        {"role":"user", "content":state["input_instruction"]}
    ]

    response = client.chat_completion(
        messages=messages
    )
    state["speech_content"] = response.choices[0].message.content
    return state


model = VitsModel.from_pretrained("facebook/mms-tts-eng")
tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-eng")

def text_to_speech(state:SpeechGen):
    """this function creates a speech"""
    print("entered in text to speech")
    if not state["speech_content"]:
        raise ValueError
    else:
        inputs = tokenizer(state["speech_content"], return_tensors="pt")
        with torch.no_grad():
            output = model(**inputs).waveform
        audio_array = output.numpy().squeeze()
        sampling_rate = model.config.sampling_rate
        
        # Save audio
        sf.write("output.wav", audio_array, sampling_rate)
        
        return state