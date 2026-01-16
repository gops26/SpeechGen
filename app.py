from fastapi import FastAPI, HTTPException,Request
from pydantic import BaseModel
from fastapi.templating import Jinja2Templates
from fastapi.responses import FileResponse
from agent import app as model
from pathlib import Path

app = FastAPI()

templates = Jinja2Templates(directory="./templates")

class TextIn(BaseModel):
    text: str

@app.post("/api/create")
def generate(payload: TextIn):
    result = model.invoke({"input_instruction":payload.text, "messages":[]})
    output_path = Path(r"C:\Users\Gopinath\Desktop\ht\speech_gen\output.wav")

    if isinstance(result, dict):
        for key in ("output_path", "output", "path"):
            print("checked the key: %s"%(key))
            if key in result and isinstance(result[key],str):
                output_path = Path(result[key])
                break
    if not output_path.exists():
        raise HTTPException(status_code=500, detail=f"Output file not found: {output_path}")

    return FileResponse(str(output_path), media_type="audio/wav", filename=output_path.name)


@app.get("/")
def home(req:Request):
    return templates.TemplateResponse(name="index.html",request=req )
