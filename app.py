from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent import ask

app = FastAPI(title="MkDocs guide agent")
app.mount("/screenshots", StaticFiles(directory="screenshots"), name="screenshots")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1600, pattern=r"\S")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse("index.html", headers={"Cache-Control": "no-cache"})


@app.post("/ask")
def answer(body: Question):
    try:
        return ask(body.question.strip())
    except (ConnectionError, RuntimeError, OSError) as exc:
        raise HTTPException(503, "Check Ollama and run python retrieval.py to build the indexes.") from exc
