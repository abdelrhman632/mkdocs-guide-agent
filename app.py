from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agent import ask

app = FastAPI(title="MkDocs guide agent")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1600, pattern=r"\S")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse("index.html")


@app.post("/ask")
def answer(body: Question):
    try:
        return ask(body.question.strip())
    except (ConnectionError, RuntimeError, OSError) as exc:
        raise HTTPException(503, "Check Ollama and run python retrieval.py to build the indexes.") from exc
