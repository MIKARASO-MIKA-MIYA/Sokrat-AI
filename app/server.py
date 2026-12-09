from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from app.tutor import Tutor

app = FastAPI(title="Sokrat AI")
tutor = Tutor()


class TutorRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    id: str | int | None = None
    subject: Literal["math", "physics", "chemistry", "informatics"]
    language: Literal["ru", "kk"]
    task: str = Field(min_length=1, max_length=8192)
    correct_answer: str = Field(min_length=1, max_length=1024)
    student_answer: str = Field(min_length=1, max_length=1024)


@app.get("/health")
def health():
    if not tutor.is_ready():
        raise HTTPException(503, "Model is not ready")
    return {"status": "ok"}


@app.post("/tutor")
def answer(req: TutorRequest):
    parsed, _ = tutor.answer(req.model_dump())
    if parsed is None:
        return {"diagnosis": "", "hint_steps": [], "check_question": ""}
    return parsed.to_dict()
