import os
import json
from datetime import datetime
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel
from sqlmodel import SQLModel, Field, create_engine, Session
from openai import OpenAI
from dotenv import load_dotenv

# ----------------------------
# Load environment variables
# ----------------------------
load_dotenv()

# Read values from .env
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
DB_URL = os.getenv("DATABASE_URL", "sqlite:///interview.db")

if not OPENAI_KEY:
    raise ValueError("OPENAI_API_KEY is missing in .env file")

client = OpenAI(api_key=OPENAI_KEY)

# ----------------------------
# Database Model
# ----------------------------
class InterviewResult(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    role: str
    mode: str
    question: str
    answer: str
    score: int
    difficulty: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)

# Create DB
engine = create_engine(DB_URL)
SQLModel.metadata.create_all(engine)

# ----------------------------
# FastAPI app
# ----------------------------
app = FastAPI()

class UserAnswer(BaseModel):
    role: str
    mode: str
    last_question: Optional[str] = None
    answer: Optional[str] = None
    difficulty: str = "medium"


@app.post("/next-question")
def generate_next_question(data: UserAnswer):

    prompt = f"""
    You are an expert interviewer.

    Role: {data.role}
    Interview Mode: {data.mode}
    Current Difficulty: {data.difficulty}

    Previous Question: {data.last_question}
    Candidate Answer: {data.answer}

    TASK:
    1. If answer exists:
        - Evaluate answer (technical or HR)
        - Give a score (0–10)
        - Adjust difficulty
        - Provide short feedback

    2. Generate the next question based on:
        - Role
        - Mode
        - Candidate performance

    Output strictly as JSON:
    {{
        "evaluation": "<1–2 sentence feedback>",
        "score": <0–10>,
        "next_question": "<text>",
        "difficulty": "<easy | medium | hard>"
    }}
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )

    result_text = response.choices[0].message.content

    # Parse JSON
    try:
        result = json.loads(result_text)
    except json.JSONDecodeError:
        raise ValueError(f"Invalid JSON returned: {result_text}")

    # Save answer in DB
    if data.answer and data.last_question:
        with Session(engine) as session:
            entry = InterviewResult(
                role=data.role,
                mode=data.mode,
                question=data.last_question,
                answer=data.answer,
                score=int(result["score"]),
                difficulty=result.get("difficulty", data.difficulty),
            )
            session.add(entry)
            session.commit()

    return result
