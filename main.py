from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"), base_url="https://openrouter.ai/api/v1"
)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PromptRequest(BaseModel):
    prompt: str


@app.get("/")
def home():
    return {"message": "Backend Running Successfully"}


@app.post("/generate")
async def generate(data: PromptRequest):

    try:

        response = client.chat.completions.create(
            model="openai/gpt-oss-120b:free",
            messages=[
                {
                    "role": "system",
                    "content": """
            You are an AI Prompt Assistant.

            Rules:
            - Explain concepts in simple language.
            - Use headings and bullet points.
            - Use real-world examples.
            - Avoid unnecessary technical jargon.
            - Answer like a college professor teaching beginners.
            - Keep responses structured and readable.
            - For coding questions, provide examples.
            """,
                },
                {"role": "user", "content": data.prompt},
            ],
        )

        return {"response": response.choices[0].message.content}

    except Exception as e:
        return {"response": f"Error: {str(e)}"}
