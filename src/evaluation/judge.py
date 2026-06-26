import os
import json
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

JUDGE_PROMPT = """You are an evaluation judge for a RAG (Retrieval Augmented Generation) system.

Given a question, a reference answer, and a retrieved context, determine:
1. Whether the retrieved context contains enough information to answer the question correctly.
2. Whether the reference answer is supported by the retrieved context.

Respond ONLY with a JSON object in this exact format:
{{
    "context_has_answer": true or false,
    "answer_supported": true or false,
    "confidence": 0.0 to 1.0,
    "reason": "one sentence explanation"
}}

Question: {question}
Reference Answer: {reference_answer}
Retrieved Context: {context}"""


def judge_retrieval(
    question: str,
    reference_answer: str,
    retrieved_chunks: list[dict],
    top_k: int = 3
) -> dict:
    """
    Uses Groq LLM to judge whether retrieved context supports the answer.
    Only sends top_k chunks to stay within token limits.
    """
    context = "\n\n---\n\n".join([r["text"] for r in retrieved_chunks[:top_k]])

    prompt = JUDGE_PROMPT.format(
        question=question,
        reference_answer=reference_answer,
        context=context
    )

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=200,
        )

        raw = response.choices[0].message.content.strip()

        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        result = json.loads(raw)
        result["judge_called"] = True
        return result

    except Exception as e:
        return {
            "context_has_answer": False,
            "answer_supported": False,
            "confidence": 0.0,
            "reason": f"Judge error: {str(e)}",
            "judge_called": False
        }