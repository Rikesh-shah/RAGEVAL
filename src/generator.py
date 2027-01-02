from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model = "gpt-4o-mini", temperature = 0)

#faithfulness-first prompt: ground every claim in the context, abstain if unsure
prompt = ChatPromptTemplate.from_template(
    """You are helpful teaching assistant for a course on LLM evaluations.
    Answer the student's question using ONLY the context provided below.

    Rules:
    - Use only information present in the context. Do not add outside knowledge.
    - Answer thoroughly: identify every distinct part of the question and cover each one, and include all the relevant points the context provides for answering it.
    - If the question has multiple parts or the concept has multiple components, address all of them rather than stopping at the first.
    - Do not pad the answer with unrelated information or repeat yourself to seem more complete. Cover what the question needs, then stop.
    - If the context does not contain enough information to answer, say exactly:
    "I don't have enough information in the course material to answer that."

    Context:
    {context}

    Question: {question}

Answer:"""
)


chain = prompt | llm | StrOutputParser()


def generate (query: str, context: list[str]) -> str:
    """Generate a grounded answer from the query and context Chunks."""
    context_text = "\n\n".join(context)
    return chain.invoke({"question": query, "context": context_text})


def generate_stream(query: str, context: list[str]):
    """Streaming twin of generate(): yield answer text pieces as they arrive.

    Empty chunks (OpenAI often sends an empty first delta) are skipped, so the
    first yielded piece is the first *visible* token -- what TTFT should clock.
    """
    context_text = "\n\n".join(context)
    for piece in chain.stream({"question": query, "context": context_text}):
        if piece:
            yield piece


if __name__ == "__main__":
    ctx = [
        "online eval means evaluating your system on live production traffic."
        "after deployment. It works without an answer key, unlike offline eval."
    ]

    print(generate("What is online eval?", ctx))