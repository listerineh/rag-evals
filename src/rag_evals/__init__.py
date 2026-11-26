def main() -> None:
    import uvicorn

    from rag_evals.api import create_app

    uvicorn.run(create_app(), host="0.0.0.0", port=8000)
