from src.llm.client import LLMClient, LLMError


def main() -> None:
    client = LLMClient()
    try:
        reply = client.complete(
            "Answer in one short sentence.",
            "What is two plus two?",
            use_cache=False,
        )
    except LLMError as error:
        raise SystemExit(str(error)) from None
    print(f"{client.provider} / {client.model} ({reply['tokens']} tokens)")
    print(reply["text"])


if __name__ == "__main__":
    main()
