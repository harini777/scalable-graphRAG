import streamlit as st

from src.llm.client import LLMError
from src.models import AnswerResponse


@st.cache_resource(scope="session", max_entries=1, show_spinner=False)
def get_pipeline(index_version: int):
    from src.retrieve.full_text import CorpusRAGPipeline

    return CorpusRAGPipeline()


def show_answer(response: AnswerResponse) -> None:
    st.subheader("Answer")
    st.text(response.answer)

    if response.citations:
        st.subheader("Sources")
        for source in response.citations:
            with st.expander(f"Source [{source.number}] · Page {source.page}"):
                st.text(source.paper_title)
                st.text(source.section)
                st.text(source.supporting_text)
                if source.url and source.url.startswith("https://arxiv.org/abs/"):
                    st.link_button("View on arXiv", source.url)

    latency, tokens = st.columns(2)
    latency.metric("Latency", f"{response.latency_ms / 1000:.2f} s")
    tokens.metric("LLM tokens", f"{response.total_tokens:,}")


def main() -> None:
    st.set_page_config(page_title="scalable-graphRAG", layout="centered")
    st.title("Ask the research papers")
    st.caption("Plain RAG · Research on LoRA and efficient language model adaptation")

    with st.form("paper_question"):
        question = st.text_area(
            "Question",
            placeholder="How does QLoRA reduce the memory needed for fine-tuning?",
            height=92,
        )
        submitted = st.form_submit_button("Ask", type="primary")

    if submitted:
        st.session_state.pop("answer", None)
        if not question.strip():
            st.warning("Enter a question about the papers.")
        else:
            try:
                with st.spinner("Searching papers and checking citations…"):
                    from src.index.corpus_index import CORPUS_INDEX_PATH

                    try:
                        index_version = CORPUS_INDEX_PATH.stat().st_mtime_ns
                    except FileNotFoundError:
                        raise ValueError(
                            "Build the corpus index with python -m src.index.build_index --source corpus."
                        ) from None
                    st.session_state.answer = get_pipeline(index_version).query(question)
            except (OSError, ValueError, LLMError) as error:
                st.error(str(error))

    if "answer" in st.session_state:
        show_answer(st.session_state.answer)


if __name__ == "__main__":
    main()
