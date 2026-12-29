from pathlib import Path
from unittest.mock import Mock

from streamlit.testing.v1 import AppTest

from src.index import corpus_index
from src.models import AnswerResponse, Citation
from src.retrieve import full_text

APP = Path(__file__).resolve().parents[1] / "src" / "app" / "streamlit_app.py"


def test_streamlit_submission_renders_text_sources_and_metrics(tmp_path, monkeypatch):
    index = tmp_path / "corpus.zip"
    index.touch()
    monkeypatch.setattr(corpus_index, "CORPUS_INDEX_PATH", index)
    model_text = "<script>test</script> [1]"
    paper_text = "<img src=invalid> Evidence."
    pipeline = Mock()
    pipeline.query.return_value = AnswerResponse(
        query="A test question",
        system_name="Plain RAG",
        answer=model_text,
        citations=[
            Citation(
                number=1, paper_title="QLoRA", paper_id="2305.14314", page=2,
                section="Methods", url="https://arxiv.org/abs/2305.14314v1",
                supporting_text=paper_text,
            )
        ],
        total_tokens=123,
        latency_ms=1250,
    )
    monkeypatch.setattr(full_text, "CorpusRAGPipeline", Mock(return_value=pipeline))
    app = AppTest.from_file(str(APP)).run()
    app.text_area[0].set_value("A test question")
    app.button[0].click().run()
    assert not app.exception
    pipeline.query.assert_called_once_with("A test question")
    assert model_text in [item.value for item in app.text]
    assert paper_text in [item.value for item in app.text]
    assert app.expander[0].label == "Source [1] · Page 2"
    assert [(item.label, item.value) for item in app.metric] == [
        ("Latency", "1.25 s"), ("LLM tokens", "123"),
    ]
