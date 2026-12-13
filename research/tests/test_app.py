from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

SRC = (Path(__file__).parents[2] / "app.py").read_text(encoding="utf-8")


def page(name):
    code = SRC[: SRC.index("st.navigation([")].replace("Path(__file__).parent", f"Path({str(Path(__file__).parents[2])!r})")
    at = AppTest.from_string(code + f"{name}()\n", default_timeout=60).run()
    assert not at.exception
    return at


def test_every_page_loads_for_both_years():
    for name in ("demand", "forecasts_page", "research_page", "ask"):
        page(name)


@pytest.mark.parametrize("hours,busiest", [((0, 24), "7 pm"), ((5, 6), "5 am"), ((0, 1), "12 am"), ((23, 24), "11 pm"), ((10, 20), "7 pm")])
def test_hour_filter(hours, busiest):
    at = page("demand")
    at.slider[0].set_value(hours).run()
    assert not at.exception
    assert next(m.value for m in at.metric if m.label == "Busiest hour") == busiest


def test_questions_are_answered_from_data():
    at = page("ask")
    at.chat_input[0].set_value("How do the boroughs compare?").run()
    assert "Manhattan 72.7%" in at.chat_message[-1].markdown[0].value
