"""The Streamlit add-on: options passed through, and clicks that filter other visuals.

The Streamlit calls are replaced by recorders, so the tests see the exact arguments. The
apps in test_docs.py and test_report.py run through real Streamlit.
"""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("altair")

import semantic_polars as spl
import semantic_polars.streamlit as pst
from semantic_polars import SUM
from semantic_polars.report import Report


class Recorder:
    """Stands in for ``st``: records each call, and returns the answer set for it."""

    def __init__(self, real: Any) -> None:
        self.column_config = real.column_config
        self.session_state: dict[str, Any] = {}
        self.calls: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}
        self.answers: dict[str, Any] = {}

    def __getattr__(self, name: str) -> Any:
        def call(*args: Any, **kwargs: Any) -> Any:
            self.calls[name] = (args, kwargs)
            return self.answers.get(name)

        return call


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    recorder = Recorder(pst.st)
    monkeypatch.setattr(pst, "st", recorder)
    return recorder


@pytest.fixture
def model() -> spl.Model:
    m = spl.Model()
    sales = m.add_table(
        "Sales",
        pl.DataFrame(
            {
                "Region": ["East", "West", "West"],
                "Date": [dt.datetime(2024, 1, d) for d in (1, 2, 3)],
                "Amount": [10, 20, 30],
            }
        ),
        columns={"Region": {"description": "Where."}},
    )
    m.add_measure("Total", SUM(sales["Amount"]), format_string="#,0", description="All.")
    return m


def test_card_passes_options_through(fake: Recorder, model: spl.Model) -> None:
    report = Report(model)
    pst.card(report, model["Total"])
    assert fake.calls["metric"][1] == {
        "label": "Total",
        "value": "60",
        "delta": None,
        "help": "All.",
    }
    pst.card(report, model["Total"], border=True, help="Mine.", label="Revenue", delta="+5")
    assert fake.calls["metric"][1] == {
        "label": "Revenue",
        "value": "60",
        "delta": "+5",
        "help": "Mine.",
        "border": True,
    }
    pst.card(report, model["Total"], delta=model["Total"], help=None, format_string="$#,0.0")
    kwargs = fake.calls["metric"][1]
    assert (kwargs["value"], kwargs["delta"], kwargs["help"]) == ("$60.0", "60", None)


def test_table_merges_column_config(fake: Recorder, model: spl.Model) -> None:
    config = pst.st.column_config
    pst.table(
        Report(model),
        [model.table("Sales")["Region"]],
        [model["Total"]],
        column_config={"Region": config.TextColumn(width="large"), 1: "Revenue"},
        hide_index=False,
        row_height=50,
    )
    kwargs = fake.calls["dataframe"][1]
    region, total = kwargs["column_config"]["Region"], kwargs["column_config"]["Total"]
    assert (region["label"], region["help"], region["width"]) == ("Region", "Where.", "large")
    assert (total["label"], total["help"]) == ("Revenue", "All.")
    assert (kwargs["hide_index"], kwargs["row_height"]) == (False, 50)
    assert "on_select" not in kwargs


def test_table_click_filters_other_visuals_and_runs_my_callback(
    fake: Recorder, model: spl.Model
) -> None:
    region = model.table("Sales")["Region"]
    mine: list[str] = []
    pst.table(
        Report(model), [region], [model["Total"]], key="t", on_select=lambda: mine.append("ran")
    )
    fake.session_state["t"] = SimpleNamespace(selection=SimpleNamespace(rows=[1]))
    fake.calls["dataframe"][1]["on_select"]()
    assert mine == ["ran"]
    report = pst.report(model)
    assert report.card(model["Total"]).value == 50
    assert report.card(model["Total"], name="t").value == 60
    # Several rows, one of them the total row, with selection_mode="multi-row".
    fake.session_state["t"] = SimpleNamespace(selection=SimpleNamespace(rows=[0, 1, 2]))
    fake.calls["dataframe"][1]["on_select"]()
    assert pst.report(model).selections[0].values == ("East", "West")
    # Turned off: the earlier click no longer filters.
    pst.table(Report(model), [region], [model["Total"]], key="t", on_select="ignore")
    assert fake.calls["dataframe"][1]["on_select"] == "ignore"
    assert pst.report(model).selections == []


def test_bar_chart_customize_and_click(fake: Recorder, model: spl.Model) -> None:
    region = model.table("Sales")["Region"]
    pst.bar_chart(
        Report(model),
        region,
        model["Total"],
        key="b",
        customize=lambda c: c.mark_bar(color="teal").properties(title="Mine"),
        theme=None,
    )
    (chart,), kwargs = fake.calls["altair_chart"]
    drawn = chart.to_dict()
    assert (drawn["mark"]["color"], drawn["title"]) == ("teal", "Mine")
    assert drawn["encoding"]["x"]["sort"] == ["East", "West"]
    assert (kwargs["theme"], kwargs["key"]) == (None, "b")
    fake.session_state["b"] = SimpleNamespace(selection={"pick": [{"category": "West"}]})
    kwargs["on_select"]()
    assert pst.report(model).card(model["Total"]).value == 50


def test_slicers_pass_options_through(fake: Recorder, model: spl.Model) -> None:
    region, date = model.table("Sales")["Region"], model.table("Sales")["Date"]
    report = Report(model)
    fake.answers["multiselect"] = ["West"]
    pst.multiselect(report, region, placeholder="Any", label="Where")
    kwargs = fake.calls["multiselect"][1]
    assert (kwargs["placeholder"], kwargs["label"], kwargs["help"]) == ("Any", "Where", "Where.")
    assert report.card(model["Total"]).value == 50

    report = Report(model)
    fake.answers["selectbox"] = 1
    picked = pst.dropdown(report, region, options=["West"], format_func=str.upper)
    show = fake.calls["selectbox"][1]["format_func"]
    assert (picked, show(0), show(1)) == ("West", "All", "WEST")
    assert report.slicer_data(region).selected == ["West"]

    report = Report(model)
    fake.answers["date_input"] = dt.date(2024, 1, 3)
    assert pst.date_range(report, date, value=dt.date(2024, 1, 3)) is not None
    assert report.card(model["Total"]).value == 30
    fake.answers["date_input"] = (dt.date(2024, 1, 1), dt.date(2024, 1, 3))
    pst.date_range(report, date)  # the full range is no filter
    assert report.selections == []


def test_cross_filter_from_my_own_visual(fake: Recorder, model: spl.Model) -> None:
    region = model.table("Sales")["Region"]
    pst.cross_filter("mine", region, ["East"])
    report = pst.report(model)
    assert report.card_data(model["Total"]).value == 10
    assert report.chart_data(region, model["Total"], name="mine").frame.height == 2
    pst.cross_filter("mine", region, [])
    assert pst.report(model).selections == []


def test_options_work_in_real_streamlit() -> None:
    from streamlit.testing.v1 import AppTest

    def app() -> None:
        import datetime as dt

        import polars as pl
        import streamlit as st

        import semantic_polars as spl
        import semantic_polars.streamlit as pst

        m = spl.Model()
        t = m.add_table(
            "T",
            pl.DataFrame(
                {
                    "R": ["a", "b"],
                    "G": ["x", "x"],
                    "D": [dt.datetime(2024, 1, 1), dt.datetime(2024, 1, 2)],
                }
            ).with_columns(V=pl.Series([1, 2])),
        )
        total = m.add_measure("Total", spl.SUM(t["V"]), format_string="0")
        report = pst.report(m)
        pst.multiselect(report, t["R"], default=["b"], placeholder="Any")
        pst.dropdown(report, t["G"], key="d", label_visibility="collapsed")
        pst.date_range(report, t["D"], format="YYYY-MM-DD")
        pst.card(report, total, border=True, help="Mine", delta_color="off")
        config = {"R": st.column_config.TextColumn(width="large")}
        pst.table(report, [t["R"]], [total], key="t", column_config=config, row_height=40)
        pst.bar_chart(report, t["R"], total, key="b", theme=None)
        pst.line_chart(report, t["R"], total, key="l", customize=lambda c: c.interactive())
        data = report.table_data([t["R"]], [total], totals=False)
        st.dataframe(data.labeled(), column_config=pst.column_config(data))

    run = AppTest.from_function(app).run()
    assert not run.exception, run.exception
    assert (run.metric[0].value, run.metric[0].help) == ("2", "Mine")
