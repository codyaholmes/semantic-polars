"""Phase 8: the framework-neutral report layer and the Streamlit add-on."""

from __future__ import annotations

import datetime as dt
import sys
from decimal import Decimal
from pathlib import Path

import polars as pl
import pytest

import semantic_polars as spl
from semantic_polars import CALCULATE, DIVIDE, SUM
from semantic_polars.report import Report, format_value

ROOT = Path(__file__).parent.parent


@pytest.fixture
def model() -> spl.Model:
    m = spl.Model()
    product = m.add_table(
        "Product",
        pl.DataFrame(
            {
                "ProductKey": [1, 2, 3],
                "Color": ["Red", "Blue", "Red"],
                "Size": ["M", "L", "S"],
                "SizeOrder": [2, 3, 1],
            }
        ),
        columns={
            "Color": {"description": "Paint color.", "display_name": "Colour"},
            "SizeOrder": {"is_hidden": True},
        },
    )
    product["Size"].sort_by_column = product["SizeOrder"]
    sales = m.add_table(
        "Sales",
        pl.DataFrame(
            {
                "ProductKey": [1, 1, 2, 3, 3],
                "Date": [dt.datetime(2024, 1, d) for d in (1, 2, 3, 4, 5)],
                "Amount": [10.0, 5.0, 2.5, 1.0, 100.0],
            }
        ),
    )
    m.add_relationship(sales["ProductKey"], product["ProductKey"])
    total = m.add_measure(
        "Total", SUM(sales["Amount"]), table=sales, format_string="#,0.00", description="All."
    )
    m.add_measure(
        "Share",
        DIVIDE(total, CALCULATE(total, spl.ALL(product))),
        table=sales,
        format_string="0.0%",
    )
    return m


def test_card_is_formatted_and_labelled(model: spl.Model) -> None:
    card = Report(model).card(model["Total"])
    assert (card.value, card.text, card.label, card.tooltip) == (118.5, "118.50", "Total", "All.")


def test_table_has_a_total_row_evaluated_like_power_bi(model: spl.Model) -> None:
    product = model.table("Product")
    visual = Report(model).table([product["Color"]], [model["Total"], model["Share"]])
    assert visual.total == 2
    assert visual.data.columns == ["Product[Color]", "[Total]", "[Share]"]
    assert visual.data.rows() == [
        ("Blue", 2.5, 2.5 / 118.5),
        ("Red", 116.0, 116 / 118.5),
        (None, 118.5, 1.0),
    ]
    assert visual.text.columns == ["Colour", "Total", "Share"]
    assert visual.text.rows()[-1] == ("Total", "118.50", "100.0%")
    assert visual.fields[0].tooltip == "Paint color."
    assert visual.body().height == 2


def test_rows_follow_the_sort_by_column(model: spl.Model) -> None:
    product = model.table("Product")
    visual = Report(model).table([product["Size"]], [model["Total"]], totals=False)
    assert visual.data["Product[Size]"].to_list() == ["S", "M", "L"]
    by_value = Report(model).table(
        [product["Size"]], [model["Total"]], totals=False, sort_by=model["Total"]
    )
    assert by_value.data["[Total]"].to_list() == [2.5, 15.0, 101.0]


def test_slicers_filter_and_clear(model: spl.Model) -> None:
    report = Report(model)
    product, sales = model.table("Product"), model.table("Sales")
    report.select(product["Color"], ["Red"])
    assert report.card(model["Total"]).value == 116.0
    report.select_range(sales["Date"], dt.date(2024, 1, 2), dt.date(2024, 1, 4))
    assert report.card(model["Total"]).value == 6.0
    report.select_range(sales["Date"], None, dt.date(2024, 1, 1))
    assert report.card(model["Total"]).value == 10.0
    report.select(product["Color"], [])
    report.clear(sales["Date"])
    assert report.card(model["Total"]).value == 118.5


def test_cross_filter_skips_the_source_visual(model: spl.Model) -> None:
    report = Report(model)
    product = model.table("Product")
    report.select(product["Color"], ["Blue"], source="colors")
    own = report.table([product["Color"]], [model["Total"]], name="colors")
    assert own.body().height == 2  # the clicked visual still shows every color
    other = report.table([product["Size"]], [model["Total"]], name="sizes")
    assert other.body()["Product[Size]"].to_list() == ["L"]
    report.clear(product["Color"])  # a slicer clear doesn't touch the visual's selection
    assert len(report.selections) == 1


def test_card_data_defaults_and_overrides(model: spl.Model) -> None:
    report = Report(model)
    report.select(model.table("Product")["Color"], ["Red"])
    card = report.card_data(model["Total"], delta=model["Share"])
    assert (card.value, card.text, card.label, card.help) == (116.0, "116.00", "Total", "All.")
    assert (card.delta_value, card.delta_text) == (116 / 118.5, "97.9%")
    mine = report.card_data(model["Total"], label="Revenue", help="", format_string="$#,0")
    assert (mine.text, mine.label, mine.help) == ("$116", "Revenue", None)
    assert (mine.delta_value, mine.delta_text) == (None, None)


def test_table_data_labeled(model: spl.Model) -> None:
    visual = Report(model).table_data([model.table("Product")["Color"]], [model["Total"]])
    assert visual.labeled().rows() == [("Blue", 2.5), ("Red", 116.0), (None, 118.5)]
    assert visual.labeled().columns == visual.text.columns == ["Colour", "Total"]


def test_chart_data_is_tidy_and_ordered(model: spl.Model) -> None:
    report = Report(model)
    color, size = model.table("Product")["Color"], model.table("Product")["Size"]
    data = report.chart_data(size, model["Total"])
    assert data.frame.columns == ["x", "x_label", "series", "value", "text"]
    assert data.frame.rows()[0] == ("S", "S", "Total", 101.0, "101.00")
    assert data.x_order == ["S", "M", "L"]  # the sort-by column's order
    assert (data.x_title, data.y_title, data.series_title) == ("Size", "Total", "")
    assert data.value_formats == {"Total": "#,0.00"}
    assert data.x_values(["L", "nope"]) == ["L"]

    two = report.chart_data(size, [model["Total"], model["Share"]])
    assert two.series_order == ["Total", "Share"]
    assert two.frame.height == 6
    assert two.y_title == ""

    # One (name, expression) pair is one value.
    pair = report.chart_data(size, ("Double", model["Total"] * 2))
    assert pair.frame["value"].to_list() == [202.0, 30.0, 5.0]

    split = report.chart_data(size, model["Total"], series=color)
    assert split.series_title == "Colour"
    assert split.frame.select("x", "series", "value").rows() == [
        ("L", "Blue", 2.5),
        ("S", "Red", 101.0),
        ("M", "Red", 15.0),
    ]
    with pytest.raises(TypeError, match="exactly one value"):
        report.chart_data(size, [model["Total"], model["Share"]], series=color)


def test_chart_with_series_sorts_by_the_category_total() -> None:
    m = spl.Model()
    t = m.add_table("T", pl.DataFrame({"X": ["a", "a", "b"], "S": ["p", "q", "p"], "V": [3, 3, 5]}))
    total = m.add_measure("Sum V", SUM(t["V"]))
    data = Report(m).chart_data(t["X"], total, series=t["S"], sort_by=total, descending=True)
    assert data.x_order == ["a", "b"]  # 6 against 5, though b has the tallest single bar


def test_blank_category_is_labelled_like_power_bi() -> None:
    m = spl.Model()
    t = m.add_table("T", pl.DataFrame({"X": ["a", None], "V": [1, 2]}))
    report = Report(m)
    data = report.chart_data(t["X"], m.add_measure("Sum V", SUM(t["V"])))
    assert set(data.x_order) == {"a", "(Blank)"}
    assert data.x_values(["(Blank)"]) == [None]
    assert report.slicer_data(t["X"]).labels == ["a", "(Blank)"]


def test_slicer_data_reads_and_writes_the_selection(model: spl.Model) -> None:
    report = Report(model)
    color, date = model.table("Product")["Color"], model.table("Sales")["Date"]
    slicer = report.slicer_data(color)
    assert (slicer.label, slicer.help) == ("Colour", "Paint color.")
    assert (slicer.members, slicer.selected) == (["Blue", "Red"], [])
    slicer.select("Red")  # one value, not a list of letters
    assert slicer.selected == ["Red"]
    assert report.card(model["Total"]).value == 116.0
    slicer.select(None)
    assert (slicer.selection, report.selections) == (None, [])

    days = report.slicer_data(date)
    assert days.bounds == (dt.datetime(2024, 1, 1), dt.datetime(2024, 1, 5))
    assert days.labels[0] == "1/1/2024"
    days.select_range(dt.date(2024, 1, 5), None)
    assert days.selection is not None
    assert report.card(model["Total"]).value == 100.0
    days.clear()
    assert report.selections == []

    # A slicer with a source filters the other visuals but not that one.
    report.slicer_data(color, source="colors").select(["Blue"])
    assert report.card_data(model["Total"]).value == 2.5
    assert report.card_data(model["Total"], name="colors").value == 118.5


def test_slicer_labels_use_the_format_string_unless_they_collide(model: spl.Model) -> None:
    date = model.table("Sales")["Date"]
    date.format_string = "yyyy-mm-dd"
    assert Report(model).slicer_data(date).labels[0] == "2024-01-01"
    date.format_string = "mmm yyyy"  # every day would read "Jan 2024"
    assert Report(model).slicer_data(date).labels[0] == "1/1/2024"


def test_choices_and_fields(model: spl.Model) -> None:
    report = Report(model)
    assert report.choices(model.table("Product")["Size"]) == ["S", "M", "L"]
    keys = [f.key for f in report.fields()]
    assert "Product[SizeOrder]" not in keys
    assert {"[Total]", "[Share]", "Product[Color]"} <= set(keys)


def test_format_value() -> None:
    assert format_value(None, "0.00") == ""
    assert format_value(Decimal("1234.5"), "$#,0.00") == "$1,234.50"
    assert format_value(dt.datetime(2024, 3, 5), "m/d/yyyy") == "3/5/2024"
    with pytest.raises(spl.NotSupportedError):
        format_value(1.5, None, "de-DE")


def test_core_does_not_import_streamlit() -> None:
    import subprocess

    code = "import semantic_polars, semantic_polars.report, sys; print('streamlit' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_demo_app_runs() -> None:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "examples" / "sales_report" / "app.py"), default_timeout=120)
    app.run()
    assert not app.exception
    labels = [m.label for m in app.metric]
    assert labels == ["Sales", "Margin", "Margin %", "Orders", "Units"]
    assert app.metric[0].value.startswith("$")
    app.sidebar.selectbox[0].select_index(0).run()  # Year: All
    assert not app.exception
