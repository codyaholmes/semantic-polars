"""Calculated columns: the fast paths give exactly what the row-by-row engine gives.

The fast paths are: aggregations after a context transition computed for every row
with one group-by (``_columns.py``), top-level variables that can't depend on the row
computed once, and CALCULATE skipping a transition that can't reach what it reads.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Callable
from decimal import Decimal
from typing import Any

import polars as pl
import pytest

import semantic_polars as spl
from semantic_polars import _vector


def _model() -> spl.Model:
    model = spl.Model()
    model.add_table(
        "Customers",
        pl.DataFrame(
            {
                "Acct": [1, 2, 3, 4, 5],
                "First": ["Ana", "Ben", "Cleo", "Dev", None],
                "Region": ["W", "E", "W", None, "E"],
            }
        ),
    )
    model.add_table(
        "Plans",
        pl.DataFrame({"PlanId": [10, 20, 30], "Plan": ["Gold", "Silver", "Self Pay"]}),
    )
    model.add_table(
        "Invoices",
        pl.DataFrame(
            {
                "InvoiceId": [100, 101, 102, 103, 104, 105, 106],
                "Acct": [1, 1, 2, 9, None, 3, 3],  # 9 has no customer, None is blank
                "Day": [dt.date(2024, 1, d) for d in (3, 9, 4, 5, 6, 7, 8)],
            }
        ),
    )
    model.add_table(
        "Lines",
        pl.DataFrame(
            {
                "InvoiceId": [100, 100, 101, 102, 103, 104, 105, 999, 106],
                "PlanId": [10, 30, 20, 10, None, 20, 30, 10, 77],
                "Amount": [
                    Decimal("10.5"),
                    Decimal("2.25"),
                    Decimal("7"),
                    Decimal("1"),
                    Decimal("3"),
                    None,
                    Decimal("4"),
                    Decimal("9"),
                    Decimal("1.1"),
                ],
                "Qty": [1, 2, 3, None, 5, 6, 7, 8, 9],
            },
            schema_overrides={"Amount": pl.Decimal(18, 4)},
        ),
        columns={"Amount": {"data_type": "currency"}},
    )
    model.add_table(
        "Visits",
        pl.DataFrame({"Acct": [1, 2, 2, 3, 7], "Minutes": [10, 20, 30, 40, 50]}),
    )
    model.add_table(  # no key column, with rows that repeat
        "Notes",
        pl.DataFrame(
            {
                "Acct": [1, 1, 2, 2, 3],
                "Text": ["called", "called", "texted", "TEXTED", "left vm"],
            }
        ),
    )
    model.add_table("Words", pl.DataFrame({"ID": [1, 2, 3], "Word": ["call", "text", "mail"]}))
    t = {x.name: x for x in model.tables}
    model.add_relationship(t["Invoices"]["Acct"], t["Customers"]["Acct"])
    model.add_relationship(t["Lines"]["InvoiceId"], t["Invoices"]["InvoiceId"])
    model.add_relationship(t["Lines"]["PlanId"], t["Plans"]["PlanId"])
    model.add_relationship(t["Visits"]["Acct"], t["Customers"]["Acct"])
    model.add_relationship(t["Notes"]["Acct"], t["Customers"]["Acct"])
    model.add_measure("Total", spl.SUM(t["Lines"]["Amount"]), table="Lines")
    model.add_measure("Units", spl.SUMX(t["Lines"], t["Lines"]["Qty"] * 2), table="Lines")
    return model


COLUMNS = [
    ("Customers", "COUNTROWS(RELATEDTABLE(Invoices))"),
    ("Customers", "COUNTROWS(RELATEDTABLE(Lines))"),
    ("Customers", "SUMX(RELATEDTABLE(Lines), Lines[Qty] * 3)"),
    ("Customers", "[Total]"),
    ("Customers", "CALCULATE(MAX(Invoices[Day]))"),
    ("Customers", "CALCULATE(DISTINCTCOUNT(Lines[PlanId]))"),
    ("Customers", 'IF(NOT COUNTROWS(RELATEDTABLE(Visits)), "None", Customers[First])'),
    ("Customers", "DIVIDE([Total], [Units])"),
    ("Invoices", "[Total]"),
    ("Invoices", "COUNTROWS(RELATEDTABLE(Visits))"),  # through the invoice's customer
    ("Invoices", "CALCULATE(COUNTROWS(Customers))"),
    ("Invoices", "CALCULATE(SUM(Visits[Minutes]))"),
    ("Invoices", "COUNTROWS(RELATEDTABLE(Plans))"),
    ("Lines", "CALCULATE(COUNTROWS(Invoices))"),
    ("Lines", "RELATED(Plans[Plan])"),
    ("Lines", 'RELATED(Customers[First]) & "-" & RELATED(Invoices[Day])'),
    ("Lines", "RELATED(Customers[Region])"),
    ("Customers", "RELATED(Plans[Plan])"),  # no relationship: an error
    ("Lines", "[Units]"),
    ("Lines", "CALCULATE(COUNTROWS(Visits))"),
    ("Plans", "[Total] + [Units]"),
    ("Notes", "CALCULATE(COUNTROWS(Notes))"),  # repeated rows filter together
    ("Notes", "CALCULATE(COUNTROWS(Visits))"),
    ("Visits", "CALCULATE(COUNTROWS(Notes))"),
    ("Words", "CALCULATE(COUNTROWS(Lines))"),  # unrelated: every line
    (
        "Notes",
        "VAR W1 = CALCULATE(SELECTEDVALUE(Words[Word]), Words[ID] = 1) "
        "VAR W2 = CALCULATE(SELECTEDVALUE(Words[Word]), Words[ID] = 2) "
        "RETURN CONTAINSSTRING(Notes[Text], W1) || CONTAINSSTRING(Notes[Text], W2)",
    ),
    (
        "Customers",
        "VAR N = COUNTROWS(Words) VAR M = N * 2 RETURN M + COUNTROWS(RELATEDTABLE(Invoices))",
    ),
    ("Customers", "CALCULATE(COUNTROWS(Words), Words[ID] > 1)"),
    # Tables built in each row: SUMMARIZECOLUMNS under CALCULATETABLE, SUMMARIZE of
    # RELATEDTABLE, with filters that replace the key's filter or not.
    (
        "Customers",
        "VAR T = CALCULATETABLE(SUMMARIZECOLUMNS(Customers[Acct], Invoices[InvoiceId], "
        '"@D", MAX(Invoices[Day]), "@P", CALCULATE(MAX(Plans[Plan]), '
        "NOT Lines[PlanId] IN {30})), NOT ISBLANK(Customers[Acct])) "
        "RETURN MAXX(FILTER(T, NOT ISBLANK([@P])), [@P])",
    ),
    (
        "Customers",
        "VAR T = CALCULATETABLE(SUMMARIZECOLUMNS(Invoices[InvoiceId], "
        '"@N", COUNTROWS(Lines)), Customers[Region] <> "Q") RETURN COUNTROWS(T)',
    ),
    (
        "Customers",
        'COUNTROWS(CALCULATETABLE(SUMMARIZECOLUMNS(Invoices[Acct], "@S", SUM(Lines[Qty]))))',
    ),
    (
        "Invoices",
        "VAR S = CALCULATETABLE(SUMMARIZE(RELATEDTABLE(Lines), Lines[PlanId]), "
        "NOT ISBLANK(Lines[PlanId])) "
        'RETURN CONCATENATEX(S, Lines[PlanId], " | ", Lines[PlanId], ASC)',
    ),
    (
        "Customers",
        'CONCATENATEX(SUMMARIZE(RELATEDTABLE(Lines), Plans[Plan]), Plans[Plan], ",", '
        "Plans[Plan], DESC)",
    ),
    ("Plans", "COUNTROWS(SUMMARIZE(RELATEDTABLE(Lines), Lines[InvoiceId]))"),
    # The invoice's customer filters Visits too: left to the row-by-row path.
    ("Invoices", "COUNTROWS(SUMMARIZE(RELATEDTABLE(Visits), Visits[Minutes]))"),
    (
        "Invoices",
        'COUNTROWS(CALCULATETABLE(SUMMARIZECOLUMNS(Visits[Minutes], "@N", COUNTROWS(Visits))))',
    ),
    ("Notes", 'CALCULATE(COUNTROWS(Notes), Notes[Text] = "called")'),  # refused: case
    ("Customers", "COUNTROWS(RELATEDTABLE(Invoices)) / 0"),
    ("Customers", "SUMX(RELATEDTABLE(Lines), Lines[Qty] * 9223372036854775807)"),
]


def _compute(table: str, formula: str, fast: bool) -> list[Any]:
    model = _model()
    _vector.ENABLED = fast
    try:
        column = model.add_column(table, "C", model.parse_dax(formula, table=table))
    except Exception as e:  # both paths must raise the same error
        return [type(e).__name__, str(e)]
    finally:
        _vector.ENABLED = True
    return model.table(table).data[column.name].to_list()


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=0, abs_tol=0) or (math.isnan(a) and math.isnan(b))
    return bool(a == b) and type(a) is type(b)


@pytest.mark.parametrize(("table", "formula"), COLUMNS, ids=[f for _, f in COLUMNS])
def test_fast_column_matches_row_by_row(table: str, formula: str) -> None:
    slow = _compute(table, formula, fast=False)
    fast = _compute(table, formula, fast=True)
    assert len(fast) == len(slow)
    assert all(_same(a, b) for a, b in zip(fast, slow, strict=True)), (fast, slow)


def _time(work: Callable[[], Any]) -> float:
    import time

    began = time.perf_counter()
    work()
    return time.perf_counter() - began


def test_relatedtable_column_is_grouped() -> None:
    """A RELATEDTABLE count over thousands of rows takes one group-by, not a pass per row."""
    n = 5000
    model = spl.Model()
    parent = model.add_table("P", pl.DataFrame({"K": range(n)}))
    child = model.add_table("C", pl.DataFrame({"K": [i % n for i in range(3 * n)]}))
    model.add_relationship(child["K"], parent["K"])
    formula = model.parse_dax("COUNTROWS(RELATEDTABLE(C))", table="P")
    seconds = _time(lambda: model.add_column(parent, "N", formula))
    assert parent.data["N"].to_list() == [3] * n
    assert seconds < 2


def test_unrelated_calculate_is_computed_once() -> None:
    n = 3000
    model = spl.Model()
    log = model.add_table("Log", pl.DataFrame({"Note": [f"note {i}" for i in range(n)]}))
    model.add_table("Words", pl.DataFrame({"ID": [1, 2], "Word": ["7", "9"]}))
    formula = (
        "VAR W1 = CALCULATE(SELECTEDVALUE(Words[Word]), Words[ID] = 1) "
        "VAR W2 = CALCULATE(SELECTEDVALUE(Words[Word]), Words[ID] = 2) "
        "RETURN CONTAINSSTRING(Log[Note], W1) || CONTAINSSTRING(Log[Note], W2)"
    )
    seconds = _time(lambda: model.add_column(log, "Hit", model.parse_dax(formula, table="Log")))
    assert seconds < 2
    assert log.data["Hit"].sum() == sum(1 for i in range(n) if "7" in str(i) or "9" in str(i))


def test_text_spellings_first_applies_to_tables_and_columns() -> None:
    model = spl.Model(text_spellings="first")
    people = model.add_table(
        "People", pl.DataFrame({"Id": [1, 2, 3, 4], "Name": ["Ann", "ANN ", "bob", "Bob"]})
    )
    assert people.data["Name"].to_list() == ["Ann", "Ann", "bob", "bob"]
    model.add_column(people, "Shout", spl.UPPER(people["Name"]).concat(people["Id"] * 0))
    model.add_column(people, "Pick", spl.IF(people["Id"] < 3, "x", "X"))
    # A calculated column stores the first spelling in row order of text that differs
    # only by case, as loaded data does (checked in Power BI Desktop).
    assert people.data["Pick"].to_list() == ["x", "x", "x", "x"]
    model.refresh()
    assert people.data["Name"].to_list() == ["Ann", "Ann", "bob", "bob"]


def test_calculated_case_variants_keep_the_first_spelling() -> None:
    model = spl.Model()
    t = model.add_table("T", pl.DataFrame({"Id": [1, 2]}))
    model.add_column(t, "Pick", spl.IF(t["Id"] < 2, "x", "X"))
    assert t.data["Pick"].to_list() == ["x", "x"]


def test_calculated_case_variants_are_refused_in_strict_mode() -> None:
    """With text_spellings="refuse", the load order (and so the spelling Power BI
    keeps) isn't trusted, so a calculated column's case variants stay refused."""
    model = spl.Model(text_spellings="refuse")
    t = model.add_table("T", pl.DataFrame({"Id": [1, 2]}))
    pick = model.add_column(t, "Pick", spl.IF(t["Id"] < 2, "x", "X"))
    assert t.data["Pick"].to_list() == ["x", "X"]
    with pytest.raises(spl.NotSupportedError, match="differ only by case"):
        model.evaluate(spl.VALUES(pick))


def test_datatable_calculated_table_keeps_first_spelling() -> None:
    model = spl.Model()
    rows = [[1, "b"], [2, "B"], [3, "a "], [4, "A"], [5, "a"]]
    t = model.add_calculated_table("T", spl.DATATABLE({"Id": "INTEGER", "Code": "STRING"}, rows))
    assert t.data["Code"].to_list() == ["b", "b", "a ", "A", "A"]
    code = model.add_column(t, "Code2", spl.SWITCH(t["Id"], 1, "Zz", 2, "zZ", "zz"))
    assert t.data[code.name].to_list() == ["Zz"] * 5


def test_loaded_text_loses_trailing_spaces() -> None:
    """Power BI trims trailing spaces from loaded text and keeps leading ones."""
    model = spl.Model()
    t = model.add_table("T", pl.DataFrame({"S": ["solo ", " lead", "x  ", None]}))
    assert t.data["S"].to_list() == ["solo", " lead", "x", None]


def test_text_spellings_is_checked() -> None:
    with pytest.raises(ValueError):
        spl.Model(text_spellings="last")
