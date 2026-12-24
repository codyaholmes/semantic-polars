"""Streamlit widgets for a semantic-polars model: slicers, cards, tables and charts.

This is an optional add-on (``pip install semantic-polars[streamlit]``). The engine and
the framework-neutral :mod:`semantic_polars.report` layer don't import Streamlit, so the
same model works in any other front end.

    import semantic_polars.streamlit as pst

    @pst.cached_model
    def load():
        ...  # build and return the Model once; reruns reuse it

    report = pst.report(load())
    pst.multiselect(report, Customer["Region"])
    pst.date_range(report, Date["Date"])
    pst.card(report, total_sales)
    pst.bar_chart(report, Date["Month"], total_sales, key="by_month")  # click to filter
    pst.table(report, [Product["Category"]], [total_sales, margin], key="by_category")

Every visual passes extra keyword arguments on to the Streamlit call that draws it, and
what you pass wins over the default:

    pst.card(report, total_sales, border=True, help="Before returns.")

To draw a visual yourself, take its data from the report (``report.card_data``,
``table_data``, ``chart_data``, ``slicer_data``) and call Streamlit directly.
:func:`metric_kwargs` and :func:`column_config` turn that data into Streamlit arguments,
and :func:`cross_filter` lets your own visual filter the others.

Labels use display names, help tooltips use descriptions, and values use format
strings. Clicking a bar or a table row filters the other visuals on the page, like
Power BI's cross-filtering; click it again (or clear the selection) to undo.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Mapping, Sequence
from functools import wraps
from typing import Any, TypeVar

try:
    import streamlit as st
except ImportError as e:  # pragma: no cover - depends on the environment
    raise ImportError(
        "semantic_polars.streamlit needs Streamlit: pip install 'semantic-polars[streamlit]'"
    ) from e

from .model import Model
from .objects import Column
from .report import BLANK_LABEL, Card, ChartData, Report, ValueSpec, Visual

__all__ = [
    "bar_chart",
    "cached_model",
    "card",
    "column_config",
    "cross_filter",
    "date_range",
    "dropdown",
    "line_chart",
    "metric_kwargs",
    "multiselect",
    "report",
    "table",
]

F = TypeVar("F", bound=Callable[..., Model])

_STATE = "_spl_cross_filters"  # session state: {visual key: (table, column, values)}


def cached_model(builder: F) -> F:
    """Decorate the function that builds the model, so it runs once per server and
    every rerun and session shares the result (``st.cache_resource``)."""
    cached = st.cache_resource(show_spinner="Loading the model...")(builder)

    @wraps(builder)
    def wrapper(*args: Any, **kwargs: Any) -> Model:
        return cached(*args, **kwargs)

    return wrapper  # type: ignore[return-value]


def report(model: Model) -> Report:
    """A :class:`Report` for this run, with the cross-filter selections made by
    clicking visuals on earlier runs already applied."""
    rep = Report(model)
    for key, (table, column, values) in st.session_state.get(_STATE, {}).items():
        rep.select(model.table(table)[column], values, source=key)
    return rep


def cross_filter(key: str, column: Column, values: Sequence[Any] | None) -> None:
    """Record that the visual named ``key`` picked some values of a column, so
    :func:`report` filters the other visuals by them on the next run. None or an empty
    list clears it.

    For visuals you draw yourself: call it from the widget's ``on_select`` or
    ``on_change`` callback, and pass ``name=key`` to the visual's ``report.*_data`` call
    so it doesn't filter itself.
    """
    _remember(key, column, None if values is None else list(values))


# --- slicers ----------------------------------------------------------------------------


def multiselect(
    rep: Report,
    column: Column,
    *,
    key: str | None = None,
    sidebar: bool = False,
    **st_kwargs: Any,
) -> list[Any]:
    """A list slicer: pick any number of values. Nothing picked means no filter.
    ``st_kwargs`` go to ``st.multiselect``."""
    slicer = rep.slicer_data(column)
    options: dict[str, Any] = {
        "label": slicer.label,
        "options": slicer.members,
        "help": slicer.help,
        "key": key or _slicer_key(column),
        "format_func": slicer.format,
    }
    where = st.sidebar if sidebar else st
    picked: list[Any] = where.multiselect(**(options | st_kwargs))
    slicer.select(picked)
    return picked


def dropdown(
    rep: Report,
    column: Column,
    *,
    key: str | None = None,
    sidebar: bool = False,
    all_label: str = "All",
    default: Any = None,
    **st_kwargs: Any,
) -> Any:
    """A dropdown slicer: one value, or ``all_label`` for no filter. ``default`` is the
    value picked when the page first opens (None for all). ``st_kwargs`` go to
    ``st.selectbox``; ``options`` and ``format_func`` deal in the column's values."""
    slicer = rep.slicer_data(column)
    choices = list(st_kwargs.pop("options", slicer.members))
    text = st_kwargs.pop("format_func", slicer.format)
    options: dict[str, Any] = {
        "label": slicer.label,
        "options": range(len(choices) + 1),  # 0 is "All"; indices survive Streamlit's state
        "index": choices.index(default) + 1 if default in choices and default is not None else 0,
        "help": slicer.help,
        "key": key or _slicer_key(column),
        "format_func": lambda i: all_label if i == 0 else text(choices[i - 1]),
    }
    where = st.sidebar if sidebar else st
    index = where.selectbox(**(options | st_kwargs))
    picked = None if not index else choices[index - 1]
    slicer.select(None if not index else [picked])
    return picked


def date_range(
    rep: Report,
    column: Column,
    *,
    key: str | None = None,
    sidebar: bool = False,
    **st_kwargs: Any,
) -> tuple[dt.date, dt.date] | None:
    """A between slicer on a date column, from its first to its last date. ``st_kwargs``
    go to ``st.date_input``; with a single date as ``value`` it picks one day."""
    slicer = rep.slicer_data(column)
    if slicer.bounds is None:
        return None
    first, last = (_as_date(v) for v in slicer.bounds)
    options: dict[str, Any] = {
        "label": slicer.label,
        "value": (first, last),
        "min_value": first,
        "max_value": last,
        "help": slicer.help,
        "key": key or _slicer_key(column),
    }
    where = st.sidebar if sidebar else st
    picked = where.date_input(**(options | st_kwargs))
    if isinstance(picked, dt.date):
        picked = (picked, picked)
    if not isinstance(picked, tuple) or len(picked) != 2:
        return None  # nothing picked, or the user is still picking the end date
    start, end = picked
    if (start, end) == (first, last):
        slicer.clear()
    else:
        slicer.select_range(start, end)
    return start, end


# --- visuals ----------------------------------------------------------------------------


def metric_kwargs(data: Card) -> dict[str, Any]:
    """The arguments of ``st.metric`` that show a card, to change or add to:
    ``st.metric(**pst.metric_kwargs(data) | {"border": True})``."""
    return {
        "label": data.label,
        "value": data.text or BLANK_LABEL,
        "delta": data.delta_text,
        "help": data.help,
    }


def card(
    rep: Report,
    value: ValueSpec,
    *,
    delta: ValueSpec | str | float | None = None,
    format_string: str | None = None,
    **st_kwargs: Any,
) -> Card:
    """A card (``st.metric``): the measure's label, formatted value and description.

    ``delta`` adds a second measure, such as growth over last year, below it. Text or a
    number is shown as it is. ``format_string`` replaces the measure's DAX format
    string. ``st_kwargs`` go to ``st.metric``: ``border=True``, ``label="Revenue"``,
    ``help="..."`` (or ``help=None`` for no help), ``delta_color="inverse"``...
    """
    if delta is None or isinstance(delta, str | int | float):
        data = rep.card_data(value, format_string=format_string)
        options: dict[str, Any] = metric_kwargs(data) | {"delta": delta}
    else:
        data = rep.card_data(value, delta=delta, format_string=format_string)
        options = metric_kwargs(data)
    st.metric(**(options | st_kwargs))
    return data


def column_config(visual: Visual, overrides: Mapping[Any, Any] | None = None) -> dict[Any, Any]:
    """The ``column_config`` of ``st.dataframe`` for a table's data, with each field's
    label and its description as help. It fits both ``visual.text`` and
    ``visual.labeled()``.

    ``overrides`` is a ``column_config`` of your own, keyed by label (or position). A
    config such as ``st.column_config.TextColumn(width="large")`` keeps the default
    label and help unless it sets them. A string is a new label, and None hides the
    column.
    """
    names = visual.text.columns
    config: dict[Any, Any] = {
        name: st.column_config.Column(f.label, help=f.tooltip)
        for f, name in zip(visual.fields, names, strict=True)
    }
    for name, given in (overrides or {}).items():
        if isinstance(name, int) and 0 <= name < len(names):
            name = names[name]
        if isinstance(given, str):
            given = {"label": given}
        if isinstance(given, Mapping):
            given = {**config.get(name, {}), **{k: v for k, v in given.items() if v is not None}}
        config[name] = given
    return config


def table(
    rep: Report,
    rows: Sequence[Column],
    values: Sequence[ValueSpec],
    *,
    key: str | None = None,
    totals: bool = True,
    sort_by: Column | ValueSpec | None = None,
    descending: bool = False,
    height: int | str | None = None,
    **st_kwargs: Any,
) -> Visual:
    """A table visual with a total row. With a ``key``, clicking a row filters the
    other visuals to that row's values.

    ``st_kwargs`` go to ``st.dataframe``. A ``column_config`` is merged with the default
    one (see :func:`column_config`), and an ``on_select`` callback runs after the
    cross-filtering (``on_select="ignore"`` turns clicking off).
    """
    visual = rep.table_data(
        rows, values, totals=totals, name=key, sort_by=sort_by, descending=descending
    )
    options: dict[str, Any] = {
        "column_config": column_config(visual, st_kwargs.pop("column_config", None)),
        "hide_index": True,
        "width": "stretch",
        "height": height or min(35 * (visual.text.height + 1) + 3, 800),
    }
    if key is not None:
        options["key"] = key
        if rows:
            options["selection_mode"] = "single-row"
            click = _on_table_select(key, visual, rows[0])
            options["on_select"] = _on_select(key, click, st_kwargs)
    st.dataframe(visual.text, **(options | st_kwargs))
    return visual


def bar_chart(
    rep: Report,
    category: Column,
    value: ValueSpec,
    *,
    key: str | None = None,
    horizontal: bool = False,
    sort_by: Column | ValueSpec | None = None,
    descending: bool = False,
    height: int = 300,
    customize: Callable[[Any], Any] | None = None,
    **st_kwargs: Any,
) -> Visual:
    """A bar chart of one measure by one column. With a ``key``, clicking a bar filters
    the other visuals to it.

    ``customize`` is a function that takes the Altair chart and returns the one to draw,
    for colors, titles and axes: ``lambda c: c.mark_bar(color="teal")``. ``st_kwargs``
    go to ``st.altair_chart``; an ``on_select`` callback runs after the cross-filtering
    (``on_select="ignore"`` turns clicking off).
    """
    data = rep.chart_data(category, value, name=key, sort_by=sort_by, descending=descending)
    return _chart(data, category, "bar", key, horizontal, height, customize, st_kwargs)


def line_chart(
    rep: Report,
    category: Column,
    value: ValueSpec,
    *,
    key: str | None = None,
    height: int = 300,
    customize: Callable[[Any], Any] | None = None,
    **st_kwargs: Any,
) -> Visual:
    """A line chart of one measure by one column, in the column's sort order.
    ``customize`` and ``st_kwargs`` work as in :func:`bar_chart`."""
    data = rep.chart_data(category, value, name=key)
    return _chart(data, category, "line", key, False, height, customize, st_kwargs)


# --- helpers ----------------------------------------------------------------------------


def _slicer_key(column: Column) -> str:
    return f"spl_slicer_{column.table.name}_{column.name}"


def _as_date(value: Any) -> dt.date:
    return value.date() if isinstance(value, dt.datetime) else value


def _remember(key: str, column: Column | None, values: list[Any] | None) -> None:
    state = st.session_state.setdefault(_STATE, {})
    if column is None or not values:
        state.pop(key, None)
    else:
        state[key] = (column.table.name, column.name, values)


def _on_select(key: str, click: Callable[[], None], st_kwargs: dict[str, Any]) -> Any:
    """The ``on_select`` for a visual that cross-filters, combined with (and taken out
    of) the one the app passed."""
    given = st_kwargs.pop("on_select", "rerun")
    if given == "ignore":
        _remember(key, None, None)
        return given
    if not callable(given):
        return click

    def both() -> None:
        click()
        given()

    return both


def _on_table_select(key: str, visual: Visual, column: Column) -> Callable[[], None]:
    """Clicking a row filters the other visuals on the row's first column, the way a
    click on a table row in Power BI does."""
    field = visual.rows[0]

    def callback() -> None:
        event = st.session_state.get(key)
        picked = list(getattr(getattr(event, "selection", None), "rows", []) or [])
        values = [visual.data[field.key][row] for row in picked if row != visual.total]
        _remember(key, column, list(dict.fromkeys(values)))

    return callback


def _chart(
    data: ChartData,
    category: Column,
    mark: str,
    key: str | None,
    horizontal: bool,
    height: int,
    customize: Callable[[Any], Any] | None,
    st_kwargs: dict[str, Any],
) -> Visual:
    import altair as alt

    points = data.frame.select(category="x_label", value="value", text="text").to_dicts()
    cat_enc = alt.X if not horizontal else alt.Y
    val_enc = alt.Y if not horizontal else alt.X
    encodings: dict[str, Any] = {
        "x" if not horizontal else "y": cat_enc(
            "category:N",
            sort=data.x_order,
            title=data.x_title,
            axis=alt.Axis(labelAngle=0 if horizontal else -45),
        ),
        "y" if not horizontal else "x": val_enc("value:Q", title=data.y_title),
        "tooltip": [
            alt.Tooltip("category:N", title=data.x_title),
            alt.Tooltip("text:N", title=data.y_title),
        ],
    }
    source = alt.Data(values=points)  # type: ignore[no-untyped-call]
    base = alt.Chart(source).properties(height=height)
    options: dict[str, Any] = {"width": "stretch"}
    if key is not None:
        options["key"] = key
    chart: Any = base.mark_bar() if mark == "bar" else base.mark_line(point=True)
    if key is not None and mark == "bar":

        def click() -> None:
            event = st.session_state.get(key)
            picks = (getattr(event, "selection", None) or {}).get("pick", []) or []
            _remember(key, category, data.x_values(p.get("category") for p in picks))

        options["on_select"] = _on_select(key, click, st_kwargs)
        if options["on_select"] != "ignore":
            picked = alt.selection_point(name="pick", fields=["category"])
            encodings["opacity"] = alt.condition(picked, alt.value(1.0), alt.value(0.35))
            chart = chart.add_params(picked)
    chart = chart.encode(**encodings)
    if customize is not None:
        chart = customize(chart)
    st.altair_chart(chart, **(options | st_kwargs))
    return data.visual
