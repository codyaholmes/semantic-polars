"""A report layer that works with any front end: slicers, visuals, labels and formatting.

This module turns report concepts into DAX queries the way Power BI's report canvas
does, and returns plain Python and Polars results. It doesn't import any UI framework:
``semantic_polars.streamlit`` draws these results with Streamlit, and the same objects
can feed Dash, FastAPI, a notebook or anything else.

    report = Report(model)
    report.select(Product["Category"], ["Bikes"])          # a slicer selection
    report.select_range(Date["Date"], start, end)           # a date range slicer
    card = report.card(total_sales)                         # Card: label, value, text
    visual = report.table([Product["Color"]], [total_sales])  # rows with a total row

Every visual has a data call that returns what the visual shows and leaves the drawing
to you. Each one is filtered by the page's selections, takes its defaults from the
model's display names, descriptions and format strings, and imports no UI framework:

* ``card_data`` returns a :class:`Card`: label, value, text, help and an optional delta.
* ``table_data`` returns a :class:`Visual`: raw and formatted rows, with a total row.
* ``chart_data`` returns a :class:`ChartData`: one row per point, with titles and order.
* ``slicer_data`` returns a :class:`Slicer`: the choices, what is picked, and ``select``
  to write a pick back to the report.

How the queries are built follows Power BI:

* A slicer selection is a filter table on its column, ``TREATAS({values}, <column>)``,
  or ``FILTER(ALL(<column>), <column> >= start && <column> <= end)`` for a range.
* A visual is ``SUMMARIZECOLUMNS(<row columns>, <filters>, <measures>)``. Its total row
  comes from ``ROLLUPADDISSUBTOTAL``, so a total is the measure evaluated over all the
  rows (as in Power BI), not a sum of the rows shown.
* A selection made in one visual (cross-filtering) filters every other visual, but not
  the visual it came from.

Values are formatted with each field's format string, through the same code as DAX
``FORMAT``. Labels use display names, and tooltips use descriptions.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any, cast

import polars as pl

from . import _format
from ._special import ROLLUPADDISSUBTOTAL, SUMMARIZECOLUMNS
from .errors import NotSupportedError
from .expr import TableExpr
from .model import Model
from .objects import Column, Measure

__all__ = [
    "Card",
    "ChartData",
    "Field",
    "Report",
    "Selection",
    "Slicer",
    "Visual",
    "format_value",
]

BLANK_LABEL = "(Blank)"  # what Power BI shows for BLANK in a slicer, an axis or a card

Value = Any
ValueSpec = Measure | tuple[str, Any]  # a measure, or (name, expression)


# --- fields and formatting --------------------------------------------------------------


@dataclass(frozen=True)
class Field:
    """A column or measure as a report shows it.

    ``key`` is the column name in a visual's data (``Product[Color]`` or ``[Total]``),
    ``label`` the display name, and ``tooltip`` the description (or None).
    """

    key: str
    label: str
    tooltip: str | None
    format_string: str | None
    kind: str  # "column" or "measure"
    folder: str | None = None
    numeric: bool = False


def _column_field(column: Column) -> Field:
    return Field(
        key=f"{column.table.name}[{column.name}]",
        label=column.display_name,
        tooltip=column.description,
        format_string=column.format_string,
        kind="column",
        folder=column.display_folder,
        numeric=column.data_type.is_numeric,
    )


def _value_field(spec: ValueSpec) -> tuple[str, Any, Field]:
    if isinstance(spec, Measure):
        f = Field(
            key=f"[{spec.name}]",
            label=spec.display_name,
            tooltip=spec.description,
            format_string=spec.format_string,
            kind="measure",
            folder=spec.display_folder,
            numeric=True,
        )
        return spec.name, spec, f
    name, expression = spec
    return name, expression, Field(f"[{name}]", name, None, None, "measure", numeric=True)


def format_value(value: Value, format_string: str | None, culture: str = "en-US") -> str:
    """A value as a report shows it: with its format string when it has one, else as
    DAX converts it to text. BLANK shows as empty text."""
    if value is None:
        return ""
    if format_string:
        return _format.format_value(value, format_string, culture)
    if culture.lower() != "en-us":
        raise NotSupportedError(f"formatting values for the culture {culture!r} (only en-US)")
    return _format.to_text(value)


# --- selections -------------------------------------------------------------------------


@dataclass(frozen=True)
class Selection:
    """A filter on one column: a list of values, or a range from ``start`` to ``end``
    (either may be None for an open end). ``source`` names the visual it came from, for
    cross-filtering; slicers have no source."""

    column: Column
    values: tuple[Value, ...] | None = None
    start: Value = None
    end: Value = None
    source: str | None = None

    def filter_table(self) -> TableExpr:
        from ._functions import ALL, FILTER, TREATAS

        if self.values is not None:
            return TREATAS(list(self.values), self.column)
        col = self.column
        if self.start is not None and self.end is not None:
            condition = (col >= self.start) & (col <= self.end)
        elif self.start is not None:
            condition = col >= self.start
        else:
            condition = col <= self.end
        return FILTER(ALL(col), condition)


# --- visual results ---------------------------------------------------------------------


@dataclass
class Card:
    """One value, as a card visual shows it, with an optional second value (``delta``)
    such as growth over last year. ``text`` is empty when the value is BLANK."""

    field: Field
    value: Value
    text: str
    delta: Card | None = None

    @property
    def label(self) -> str:
        return self.field.label

    @property
    def tooltip(self) -> str | None:
        return self.field.tooltip

    @property
    def help(self) -> str | None:
        """The same as ``tooltip``, under the name Streamlit uses."""
        return self.field.tooltip

    @property
    def delta_value(self) -> Value:
        return None if self.delta is None else self.delta.value

    @property
    def delta_text(self) -> str | None:
        """The delta as text, or None when there is no delta or it's BLANK."""
        return None if self.delta is None else self.delta.text or None


@dataclass
class Visual:
    """The rows of a table, matrix or chart visual.

    ``data`` holds the raw values, one column per field (named by ``Field.key``), with
    the total row last when there is one. ``text`` holds the same values formatted for
    display, with columns named by label. ``total`` is the index of the total row, or
    None.
    """

    fields: list[Field]
    data: pl.DataFrame
    text: pl.DataFrame
    total: int | None = None
    rows: list[Field] = field(default_factory=list)
    values: list[Field] = field(default_factory=list)

    def body(self) -> pl.DataFrame:
        """The data without the total row."""
        return self.data if self.total is None else self.data.head(self.total)

    def label(self, key: str) -> str:
        """The column of ``text`` that shows the field with this key."""
        for f, name in zip(self.fields, self.text.columns, strict=True):
            if f.key == key:
                return name
        raise KeyError(key)

    def labeled(self) -> pl.DataFrame:
        """The raw values with the column names of ``text``, and decimals as floats, for
        a front end that formats or plots the numbers itself."""
        named = self.data.rename(dict(zip(self.data.columns, self.text.columns, strict=True)))
        return named.with_columns(pl.col(pl.Decimal).cast(pl.Float64))

    def row_values(self, index: int) -> dict[str, Value]:
        """The row columns' values of one data row, by field key."""
        return {f.key: self.data[f.key][index] for f in self.rows}


@dataclass
class ChartData:
    """The points of a chart, one row each, in drawing order.

    ``frame`` has these columns:

    * ``x``: the category's raw value, and ``x_label``: the same as text;
    * ``series``: the series' name (the measure's label when there is no series column);
    * ``value``: the number to plot, as a float, and ``text``: the same, formatted.

    ``x_order`` and ``series_order`` list the labels in the model's sort order, for a
    chart library that would otherwise sort them alphabetically. ``value_formats`` maps
    each series to its DAX format string.
    """

    frame: pl.DataFrame
    x_title: str
    y_title: str
    series_title: str
    x_order: list[str]
    series_order: list[str]
    x_format: str | None
    value_formats: dict[str, str | None]
    visual: Visual

    def x_values(self, labels: Iterable[str]) -> list[Value]:
        """The raw values behind some x labels, to turn a click on the chart into a
        selection: ``report.select(column, data.x_values(clicked), source=name)``."""
        by_label = dict(zip(self.frame["x_label"], self.frame["x"], strict=True))
        return [by_label[label] for label in labels if label in by_label]


@dataclass
class Slicer:
    """A slicer on one column: its choices, what is picked, and how to change that.

    ``members`` are the raw values it offers, in order, with BLANK (None) last.
    ``selection`` is the slicer selection on the column now, or None. ``select``,
    ``select_range`` and ``clear`` write to the report, so every visual evaluated
    afterwards is filtered.
    """

    report: Report
    column: Column
    field: Field
    members: list[Value]
    source: str | None = None

    @property
    def label(self) -> str:
        return self.field.label

    @property
    def help(self) -> str | None:
        return self.field.tooltip

    @cached_property
    def _texts(self) -> dict[Value, str]:
        fmt, culture = self.field.format_string, self.report.model.culture
        plain = {v: _member_text(v) for v in self.members}
        if not fmt:
            return plain
        texts = {
            v: BLANK_LABEL if v is None else format_value(v, fmt, culture) for v in self.members
        }
        # Two members that look the same (days shown as "Jan 2024") can't be told apart.
        return texts if len(set(texts.values())) == len(texts) else plain

    @property
    def labels(self) -> list[str]:
        """Each member as text, in the order of ``members``."""
        return [self._texts[v] for v in self.members]

    def format(self, value: Value) -> str:
        """One member as text (a ``format_func`` for a widget)."""
        return self._texts[value] if value in self._texts else _member_text(value)

    @property
    def selection(self) -> Selection | None:
        for s in self.report.selections:
            if s.column is self.column and s.source == self.source:
                return s
        return None

    @property
    def selected(self) -> list[Value]:
        """The values picked now (empty for no filter, or for a range)."""
        current = self.selection
        return list(current.values or ()) if current is not None else []

    @property
    def bounds(self) -> tuple[Value, Value] | None:
        """The smallest and largest member, for a between slicer (None if all BLANK)."""
        present = [v for v in self.members if v is not None]
        return (min(present), max(present)) if present else None

    def select(self, values: Any) -> None:
        """Filter the report to one value or to a list of them. None or an empty list
        clears the filter. To pick BLANK, pass ``[None]``."""
        if values is not None and not isinstance(values, list | tuple | set | frozenset):
            values = [values]
        self.report.select(self.column, values, source=self.source)

    def select_range(self, start: Value, end: Value) -> None:
        """Filter the report to a range. None leaves an end open."""
        self.report.select_range(self.column, start, end, source=self.source)

    def clear(self) -> None:
        self.report.clear(self.column, source=self.source)


# --- the report -------------------------------------------------------------------------


class Report:
    """The filter state of a report page and the visuals evaluated in it."""

    def __init__(self, model: Model) -> None:
        self.model = model
        self.selections: list[Selection] = []

    # --- filters --------------------------------------------------------------------

    def select(
        self, column: Column, values: Iterable[Value] | None, *, source: str | None = None
    ) -> None:
        """Filter a column to some values, like a slicer or a click on a visual.
        ``None`` (or an empty list, as in a slicer with nothing picked) clears it."""
        self.clear(column, source=source)
        picked = tuple(values) if values is not None else ()
        if picked:
            self.selections.append(Selection(column, picked, source=source))

    def select_range(
        self, column: Column, start: Value, end: Value, *, source: str | None = None
    ) -> None:
        """Filter a column to a range, like a between slicer. ``None`` leaves an end open;
        both None clears the filter. Dates are taken as midnight."""
        self.clear(column, source=source)
        start, end = _as_datetime(start), _as_datetime(end)
        if start is not None or end is not None:
            self.selections.append(Selection(column, None, start, end, source))

    def clear(self, column: Column | None = None, *, source: str | None = None) -> None:
        """Remove the selections on a column (all of them when ``column`` is None) made
        by ``source`` (a visual's name; None means slicers)."""
        self.selections = [
            s
            for s in self.selections
            if not ((column is None or s.column is column) and s.source == source)
        ]

    def filter_tables(self, exclude: str | None = None) -> list[TableExpr]:
        """The filter tables for a visual: every selection except those made by the
        visual named ``exclude``."""
        return [
            s.filter_table() for s in self.selections if s.source is None or s.source != exclude
        ]

    # --- visuals --------------------------------------------------------------------

    def card(self, value: ValueSpec, *, name: str | None = None) -> Card:
        """A card: one measure evaluated under the report's filters. The short form of
        :meth:`card_data`."""
        return self.card_data(value, name=name)

    def card_data(
        self,
        value: ValueSpec,
        *,
        delta: ValueSpec | None = None,
        label: str | None = None,
        help: str | None = None,
        format_string: str | None = None,
        name: str | None = None,
    ) -> Card:
        """What a card shows: one measure evaluated under the report's filters, and
        optionally a second one (``delta``).

        ``label``, ``help`` and ``format_string`` replace the measure's display name,
        description and format string (``help=""`` for no help). ``name`` is the
        visual's name, for cross-filtering.
        """
        key, expression, f = _value_field(value)
        f = replace(
            f,
            label=f.label if label is None else label,
            tooltip=f.tooltip if help is None else help or None,
            format_string=f.format_string if format_string is None else format_string,
        )
        query = SUMMARIZECOLUMNS(*self.filter_tables(name), {key: expression})
        frame = self.model.evaluate(query)
        result = frame[f.key][0] if frame.height else None
        return Card(
            f,
            result,
            format_value(result, f.format_string, self.model.culture),
            None if delta is None else self.card_data(delta, name=name),
        )

    def table_data(
        self,
        rows: Sequence[Column],
        values: Sequence[ValueSpec],
        *,
        totals: bool = True,
        name: str | None = None,
        sort_by: Column | ValueSpec | None = None,
        descending: bool = False,
    ) -> Visual:
        """What a table shows: one row per combination of the row columns that has a
        value, the measures as columns, and a total row at the end.

        Rows are sorted by ``sort_by`` (a row column or a value), else by the row
        columns, using each column's sort-by column as Power BI does.
        """
        if not values:
            raise TypeError("a visual needs at least one value (measure)")
        row_fields = [_column_field(c) for c in rows]
        specs = [_value_field(v) for v in values]
        named = {key: expression for key, expression, _ in specs}
        value_fields = [f for _, _, f in specs]
        filters = self.filter_tables(name)

        flags: list[str] = []
        if rows and totals:
            pairs: list[Any] = []
            for i, c in enumerate(rows):
                flags.append(f"__total{i}")
                pairs += [c, flags[-1]]
            group: list[Any] = [ROLLUPADDISSUBTOTAL(*pairs)]
        else:
            group = list(rows)
        frame = self.model.evaluate(SUMMARIZECOLUMNS(*group, *filters, named))

        total_row: pl.DataFrame | None = None
        if flags:
            is_grand = pl.all_horizontal([pl.col(f"[{f}]") for f in flags])
            is_detail = ~pl.any_horizontal([pl.col(f"[{f}]") for f in flags])
            total_row = frame.filter(is_grand).drop([f"[{f}]" for f in flags])
            frame = frame.filter(is_detail).drop([f"[{f}]" for f in flags])
        keys = [f.key for f in row_fields] + [f.key for f in value_fields]
        frame = self._sorted(frame.select(keys), rows, row_fields, sort_by, descending)
        total: int | None = None
        if total_row is not None:
            total = frame.height
            if total_row.height == 0:
                total_row = pl.DataFrame([pl.Series(k, [None], frame.schema[k]) for k in keys])
            frame = pl.concat([frame, total_row.select(keys).cast(frame.schema)])

        fields = row_fields + value_fields
        text = self._text(frame, fields, total)
        return Visual(fields, frame, text, total, row_fields, value_fields)

    def table(
        self,
        rows: Sequence[Column],
        values: Sequence[ValueSpec],
        *,
        totals: bool = True,
        name: str | None = None,
        sort_by: Column | ValueSpec | None = None,
        descending: bool = False,
    ) -> Visual:
        """The same as :meth:`table_data`."""
        return self.table_data(
            rows, values, totals=totals, name=name, sort_by=sort_by, descending=descending
        )

    def chart_data(
        self,
        x: Column,
        values: ValueSpec | Sequence[ValueSpec],
        *,
        series: Column | None = None,
        name: str | None = None,
        sort_by: Column | ValueSpec | None = None,
        descending: bool = False,
    ) -> ChartData:
        """What a chart shows: one row per point, for one measure, several measures (a
        series each), or one measure split by a ``series`` column (a legend).

        The x axis is sorted by ``sort_by`` (``x`` or one of the values), else by the
        column's sort order. With a series column, sorting by a value uses the value
        of the whole category, as Power BI does.
        """
        # A (name, expression) pair is one value, not a list of two.
        one = isinstance(values, Measure) or (
            isinstance(values, tuple) and len(values) == 2 and isinstance(values[0], str)
        )
        specs: list[Any] = [values] if one else list(cast("Sequence[ValueSpec]", values))
        if series is not None and len(specs) != 1:
            raise TypeError("a chart with a series column takes exactly one value (measure)")
        if series is None:
            visual = self.table_data(
                [x], specs, totals=False, name=name, sort_by=sort_by, descending=descending
            )
            ordered = visual
        else:
            visual = self.table_data([x, series], specs, totals=False, name=name)
            ordered = visual
            if sort_by is not None:
                ordered = self.table_data(
                    [x], specs, totals=False, name=name, sort_by=sort_by, descending=descending
                )

        x_field = visual.rows[0]
        x_raw = visual.data[x_field.key]
        x_text = _axis_labels(visual, 0)
        names = [visual.label(f.key) for f in visual.values]
        frames = []
        for f, value_name in zip(visual.values, names, strict=True):
            frames.append(
                pl.DataFrame(
                    {
                        "x": x_raw,
                        "x_label": x_text,
                        "series": _axis_labels(visual, 1)
                        if series is not None
                        else pl.Series([value_name] * visual.data.height, dtype=pl.String),
                        "value": pl.Series(
                            [None if v is None else float(v) for v in visual.data[f.key]],
                            dtype=pl.Float64,
                        ),
                        "text": visual.text[value_name],
                    }
                )
            )
        frame = pl.concat(frames)
        x_order = _axis_labels(ordered, 0).unique(maintain_order=True).to_list()
        if series is None:
            series_order = names
        else:
            order = {v: i for i, v in enumerate(self.choices(series))}
            pairs = zip(visual.data[visual.rows[1].key], frame["series"], strict=True)
            present = sorted(set(pairs), key=lambda p: order.get(p[0], len(order)))
            series_order = list(dict.fromkeys(label for _, label in present))
        rank = {label: i for i, label in enumerate(x_order)}
        frame = frame.sort(
            pl.col("series").replace_strict(
                {s: i for i, s in enumerate(series_order)}, default=None
            ),
            pl.col("x_label").replace_strict(rank, default=None),
            maintain_order=True,
        )
        first = visual.values[0]
        return ChartData(
            frame=frame,
            x_title=x_field.label,
            y_title=first.label if len(specs) == 1 else "",
            series_title=visual.rows[1].label if series is not None else "",
            x_order=x_order,
            series_order=series_order,
            x_format=x_field.format_string,
            value_formats=dict.fromkeys(series_order, first.format_string)
            if series is not None
            else {n: f.format_string for n, f in zip(names, visual.values, strict=True)},
            visual=visual,
        )

    def slicer_data(
        self,
        column: Column,
        *,
        label: str | None = None,
        help: str | None = None,
        source: str | None = None,
    ) -> Slicer:
        """What a slicer shows, and a way to write a pick back to the report.

        ``label`` and ``help`` replace the column's display name and description
        (``help=""`` for no help). ``source`` names the visual the pick comes from, when
        it should filter the other visuals but not that one.
        """
        f = _column_field(column)
        f = replace(
            f,
            label=f.label if label is None else label,
            tooltip=f.tooltip if help is None else help or None,
        )
        return Slicer(self, column, f, self.choices(column), source)

    def choices(self, column: Column) -> list[Value]:
        """The values a slicer on this column offers: all its values (BLANK last), in
        the order of its sort-by column."""
        values = self.model.table(column.table.name).data[column.name].unique().to_list()
        order = _sort_keys(column)
        present = [v for v in values if v is not None]
        present.sort(key=lambda v: order.get(v, v) if order else v)
        return present + ([None] if None in values else [])

    def fields(self) -> list[Field]:
        """The fields a field picker offers: visible columns and measures, by table,
        with their display folders."""
        out: list[Field] = []
        for table in self.model.tables:
            if table.is_hidden:
                continue
            out += [_column_field(c) for c in table.columns if not c.is_hidden]
        out += [_value_field(m)[2] for m in self.model.measures if not m.is_hidden]
        return out

    # --- helpers --------------------------------------------------------------------

    def _sorted(
        self,
        frame: pl.DataFrame,
        rows: Sequence[Column],
        row_fields: list[Field],
        sort_by: Column | ValueSpec | None,
        descending: bool,
    ) -> pl.DataFrame:
        if frame.height == 0:
            return frame
        if sort_by is None:
            by = list(zip(rows, row_fields, strict=True))
        elif isinstance(sort_by, Column):
            by = [(c, f) for c, f in zip(rows, row_fields, strict=True) if c is sort_by]
            if not by:
                raise ValueError(f"{sort_by.ref} isn't one of the visual's row columns")
        else:
            key = _value_field(sort_by)[2].key
            return frame.sort(key, descending=descending, nulls_last=True)
        exprs = []
        for column, f in by:
            order = _sort_keys(column)
            if order:
                exprs.append(pl.col(f.key).replace_strict(order, default=None))
            else:
                exprs.append(pl.col(f.key))
        return frame.sort(exprs, descending=descending, nulls_last=True)

    def _text(self, frame: pl.DataFrame, fields: list[Field], total: int | None) -> pl.DataFrame:
        culture = self.model.culture
        columns: dict[str, list[str]] = {}
        for i, f in enumerate(fields):
            texts = [format_value(v, f.format_string, culture) for v in frame[f.key].to_list()]
            if total is not None and i == 0 and not texts[total]:
                texts[total] = "Total"
            columns[_unique(f.label, columns)] = texts
        return pl.DataFrame(columns, schema=dict.fromkeys(columns, pl.String))


def _member_text(value: Value) -> str:
    if value is None:
        return BLANK_LABEL
    if isinstance(value, dt.datetime) and value.time() == dt.time():
        return f"{value.month}/{value.day}/{value.year}"
    return str(value)


def _axis_labels(visual: Visual, index: int) -> pl.Series:
    """One row column as text, with BLANK shown the way Power BI shows it on an axis."""
    raw = visual.data[visual.rows[index].key]
    texts = visual.text[visual.text.columns[index]]
    return pl.Series(
        [BLANK_LABEL if v is None else t for v, t in zip(raw, texts, strict=True)],
        dtype=pl.String,
    )


def _unique(label: str, taken: Mapping[str, Any]) -> str:
    name, n = label, 2
    while name in taken:
        name, n = f"{label} ({n})", n + 1
    return name


def _sort_keys(column: Column) -> dict[Value, Value]:
    """Each value of a column mapped to its sort-by column's value (empty when the
    column has no sort-by column)."""
    by = column.sort_by_column
    if by is None:
        return {}
    pairs = column.table.data.select(column.name, by.name).unique(subset=column.name)
    return dict(zip(pairs[column.name].to_list(), pairs[by.name].to_list(), strict=True))


def _as_datetime(value: Value) -> Value:
    if isinstance(value, dt.date) and not isinstance(value, dt.datetime):
        return dt.datetime(value.year, value.month, value.day)
    return value
