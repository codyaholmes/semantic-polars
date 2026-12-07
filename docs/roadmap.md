# Roadmap

Planned changes that aren't built yet. Each entry says what it is, why, and the design
decisions to settle before building it. For features left out on purpose, see
[What semantic-polars leaves out](scope.md).

## Dot notation for tables and measures

**Status:** planned, not started.

### What

Let tables and measures be reached with dot notation, **in addition to** the
bracket and name lookups that exist today. Nothing that works now changes.

| Object | Today (stays) | Added |
|---|---|---|
| Table | `model.table("Sales")` | `model.t.Sales` |
| Column | `Sales["Amount"]` | `Sales.Amount` (already works) |
| Measure | `model["Margin %"]` | `model.m.margin_pct` |

The accessor names `t` and `m` are a proposal. `model.tables_` or similar would also work.

### Why

- It reads more naturally in app code: `pst.card(report, model.m.sales_amount)`.
- Tab completion in a shell, notebook or editor lists the tables and measures, which
  makes exploring a model much easier.
- Columns already work this way (`Table.__getattr__`), so tables and measures are the
  odd ones out.

### Design decisions

1. **Keep `model.tables` and `model.measures` as lists.** Code iterates and indexes
   them (`Report.fields()`, `Model.describe()`, user code), so the dot access goes on
   separate accessor objects, not on those properties.
2. **Turn names into valid identifiers.** Measure names often have spaces and symbols
   (`Sales YoY %`), and those can't be Python attribute names. A proposed rule:
   replace `%` with `pct`, replace every run of other non-identifier characters with
   `_`, trim `_` from the ends, then lowercase:

   | Name | Attribute |
   |---|---|
   | `Sales Amount` | `sales_amount` |
   | `Margin %` | `margin_pct` |
   | `Sales YoY %` | `sales_yoy_pct` |

   Decide whether tables use the same rule (`model.t.sales`) or keep their names as
   written when they're already valid identifiers (`model.t.Sales`), with the rule
   applied only when they aren't (`'Order Lines'` becomes `model.t.order_lines`).
   Columns should then follow the same choice.
3. **Ignore case, as lookups do now.** `model.table()` and `model[...]` ignore case like
   DAX, so the accessors should accept `model.m.Margin_Pct` too.
4. **Handle collisions.** Two names can produce the same identifier (`Margin %` and
   `Margin_pct`), or a name can produce a Python keyword or a leading digit (`2024 Sales`
   becomes `_2024_sales`?). Raising an error when the model is built would surface the
   problem early, but it would also block valid Power BI models. Raising only on the
   ambiguous lookup, with a message naming both measures, seems better.
5. **Support autocompletion.** Implement `__dir__` on the accessors so shells and editors
   list the identifiers.
6. **Stay current.** Measures and tables added after the accessor is first used (for
   example `model.add_measure` in a script) must show up. Compute the mapping on
   lookup or invalidate it when the model changes, rather than caching it once.
7. **Names that clash with accessor methods.** If the accessor objects have methods of
   their own (such as `names()`), a measure whose identifier matches one would be
   hidden. Keep the accessors free of public methods, or document the clash.

### Out of scope

- No change to DAX evaluation, so no golden case in `tests/golden/cases` is needed. It
  does need unit tests: lookups, case-insensitivity, the identifier rule, collisions,
  `__dir__`, and objects added after first use.
- Hierarchies (`Table.hierarchy(name)`) could get the same treatment later.
