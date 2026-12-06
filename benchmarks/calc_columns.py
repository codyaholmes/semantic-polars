"""Time calculated columns at model load on made-up order data.

Each column below is a shape that is slow when evaluated row by row: RELATEDTABLE per
row, CALCULATE over a lookup table the home table can't filter, and a per-row
SUMMARIZECOLUMNS inside CALCULATETABLE. Run:

    python benchmarks/calc_columns.py --customers 3000
"""

from __future__ import annotations

import argparse
import datetime as dt
import random
import time

import polars as pl

import semantic_polars as spl


def build(customers: int, seed: int = 7) -> tuple[spl.Model, dict[str, str]]:
    rng = random.Random(seed)
    model = spl.Model()
    keys = list(range(1, customers + 1))
    first = ["Ana", "Ben", "Cleo", "Dev", "Eli", "Fay", "Gus", "Hal"]
    last = ["Ng", "Ortiz", "Park", "Quinn", "Reyes", "Shah"]
    model.add_table(
        "Customers",
        pl.DataFrame(
            {
                "CustomerKey": keys,
                "FirstName": [rng.choice(first) for _ in keys],
                "LastName": [rng.choice(last) for _ in keys],
            }
        ),
    )
    staff = list(range(1, 41))
    model.add_table(
        "Staff",
        pl.DataFrame(
            {
                "StaffKey": staff,
                "FirstName": [rng.choice(first) for _ in staff],
                "LastName": [rng.choice(last) for _ in staff],
            }
        ),
    )
    plans = [f"Plan {i}" for i in range(60)] + ["No Plan"]
    model.add_table("Plans", pl.DataFrame({"PlanKey": range(len(plans)), "Plan": plans}))
    orders = customers * 3
    start = dt.date(2023, 1, 1)
    model.add_table(
        "Orders",
        pl.DataFrame(
            {
                "OrderKey": range(1, orders + 1),
                "CustomerKey": [rng.choice(keys) for _ in range(orders)],
                "OrderDate": [start + dt.timedelta(days=rng.randrange(700)) for _ in range(orders)],
                "StaffKey": [rng.choice(staff + staff[:5]) for _ in range(orders)],
            }
        ),
    )
    lines = orders * 2
    model.add_table(
        "OrderLines",
        pl.DataFrame(
            {
                "OrderKey": [rng.randrange(1, orders + 1) for _ in range(lines)],
                "PlanKey": [rng.randrange(len(plans)) for _ in range(lines)],
                "LineType": [rng.choice(["SERVICE", "PRODUCT", "NO PLAN"]) for _ in range(lines)],
            }
        ),
    )
    shipments = customers
    model.add_table(
        "Shipments",
        pl.DataFrame(
            {
                "ShipmentKey": range(1, shipments + 1),
                "CustomerKey": [rng.choice(keys) for _ in range(shipments)],
            }
        ),
    )
    words = ["called", "texted", "emailed", "left vm", "picked up", "notified"]
    notes = shipments * 3
    model.add_table(
        "Shipment Notes",
        pl.DataFrame(
            {
                "ShipmentKey": [rng.randrange(1, shipments + 1) for _ in range(notes)],
                "Note": [
                    f"customer {rng.choice([*words, 'n/a', 'ordered', 'shipped'])} today"
                    for _ in range(notes)
                ],
            }
        ),
    )
    model.add_table(
        "Keywords",
        pl.DataFrame({"ID": range(1, len(words) + 1), "Keyword": words}),
    )
    t = {x.name: x for x in model.tables}
    model.add_relationship(t["Orders"]["CustomerKey"], t["Customers"]["CustomerKey"])
    model.add_relationship(t["Orders"]["StaffKey"], t["Staff"]["StaffKey"])
    model.add_relationship(t["OrderLines"]["OrderKey"], t["Orders"]["OrderKey"])
    model.add_relationship(t["OrderLines"]["PlanKey"], t["Plans"]["PlanKey"])
    model.add_relationship(t["Shipments"]["CustomerKey"], t["Customers"]["CustomerKey"])
    model.add_relationship(t["Shipment Notes"]["ShipmentKey"], t["Shipments"]["ShipmentKey"])

    keywords = "\n".join(
        f"VAR K{i} = CALCULATE(SELECTEDVALUE(Keywords[Keyword]), Keywords[ID] = {i})"
        for i in range(1, 11)
    )
    flag = " ||\n".join(
        f"(CONTAINSSTRING('Shipment Notes'[Note], K{i}) && NOT ISBLANK(K{i}))" for i in range(1, 11)
    )
    columns = {
        "OrderLines[_Plan]": "RELATED(Plans[Plan])",
        "Customers[_Full Name]": 'Customers[FirstName] & " " & Customers[LastName]',
        "Staff[_Full Name]": (
            'VAR FullName = Staff[FirstName] & " " & Staff[LastName] '
            'RETURN IF(NOT COUNTROWS(RELATEDTABLE(Orders)), "Unknown", FullName)'
        ),
        "Orders[_Plans]": """
            VAR SummaryTable = CALCULATETABLE(
                SUMMARIZE(RELATEDTABLE(OrderLines), OrderLines[_Plan]),
                NOT ISBLANK(OrderLines[_Plan]))
            RETURN CONCATENATEX(SummaryTable, OrderLines[_Plan], " | ",
                                OrderLines[_Plan], ASC)""",
        "Customers[_Order Count]": "COUNTROWS(RELATEDTABLE(Orders))",
        "Shipment Notes[_Notified Flag]": f"{keywords}\nVAR Result = {flag}\nRETURN Result",
        "Customers[_Latest Plan]": """
            VAR NoPlanTypes = { "NO PLAN" }
            VAR LatestPlansByCustomer =
                CALCULATETABLE(
                    SUMMARIZECOLUMNS(
                        Customers[CustomerKey],
                        Orders[OrderKey],
                        "@MaxDate", MAX(Orders[OrderDate]),
                        "@MaxPlan",
                            CALCULATE(MAX(OrderLines[_Plan]),
                                      NOT OrderLines[LineType] IN NoPlanTypes)),
                    NOT ISBLANK(Customers[CustomerKey]))
            RETURN MAXX(FILTER(LatestPlansByCustomer, NOT ISBLANK([@MaxPlan])),
                        [@MaxPlan])""",
    }
    return model, columns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--customers", type=int, default=3000)
    parser.add_argument("--only", default=None)
    args = parser.parse_args()
    model, columns = build(args.customers)
    for label, formula in columns.items():
        if args.only and args.only not in label and label != "OrderLines[_Plan]":
            continue
        table, name = label[:-1].split("[")
        began = time.perf_counter()
        model.add_column(table, name, model.parse_dax(formula, table=table))
        print(f"{label:34} {time.perf_counter() - began:8.2f} s")


if __name__ == "__main__":
    main()
