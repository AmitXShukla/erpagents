"""A knowledge graph of Pinecrest's ERP.

Tables are good at "how much". A graph is good at "how is this connected":
which customers wait for a supplier's goods, which accounts a payment
touched, what lies between a purchase order and a payment.

We build the graph with networkx in memory. Every node has an id like
"supplier:SUP-0002" and a kind; every edge has a relation. The same graph
can be loaded into Neo4j with the Cypher statements from `to_cypher()`.
Postgres stays the system of record; the graph is a read-only copy.
"""

from __future__ import annotations

import networkx as nx

from .company import CATEGORY_SUPPLIER, PinecrestERP
from .tools import Tool, tool


def node_id(kind: str, key: str) -> str:
    return f"{kind}:{key}"


def build_graph(erp: PinecrestERP, web_orders: bool = False) -> nx.MultiDiGraph:
    """Nodes: suppliers, products, purchase orders, receipts, vouchers, supplier payments,
    accounts, wholesale customers and their orders, and (optional) web orders.
    Backordered web orders are always included."""
    g = nx.MultiDiGraph()
    o2c, p2p, gl = erp.o2c, erp.p2p, erp.gl

    def add(kind, key, **attrs):
        n = node_id(kind, key)
        g.add_node(n, kind=kind, key=key, **attrs)
        return n

    for a in gl.chart.values():
        add("account", a.number, name=a.name, type=a.type.value)
    for s in p2p.suppliers.values():
        add("supplier", s.supplier_id, name=s.name, category=s.category, terms_days=s.payment_terms_days)
    for p in o2c.products.values():
        prod = add("product", p.sku, name=p.name, category=p.category)
        g.add_edge(node_id("supplier", CATEGORY_SUPPLIER[p.category]), prod, relation="SUPPLIES")
    for po in p2p.pos.values():
        n = add("po", po.po_id, date=po.po_date.isoformat(), status=po.status, total=float(po.total))
        g.add_edge(n, node_id("supplier", po.supplier.supplier_id), relation="ORDERED_FROM")
        for l in po.lines:
            g.add_edge(n, node_id("product", l.item_id), relation="ORDERS", qty=float(l.qty),
                       qty_received=float(l.qty_received), location=l.location)
    for r in p2p.receipts.values():
        n = add("receipt", r.receipt_id, date=r.receipt_date.isoformat())
        g.add_edge(n, node_id("po", r.po.po_id), relation="RECEIVES")
    entries = {e.entry_id: e for e in gl.entries}
    for v in p2p.invoices.values():
        n = add("voucher", v.voucher_id, invoice_no=v.invoice_no, date=v.invoice_date.isoformat(),
                total=float(v.total), status=v.status)
        g.add_edge(n, node_id("supplier", v.supplier.supplier_id), relation="BILLED_BY")
        if v.po is not None:
            g.add_edge(n, node_id("po", v.po.po_id), relation="BILLS")
        e = entries.get(v.entry_id)
        for acct in sorted({l.account for l in e.lines}) if e else []:
            g.add_edge(n, node_id("account", acct), relation="POSTS_TO")
    for pay in p2p.payments.values():
        n = add("payment", pay.payment_id, date=pay.payment_date.isoformat(), amount=float(pay.amount))
        g.add_edge(n, node_id("voucher", pay.invoice.voucher_id), relation="PAYS")
        e = entries.get(pay.entry_id)
        for acct in sorted({l.account for l in e.lines}) if e else []:
            g.add_edge(n, node_id("account", acct), relation="POSTS_TO")
    for c in o2c.customers.values():
        if c.channel == "wholesale":
            add("customer", c.customer_id, name=c.name, status=c.status, credit_limit=float(c.credit_limit))
    for o in o2c.orders.values():
        waiting = [l for l in o.lines if l.qty_backordered > 0]
        if o.channel != "wholesale" and not waiting and not web_orders:
            continue
        cust = node_id("customer", o.customer.customer_id)
        if cust not in g:
            add("customer", o.customer.customer_id, name=o.customer.name, status=o.customer.status)
        n = add("order", o.order_id, date=o.order_date.isoformat(), status=o.status, channel=o.channel)
        g.add_edge(cust, n, relation="PLACED")
        for l in o.lines:
            g.add_edge(n, node_id("product", l.sku), relation="WAITS_FOR" if l.qty_backordered else "CONTAINS",
                       qty=l.qty, qty_backordered=l.qty_backordered)
    return g


def neighbors(g: nx.MultiDiGraph, node: str, relation: str | None = None) -> list[dict]:
    """Every node one step away, in either direction, with the relation."""
    out = []
    for _, other, d in g.out_edges(node, data=True):
        if relation is None or d["relation"] == relation:
            out.append({"node": other, "kind": g.nodes[other]["kind"], "relation": d["relation"], "direction": "out"})
    for other, _, d in g.in_edges(node, data=True):
        if relation is None or d["relation"] == relation:
            out.append({"node": other, "kind": g.nodes[other]["kind"], "relation": d["relation"], "direction": "in"})
    return out


def to_cypher(g: nx.MultiDiGraph, limit: int | None = None) -> list[str]:
    """Cypher statements that create the same graph in Neo4j (MERGE, so running twice is safe)."""
    def props(d):
        items = []
        for k, v in d.items():
            if k == "kind":
                continue
            items.append(f"{k}: {v!r}" if not isinstance(v, str) else f"{k}: '{v.replace(chr(39), '')}'")
        return "{" + ", ".join(items) + "}"

    stmts = []
    for n, d in g.nodes(data=True):
        stmts.append(f"MERGE (:{d['kind'].capitalize()} {props(d)})")
    for a, b, d in g.edges(data=True):
        ka, kb = g.nodes[a], g.nodes[b]
        extra = {k: v for k, v in d.items() if k != "relation"}
        stmts.append(f"MATCH (a:{ka['kind'].capitalize()} {{key: '{ka['key']}'}}), "
                     f"(b:{kb['kind'].capitalize()} {{key: '{kb['key']}'}}) "
                     f"MERGE (a)-[:{d['relation']} {props(extra)}]->(b)")
    return stmts[:limit] if limit else stmts


def graph_tools(g: nx.MultiDiGraph) -> list[Tool]:

    def resolve(text: str) -> str:
        if text in g:
            return text
        hits = [n for n, d in g.nodes(data=True) if d["key"] == text
                or text.lower() in str(d.get("name", "")).lower()]
        if not hits:
            raise ValueError(f"Nothing in the graph matches {text!r}.")
        return hits[0]

    @tool(keywords=("connected", "linked", "related", "neighbors", "graph"))
    def graph_neighbors(node: str, relation: str | None = None) -> list[dict]:
        """What is directly connected to one thing in the ERP graph: a supplier, product, purchase order, voucher, payment, account, customer or order.

        Args:
            node: An id like SUP-0003 or TNT-1001 or VCH-260002, a name like Cascade, or a node id like supplier:SUP-0003.
            relation: Only this relation, like SUPPLIES, ORDERS, BILLS, PAYS, POSTS_TO, PLACED, WAITS_FOR. Leave out for all.
        """
        return neighbors(g, resolve(node), relation)

    @tool(keywords=("path", "between", "connect", "chain", "graph"))
    def graph_path(from_node: str, to_node: str) -> list[dict]:
        """The shortest chain of links between two things in the ERP graph, for example from a payment to a supplier.

        Args:
            from_node: The first id or name, like RUN-0130-002.
            to_node: The second id or name, like SUP-0007 or Westline.
        """
        a, b = resolve(from_node), resolve(to_node)
        path = nx.shortest_path(g.to_undirected(as_view=True), a, b)
        return [{"step": i, "node": n, "kind": g.nodes[n]["kind"], "name": g.nodes[n].get("name", "")}
                for i, n in enumerate(path)]

    @tool(keywords=("waiting", "affected", "depend", "impact", "customers", "orders", "supplier", "late"))
    def orders_waiting_on_supplier(supplier: str) -> list[dict]:
        """Customer orders that wait (backordered) for products made by one supplier, found by walking supplier -> products -> orders.

        Args:
            supplier: The supplier id or name, like SUP-0003 or Cascade.
        """
        s = resolve(supplier)
        out = []
        for _, prod, d in g.out_edges(s, data=True):
            if d["relation"] != "SUPPLIES":
                continue
            for order, _, e in g.in_edges(prod, data=True):
                if e["relation"] == "WAITS_FOR":
                    cust = next(c for c, _, x in g.in_edges(order, data=True) if x["relation"] == "PLACED")
                    out.append({"order": g.nodes[order]["key"], "customer": g.nodes[cust]["key"],
                                "product": g.nodes[prod]["key"], "qty_backordered": e["qty_backordered"]})
        return out

    return [graph_neighbors, graph_path, orders_waiting_on_supplier]
