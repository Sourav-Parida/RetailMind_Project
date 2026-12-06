"""Shared Day 21 helper: lookup order."""

def lookup_order(data, invoice):
    invoice = str(invoice).strip()
    rows = data[data.invoice.str.strip().str.casefold() == invoice.casefold()]
    if rows.empty:
        return f"No invoice found for {invoice}."
    items = [f"{r.stockcode}: {r.description} (quantity {r.quantity:g})" for r in rows.itertuples()]
    cancelled = invoice.upper().startswith("C")
    return (f"Invoice {invoice}; recorded date: {rows.iloc[0]['invoicedate']}; "
            f"record type: {'cancellation' if cancelled else 'transaction'}. "
            "The historical dataset does not contain shipping or fulfillment status. Items: " + "; ".join(items))
