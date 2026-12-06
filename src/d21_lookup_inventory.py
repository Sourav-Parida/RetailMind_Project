"""Shared Day 21 helper: lookup inventory."""

def lookup_inventory(data, product):
    product = str(product).strip()
    if not product:
        return "Provide a product name or stock code."
    mask = data.stockcode.str.strip().str.casefold().eq(product.casefold()) | data.description.str.contains(product, case=False, regex=False, na=False)
    rows = data[mask]
    if rows.empty:
        return f"No product found for {product}."
    matches = rows[["stockcode", "description"]].drop_duplicates().head(10)
    products = "; ".join(f"{r.stockcode}: {r.description}" for r in matches.itertuples(index=False))
    return f"Matching historical products: {products}. Current stock availability is not in this transaction dataset."
