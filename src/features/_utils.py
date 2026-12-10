def count_categories(df, col, prefix, exclude=None):
    """Счётчики категорий по клиенту (SK_ID_CURR), кроме exclude."""
    d = df if exclude is None else df[~df[col].isin(exclude)]
    out = (
        d.groupby("SK_ID_CURR")[col]
        .value_counts()
        .unstack(fill_value=0)
        .reindex(df["SK_ID_CURR"].unique(), fill_value=0)
        .sort_index()
    )
    out.columns = [f"{prefix}_{col}_{c}".replace(" ", "_").replace(",", "") for c in out.columns]
    return out