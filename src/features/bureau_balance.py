"""Признаки bureau_balance: помесячная история платежей по кредитам из бюро."""


def build_bureau_balance_features(bureau_balance, bureau, all_clients):
    """Строит агрегаты bureau_balance по клиенту.

    Parameters
    ----------
    bureau_balance : pd.DataFrame
        Сырая таблица bureau_balance.
    bureau : pd.DataFrame
        Сырая таблица bureau (нужна для SK_ID_CURR по SK_ID_BUREAU).
    all_clients : pd.Index
        Полный индекс клиентов (bureau_agg.index) для выравнивания.

    Returns
    -------
    pd.DataFrame
        Индекс SK_ID_CURR, 4 колонки.
    """
    bb = bureau_balance.merge(
        bureau[["SK_ID_BUREAU", "SK_ID_CURR"]],
        on="SK_ID_BUREAU",
        how="left",
    )
    bb = bb[bb["STATUS"] != "X"].copy()
    bb["STATUS_num"] = bb["STATUS"].map({
        "0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "C": 0,
    })

    bb_agg = bb.groupby("SK_ID_CURR")["STATUS_num"].agg(["max", "sum"])
    bb_agg["flag_5plus"] = (bb_agg["max"] == 5).astype(int)
    bb_agg = bb_agg.rename(columns={
        "max": "bureau_balance_STATUS_max",
        "sum": "bureau_balance_STATUS_sum",
        "flag_5plus": "bureau_balance_STATUS_flag_5plus",
    })
    bb_agg.index = bb_agg.index.astype(int)

    bb_full = bb_agg.reindex(all_clients)
    bb_full["is_missing_bureau_balance"] = (
        bb_full["bureau_balance_STATUS_max"].isna().astype(int)
    )
    return bb_full