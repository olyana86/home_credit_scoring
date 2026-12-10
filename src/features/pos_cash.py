"""Признаки POS_CASH_balance: помесячная история POS/Cash кредитов."""

from src.features._utils import count_categories


def build_pos_cash_features(pos_cash):
    """Строит агрегаты POS_CASH_balance по клиенту (SK_ID_CURR)."""
    feats = []

    # SK_DPD
    dpd = pos_cash.groupby("SK_ID_CURR")["SK_DPD"].agg(["max", "sum"])
    dpd = dpd.rename(columns={
        "max": "pos_cash_SK_DPD_max",
        "sum": "pos_cash_SK_DPD_sum",
    })
    dpd["pos_cash_SK_DPD_flag"] = (dpd["pos_cash_SK_DPD_max"] > 0).astype(int)
    feats.append(dpd)

    # SK_DPD_DEF
    dpd_def = (
        pos_cash.groupby("SK_ID_CURR")["SK_DPD_DEF"]
        .max()
        .rename("pos_cash_SK_DPD_DEF_max")
        .to_frame()
    )
    dpd_def["pos_cash_SK_DPD_DEF_flag"] = (dpd_def["pos_cash_SK_DPD_DEF_max"] > 0).astype(int)
    feats.append(dpd_def)

    # CNT_INSTALMENT_FUTURE
    cnt_future = (
        pos_cash.groupby("SK_ID_CURR")["CNT_INSTALMENT_FUTURE"]
        .max()
        .rename("pos_cash_CNT_INSTALMENT_FUTURE_max")
    )
    feats.append(cnt_future)

    # NAME_CONTRACT_STATUS
    feats.append(count_categories(pos_cash, "NAME_CONTRACT_STATUS", prefix="pos_cash", exclude=["XNA"]))

    # MONTHS_BALANCE
    months = (
        pos_cash.groupby("SK_ID_CURR")["MONTHS_BALANCE"]
        .min()
        .rename("pos_cash_MONTHS_BALANCE_min")
    )
    feats.append(months)

    # Сборка
    pos_cash_agg = feats[0]
    for f in feats[1:]:
        pos_cash_agg = pos_cash_agg.join(f, how="left")

    return pos_cash_agg.sort_index()