"""Признаки credit_card_balance: помесячная история кредитных карт."""

import numpy as np

from src.features._utils import count_categories


def build_credit_card_features(credit_card):
    """Строит агрегаты credit_card_balance по клиенту (SK_ID_CURR)."""
    feats = []

    # SK_DPD
    dpd = credit_card.groupby("SK_ID_CURR")["SK_DPD"].agg(["max"])
    dpd = dpd.rename(columns={
        "max": "credit_card_SK_DPD_max",
    })
    dpd["credit_card_SK_DPD_flag"] = (dpd["credit_card_SK_DPD_max"] > 0).astype(int)
    feats.append(dpd)

    # SK_DPD_DEF
    dpd_def = (
        credit_card.groupby("SK_ID_CURR")["SK_DPD_DEF"]
        .max()
        .rename("credit_card_SK_DPD_DEF_max")
        .to_frame()
    )
    dpd_def["credit_card_SK_DPD_DEF_flag"] = (dpd_def["credit_card_SK_DPD_DEF_max"] > 0).astype(int)
    feats.append(dpd_def)

    # AMT_BALANCE, AMT_CREDIT_LIMIT_ACTUAL, balance_ratio
    balance = credit_card.groupby("SK_ID_CURR")[["AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL"]].agg(["max", "mean"])
    balance.columns = ["credit_card_" + col + "_" + agg for col, agg in balance.columns]
    balance["credit_card_balance_ratio"] = (
        balance["credit_card_AMT_BALANCE_max"] / balance["credit_card_AMT_CREDIT_LIMIT_ACTUAL_max"]
    )
    balance = balance.replace([np.inf, -np.inf], np.nan)
    feats.append(balance)

    # Активность
    activity = credit_card.groupby("SK_ID_CURR")[["AMT_DRAWINGS_CURRENT", "AMT_PAYMENT_CURRENT", "CNT_DRAWINGS_CURRENT"]].agg(["max", "mean"])
    activity.columns = ["credit_card_" + col + "_" + agg for col, agg in activity.columns]
    activity = activity.drop(columns="credit_card_AMT_PAYMENT_CURRENT_mean")
    activity["credit_card_AMT_DRAWINGS_CURRENT_mean"] = activity["credit_card_AMT_DRAWINGS_CURRENT_mean"].clip(lower=0)
    feats.append(activity)

    # NAME_CONTRACT_STATUS - объединение Signed+Approved, Sent proposal+Refused
    cc = credit_card.copy()
    cc["NAME_CONTRACT_STATUS"] = cc["NAME_CONTRACT_STATUS"].replace({
        "Signed": "approved_inactive",
        "Approved": "approved_inactive",
        "Sent proposal": "considered",
        "Refused": "considered",
    })
    feats.append(count_categories(cc, "NAME_CONTRACT_STATUS", prefix="credit_card"))

    # Сборка
    credit_card_agg = feats[0]
    for f in feats[1:]:
        credit_card_agg = credit_card_agg.join(f, how="left")

    return credit_card_agg.sort_index()