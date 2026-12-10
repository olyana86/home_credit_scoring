"""Признаки previous_application: прошлые заявки клиента."""

import numpy as np

from src.features._utils import count_categories


def build_previous_features(previous):
    """Строит агрегаты previous_application по клиенту (одна строка на SK_ID_CURR)."""
    feats = []
    all_clients = previous["SK_ID_CURR"].unique()

    # NAME_CONTRACT_STATUS
    status = (
        previous.groupby("SK_ID_CURR")["NAME_CONTRACT_STATUS"]
        .value_counts()
        .unstack(fill_value=0)
    )
    status["Approved_total"] = status["Approved"] + status["Unused offer"]
    status = status[["Approved_total", "Canceled", "Refused"]]
    status["approved_ratio"] = status["Approved_total"] / status.sum(axis=1)
    status = status.rename(columns={
        "Approved_total": "previous_NAME_CONTRACT_STATUS_Approved",
        "Canceled": "previous_NAME_CONTRACT_STATUS_Canceled",
        "Refused": "previous_NAME_CONTRACT_STATUS_Refused",
        "approved_ratio": "previous_NAME_CONTRACT_STATUS_approved_ratio",
    })
    feats.append(status)

    # AMT_CREDIT
    amounts = previous.groupby("SK_ID_CURR")[["AMT_CREDIT"]].agg(["sum", "mean", "max"])
    amounts.columns = ["previous_" + col + "_" + agg for col, agg in amounts.columns]
    amounts = amounts.replace([np.inf, -np.inf], np.nan)
    feats.append(amounts)

    # CNT_PAYMENT
    cnt_payment = (
        previous.groupby("SK_ID_CURR")["CNT_PAYMENT"]
        .max()
        .rename("previous_CNT_PAYMENT_max")
        .to_frame()
    )
    cnt_payment["is_missing_previous_CNT_PAYMENT"] = cnt_payment["previous_CNT_PAYMENT_max"].isna().astype(int)
    feats.append(cnt_payment)

    # DAYS_DECISION
    days_decision = (
        previous.groupby("SK_ID_CURR")["DAYS_DECISION"]
        .max()
        .rename("previous_DAYS_DECISION_max")
    )
    feats.append(days_decision)

    # CODE_REJECT_REASON
    reject = (
        previous[~previous["CODE_REJECT_REASON"].isin(["XAP", "XNA"])]
        .groupby("SK_ID_CURR")["CODE_REJECT_REASON"]
        .value_counts()
        .unstack(fill_value=0)
        .reindex(all_clients, fill_value=0)
        .sort_index()
    )
    reject = reject.rename(columns={
        "HC": "previous_REJECT_HC",
        "LIMIT": "previous_REJECT_LIMIT",
        "SCO": "previous_REJECT_SCO",
        "CLIENT": "previous_REJECT_CLIENT",
        "SCOFR": "previous_REJECT_SCOFR",
        "VERIF": "previous_REJECT_VERIF",
        "SYSTEM": "previous_REJECT_SYSTEM",
    })
    feats.append(reject)

    # Категориальные - через count_categories
    feats.append(count_categories(previous, "NAME_CONTRACT_TYPE", prefix="previous", exclude=["XNA"]))
    feats.append(count_categories(previous, "NAME_PRODUCT_TYPE", prefix="previous", exclude=["XNA"]))
    feats.append(count_categories(previous, "NAME_PORTFOLIO", prefix="previous", exclude=["XNA"]))
    feats.append(count_categories(previous, "NAME_CLIENT_TYPE", prefix="previous", exclude=["XNA"]))
    feats.append(count_categories(previous, "NAME_YIELD_GROUP", prefix="previous", exclude=["XNA"]))

    # NAME_PAYMENT_TYPE - one-hot, XNA исключён
    payment = previous[previous["NAME_PAYMENT_TYPE"] != "XNA"].copy()
    payment = count_categories(payment, "NAME_PAYMENT_TYPE", prefix="previous").reindex(all_clients, fill_value=0).sort_index()
    feats.append(payment)

    # NAME_GOODS_CATEGORY - топ-5 + other
    goods = previous[previous["NAME_GOODS_CATEGORY"] != "XNA"].copy()
    keep_goods = ["Mobile", "Consumer Electronics", "Computers", "Audio/Video", "Furniture"]
    goods["NAME_GOODS_CATEGORY"] = goods["NAME_GOODS_CATEGORY"].where(
        goods["NAME_GOODS_CATEGORY"].isin(keep_goods), "other"
    )
    goods["NAME_GOODS_CATEGORY"] = goods["NAME_GOODS_CATEGORY"].str.replace(" ", "_").str.replace("/", "_")
    goods = count_categories(goods, "NAME_GOODS_CATEGORY", prefix="previous").reindex(all_clients, fill_value=0).sort_index()
    feats.append(goods)

    # PRODUCT_COMBINATION - все 17
    product_combo = count_categories(previous, "PRODUCT_COMBINATION", prefix="previous").sort_index()
    product_combo.columns = [c.replace(":", "") for c in product_combo.columns]
    feats.append(product_combo)

    # AMT_ANNUITY
    annuity = (
        previous.groupby("SK_ID_CURR")["AMT_ANNUITY"]
        .max()
        .rename("previous_AMT_ANNUITY_max")
        .to_frame()
    )
    annuity["is_missing_previous_AMT_ANNUITY"] = annuity["previous_AMT_ANNUITY_max"].isna().astype(int)
    feats.append(annuity)

    # NFLAG_INSURED_ON_APPROVAL
    insured = (
        previous.groupby("SK_ID_CURR")["NFLAG_INSURED_ON_APPROVAL"]
        .max()
        .rename("previous_NFLAG_INSURED_ON_APPROVAL_max")
        .to_frame()
    )
    insured["is_missing_previous_NFLAG_INSURED_ON_APPROVAL"] = insured["previous_NFLAG_INSURED_ON_APPROVAL_max"].isna().astype(int)
    feats.append(insured)

    # Сборка
    previous_agg = feats[0]
    for f in feats[1:]:
        previous_agg = previous_agg.join(f, how="left")

    return previous_agg.sort_index()