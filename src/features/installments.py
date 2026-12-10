"""Признаки installments_payments: история платежей по кредитам."""


def build_installments_features(installments):
    """Строит агрегаты installments_payments по клиенту (SK_ID_CURR)."""
    feats = []

    # DPD = DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT
    installments = installments.copy()
    installments["DPD"] = installments["DAYS_ENTRY_PAYMENT"] - installments["DAYS_INSTALMENT"]

    dpd = installments.groupby("SK_ID_CURR")["DPD"].agg(["max", "mean"])
    dpd = dpd.rename(columns={
        "max": "installments_DPD_max",
        "mean": "installments_DPD_mean",
    })
    dpd["installments_DPD_flag"] = (dpd["installments_DPD_max"] > 0).astype(int)
    dpd["installments_DPD_flag_nan"] = dpd["installments_DPD_max"].isna().astype(int)
    feats.append(dpd)

    # PAYMENT_DIFF = AMT_INSTALMENT - AMT_PAYMENT
    installments["PAYMENT_DIFF"] = installments["AMT_INSTALMENT"] - installments["AMT_PAYMENT"]

    diff = installments.groupby("SK_ID_CURR")["PAYMENT_DIFF"].agg(["max", "mean"])
    diff = diff.rename(columns={
        "max": "installments_PAYMENT_DIFF_max",
        "mean": "installments_PAYMENT_DIFF_mean",
    })
    diff["installments_PAYMENT_DIFF_flag"] = (diff["installments_PAYMENT_DIFF_max"] > 0).astype(int)
    feats.append(diff)

    # Сборка
    installments_agg = feats[0]
    for f in feats[1:]:
        installments_agg = installments_agg.join(f, how="left")

    return installments_agg.sort_index()