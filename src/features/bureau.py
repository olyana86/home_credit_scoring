def build_bureau_features(bureau):
    """Строит агрегаты bureau по клиенту (одна строка на SK_ID_CURR)."""
    feats = []

    # CREDIT_ACTIVE: статусы кредитов
    active = (
        bureau.groupby("SK_ID_CURR")["CREDIT_ACTIVE"]
        .value_counts()
        .unstack(fill_value=0)
    )
    active["problem"] = active["Sold"] + active["Bad debt"]
    active = active[["Closed", "Active", "problem"]]
    active["closed_ratio"] = active["Closed"] / active.sum(axis=1)
    active = active.rename(columns={
        "Closed": "bureau_CREDIT_ACTIVE_Closed",
        "Active": "bureau_CREDIT_ACTIVE_Active",
        "problem": "bureau_CREDIT_ACTIVE_problem",
        "closed_ratio": "bureau_CREDIT_ACTIVE_closed_ratio",
    })
    feats.append(active)

    # CREDIT_TYPE: типы кредитов
    ctype = (
        bureau.groupby("SK_ID_CURR")["CREDIT_TYPE"]
        .value_counts()
        .unstack(fill_value=0)
    )
    keep = ["Consumer credit", "Credit card", "Car loan", "Mortgage", "Microloan"]
    other = [c for c in ctype.columns if c not in keep]
    ctype["other"] = ctype[other].sum(axis=1)
    ctype = ctype[keep + ["other"]].rename(columns={
        "Consumer credit": "bureau_CREDIT_TYPE_Consumer_credit",
        "Credit card": "bureau_CREDIT_TYPE_Credit_card",
        "Car loan": "bureau_CREDIT_TYPE_Car_loan",
        "Mortgage": "bureau_CREDIT_TYPE_Mortgage",
        "Microloan": "bureau_CREDIT_TYPE_Microloan",
        "other": "bureau_CREDIT_TYPE_other",
    })
    feats.append(ctype)

    # DAYS_CREDIT_UPDATE: свежесть активности
    days_update = (
        bureau.groupby("SK_ID_CURR")["DAYS_CREDIT_UPDATE"]
        .max()
        .rename("bureau_DAYS_CREDIT_UPDATE_max")
    )
    feats.append(days_update)

    # CREDIT_DAY_OVERDUE: просрочка в днях
    overdue = bureau.groupby("SK_ID_CURR")["CREDIT_DAY_OVERDUE"].agg(["max"])
    overdue = overdue.rename(columns={
        "max": "bureau_CREDIT_DAY_OVERDUE_max",
    })
    overdue["bureau_CREDIT_DAY_OVERDUE_flag"] = (
        overdue["bureau_CREDIT_DAY_OVERDUE_max"] > 0
    ).astype(int)
    feats.append(overdue)

    # days_diff: отклонение факта от плана (закрытые)
    closed = bureau[bureau["CREDIT_ACTIVE"] == "Closed"].copy()
    closed["days_diff"] = closed["DAYS_ENDDATE_FACT"] - closed["DAYS_CREDIT_ENDDATE"]
    days_diff = closed.groupby("SK_ID_CURR")["days_diff"].agg(["mean", "min", "count"])
    days_diff = days_diff.rename(columns={
        "mean": "bureau_days_diff_mean",
        "min": "bureau_days_diff_min",
        "count": "bureau_days_diff_count",
    })
    feats.append(days_diff)

    # DAYS_CREDIT_ENDDATE: плановая дата окончания
    enddate = bureau.groupby("SK_ID_CURR")["DAYS_CREDIT_ENDDATE"].agg(["min", "max"])
    enddate = enddate.rename(columns={
        "min": "bureau_DAYS_CREDIT_ENDDATE_min",
        "max": "bureau_DAYS_CREDIT_ENDDATE_max",
    })
    feats.append(enddate)

    # AMT_CREDIT_SUM: сумма кредитов
    credit_sum = bureau.groupby("SK_ID_CURR")["AMT_CREDIT_SUM"].agg(["sum", "mean", "max"])
    credit_sum = credit_sum.rename(columns={
        "sum": "bureau_AMT_CREDIT_SUM_sum",
        "mean": "bureau_AMT_CREDIT_SUM_mean",
        "max": "bureau_AMT_CREDIT_SUM_max",
    })
    feats.append(credit_sum)

    # AMT_CREDIT_SUM_DEBT: долг + is_missing
    debt = bureau.groupby("SK_ID_CURR")["AMT_CREDIT_SUM_DEBT"].agg(["mean", "max"])
    debt = debt.rename(columns={
        "mean": "bureau_AMT_CREDIT_SUM_DEBT_mean",
        "max": "bureau_AMT_CREDIT_SUM_DEBT_max",
    })
    debt["is_missing_bureau_AMT_CREDIT_SUM_DEBT"] = (
        debt["bureau_AMT_CREDIT_SUM_DEBT_mean"].isna().astype(int)
    )
    feats.append(debt)

    # AMT_CREDIT_SUM_OVERDUE: худшая денежная просрочка
    sum_overdue = (
        bureau.groupby("SK_ID_CURR")["AMT_CREDIT_SUM_OVERDUE"]
        .max()
        .rename("bureau_AMT_CREDIT_SUM_OVERDUE_max")
    )
    feats.append(sum_overdue)

    # AMT_CREDIT_MAX_OVERDUE: худшая просрочка за историю + is_missing
    max_overdue = (
        bureau.groupby("SK_ID_CURR")["AMT_CREDIT_MAX_OVERDUE"]
        .max()
        .rename("bureau_AMT_CREDIT_MAX_OVERDUE_max")
        .to_frame()
    )
    max_overdue["is_missing_bureau_AMT_CREDIT_MAX_OVERDUE"] = (
        max_overdue["bureau_AMT_CREDIT_MAX_OVERDUE_max"].isna().astype(int)
    )
    feats.append(max_overdue)

    # AMT_ANNUITY: аннуитет + is_missing
    annuity = bureau.groupby("SK_ID_CURR")["AMT_ANNUITY"].agg(["max", "sum"])
    annuity = annuity.rename(columns={
        "max": "bureau_AMT_ANNUITY_max",
        "sum": "bureau_AMT_ANNUITY_sum",
    })
    annuity["is_missing_bureau_AMT_ANNUITY"] = (
        annuity["bureau_AMT_ANNUITY_max"].isna().astype(int)
    )
    feats.append(annuity)

    # CNT_CREDIT_PROLONG: пролонгации
    prolong = (
        bureau.groupby("SK_ID_CURR")["CNT_CREDIT_PROLONG"]
        .max()
        .rename("bureau_CNT_CREDIT_PROLONG_max")
        .to_frame()
    )
    prolong["bureau_CNT_CREDIT_PROLONG_flag"] = (
        prolong["bureau_CNT_CREDIT_PROLONG_max"] > 0
    ).astype(int)
    feats.append(prolong)

    # Сборка: join по индексу SK_ID_CURR
    bureau_agg = feats[0]
    for f in feats[1:]:
        bureau_agg = bureau_agg.join(f, how="left")

    return bureau_agg