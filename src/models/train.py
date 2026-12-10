"""Обучение моделей."""

import lightgbm as lgb


def train_lightgbm(X_train, y_train, X_valid=None, y_valid=None,
                   random_state=42, **params):
    """Обучает LightGBM и возвращает модель.

    Parameters
    ----------
    X_train, y_train : train-данные.
    X_valid, y_valid : valid-данные (для early stopping, опционально).
    random_state : фиксировано.
    **params : переопределение параметров LightGBM.

    Returns
    -------
    model : обученная LGBMClassifier.
    """
    default_params = {
        "n_estimators": 1000,
        "learning_rate": 0.019,
        "num_leaves": 31,
        "random_state": random_state,
        "n_jobs": -1,
    }
    default_params.update(params)

    model = lgb.LGBMClassifier(**default_params)

    fit_kwargs = {}
    if X_valid is not None and y_valid is not None:
        fit_kwargs["eval_set"] = [(X_valid, y_valid)]
        fit_kwargs["eval_metric"] = "auc"
        fit_kwargs["callbacks"] = [
            lgb.early_stopping(50),
            lgb.log_evaluation(100),
        ]

    model.fit(X_train, y_train, **fit_kwargs)
    return model