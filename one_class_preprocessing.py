import pandas as pd
from sklearn.impute import SimpleImputer


def impute_one_class_partitions(X_train: pd.DataFrame,y_train_binary: pd.Series,X_validation: pd.DataFrame,X_test: pd.DataFrame) -> tuple[SimpleImputer, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not X_train.index.equals(y_train_binary.index):
        raise ValueError("Training features and labels must have matching indexes.")
    
    if not X_train.columns.equals(X_validation.columns) or not X_train.columns.equals(X_test.columns):
        raise ValueError("Training, validation, and test features must have matching columns.")

    normal_mask = y_train_binary.eq(0)

    if not normal_mask.any():
        raise ValueError("Normal training observations are required to fit the imputer.")

    imputer = SimpleImputer(strategy="median")
    X_train_normal = pd.DataFrame(
        imputer.fit_transform(X_train.loc[normal_mask]),
        index=X_train.index[normal_mask],
        columns=X_train.columns,
    )

    X_validation_imputed = pd.DataFrame(
        imputer.transform(X_validation),
        index=X_validation.index,
        columns=X_validation.columns,
    )

    X_test_imputed = pd.DataFrame(
        imputer.transform(X_test),
        index=X_test.index,
        columns=X_test.columns,
    )
    
    return imputer, X_train_normal, X_validation_imputed, X_test_imputed