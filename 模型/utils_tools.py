# -*- coding: utf-8 -*-
"""模型库依赖的统计工具（从课程项目 utils_tools.py 裁剪，仅保留 27 模型需要的函数）。

保留的函数与原实现逐行一致，以保证 F1 数值与已建案例库同口径。
"""
import os

os.environ.setdefault("MPLBACKEND", "Agg")   # 服务端后台线程里安全绘图，不影响数值

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer


class MedianImputerWithVarianceFilter:
    def __init__(self):
        self.imputer = SimpleImputer(strategy='median')
        self.non_zero_variance_columns = None

    def fit(self, X, y=None):
        X_imputed = self.imputer.fit_transform(X)
        variances = np.var(X_imputed, axis=0)
        self.non_zero_variance_columns = np.where(variances != 0)[0]
        X_filtered = X_imputed[:, self.non_zero_variance_columns]
        return X_filtered

    def transform(self, X, y=None):
        X_imputed = self.imputer.transform(X)
        X_filtered = X_imputed[:, self.non_zero_variance_columns]
        return X_filtered


def calculate_missing_value_ratio(array):
    total_values_count = array.size
    missing_values_count = np.isnan(array).sum()
    return 100 * missing_values_count / total_values_count


def clean_and_convert_to_float(array):
    df = pd.DataFrame(array)
    cleaned_df = df.apply(pd.to_numeric, errors='coerce')
    cleaned_array = cleaned_df.to_numpy()
    print("Missing rate", calculate_missing_value_ratio(cleaned_array))
    return cleaned_array


def calculate_statistics(features, cov=None, type='SPE'):
    if type == 'T2':
        try:
            inv_cov = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            inv_cov = np.linalg.pinv(cov)
        statistics = np.einsum('ij,jk,ik->i', features, inv_cov, features)
    else:
        statistics = np.einsum('ij,ij->i', features, features)
    return statistics


def find_kde(T2, confidence):
    ax = sns.kdeplot(data=T2, cumulative=True)
    line = ax.lines[0]
    x1, y1 = line.get_data()
    control_limit = float(np.max(T2))
    for i in range(len(y1)):
        if y1[i] > confidence:
            control_limit = x1[i]
            break
    plt.close()
    return control_limit
