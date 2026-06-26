"""
房源价格预测模型
回归任务：预测 NYC Airbnb 房源的 log(price)

模型对比：线性回归 / Ridge / XGBoost 回归
评估指标：R2, MAE, RMSE, MAPE
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
import xgboost as xgb


def mean_absolute_percentage_error(y_true, y_pred):
    """计算 MAPE（百分比误差）"""
    # 避免除以 0
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def prepare_train_test(features_df: pd.DataFrame,
                       test_size: float = 0.2,
                       random_state: int = 42) -> tuple:
    """
    划分训练集和测试集

    Parameters
    ----------
    features_df : pd.DataFrame — build_all_features() 的输出
    test_size : float — 测试集比例
    random_state : int

    Returns
    -------
    (X_train, X_test, y_train, y_test, feature_cols, scaler)
    """
    drop_cols = ['log_price', 'price']
    feature_cols = [c for c in features_df.columns if c not in drop_cols]
    y = features_df['log_price'].values

    X = features_df[feature_cols].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # 标准化（线性模型需要）
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, feature_cols, scaler


def evaluate_model(model, X_train, X_test, y_train, y_test) -> dict:
    """
    全面评估模型

    Returns
    -------
    dict — R2, MAE, RMSE, MAPE 等
    """
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    results = {
        'R2_train': round(r2_score(y_train, y_pred_train), 4),
        'R2_test': round(r2_score(y_test, y_pred_test), 4),
        'MAE_test': round(mean_absolute_error(y_test, y_pred_test), 4),
        'RMSE_test': round(np.sqrt(mean_squared_error(y_test, y_pred_test)), 4),
        'MAPE_test%': round(mean_absolute_percentage_error(
            np.expm1(y_test), np.expm1(y_pred_test)), 2),
    }

    return results


def get_feature_importance_from_xgb(model, feature_cols: list) -> pd.DataFrame:
    """从 XGBoost 模型中提取特征重要性"""
    importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_,
    }).sort_values('importance', ascending=False).reset_index(drop=True)

    importance['cumulative'] = importance['importance'].cumsum()
    importance['importance_pct'] = (importance['importance'] * 100).round(2)

    return importance


def get_coefficients_from_linear(model, feature_cols: list) -> pd.DataFrame:
    """从线性模型中提取系数（= 每个特征对 log_price 的边际效应）"""
    coef = pd.DataFrame({
        'feature': feature_cols,
        'coefficient': model.coef_,
    })
    coef['abs_coef'] = coef['coefficient'].abs()
    coef = coef.sort_values('abs_coef', ascending=False).reset_index(drop=True)

    # 系数解释
    coef['price_impact'] = coef['coefficient'].apply(
        lambda c: f'+{np.expm1(c)*100:.2f}%' if c > 0 else f'{np.expm1(c)*100:.2f}%'
    )

    return coef


def build_price_model(features_df: pd.DataFrame,
                      test_size: float = 0.2,
                      tune: bool = True,
                      random_state: int = 42) -> dict:
    """
    构建并对比多个价格预测模型

    Parameters
    ----------
    features_df : pd.DataFrame — build_all_features() 输出
    test_size : float — 测试集比例
    tune : bool — 是否 XGBoost 超参数搜索
    random_state : int

    Returns
    -------
    dict — 包含模型、评估结果、特征重要性、系数等
    """
    print('=== NYC Airbnb 房源价格预测模型 ===')
    print(f'预测目标：log(price+1)，即房价的对数')
    print()

    # 1. 数据划分
    X_train, X_test, y_train, y_test, feature_cols, scaler = prepare_train_test(
        features_df, test_size=test_size, random_state=random_state
    )
    print(f'训练集: {len(X_train)} | 测试集: {len(X_test)}')
    print(f'特征维度: {len(feature_cols)}')
    print(f'真实价格范围: ${np.expm1(y_test.min()):.0f} ~ ${np.expm1(y_test.max()):.0f}')
    print()

    results_all = {}
    models = {}

    # ---- 基准模型：线性回归 ----
    print('--- 1. 线性回归（基准）---')
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_results = evaluate_model(lr, X_train, X_test, y_train, y_test)
    results_all['线性回归'] = lr_results
    models['线性回归'] = lr
    print(f'  R2_test={lr_results["R2_test"]:.4f}  '
          f'MAE={lr_results["MAE_test"]:.4f}  '
          f'RMSE={lr_results["RMSE_test"]:.4f}  '
          f'MAPE={lr_results["MAPE_test%"]:.1f}%')
    print()

    # ---- 正则化线性模型：Ridge ----
    print('--- 2. Ridge 回归 ---')
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    ridge_results = evaluate_model(ridge, X_train, X_test, y_train, y_test)
    results_all['Ridge'] = ridge_results
    models['Ridge'] = ridge
    print(f'  R2_test={ridge_results["R2_test"]:.4f}  '
          f'MAE={ridge_results["MAE_test"]:.4f}  '
          f'RMSE={ridge_results["RMSE_test"]:.4f}  '
          f'MAPE={ridge_results["MAPE_test%"]:.1f}%')
    print()

    # ---- 随机森林回归 ----
    print('--- 3. 随机森林 ---')
    rf = RandomForestRegressor(
        n_estimators=100, max_depth=15,
        random_state=random_state, n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    rf_results = evaluate_model(rf, X_train, X_test, y_train, y_test)
    results_all['随机森林'] = rf_results
    models['随机森林'] = rf
    print(f'  R2_test={rf_results["R2_test"]:.4f}  '
          f'MAE={rf_results["MAE_test"]:.4f}  '
          f'RMSE={rf_results["RMSE_test"]:.4f}  '
          f'MAPE={rf_results["MAPE_test%"]:.1f}%')
    print()

    # ---- XGBoost 回归 ----
    print('--- 4. XGBoost 回归 ---')
    if tune:
        print('超参数搜索中...')
        xgb_base = xgb.XGBRegressor(
            random_state=random_state,
            objective='reg:squarederror',
            n_jobs=-1,
        )
        param_grid = {
            'n_estimators': [100, 150, 200],
            'max_depth': [4, 6, 8],
            'learning_rate': [0.03, 0.07, 0.1],
            'subsample': [0.7, 0.85, 1.0],
            'colsample_bytree': [0.7, 0.85, 1.0],
        }
        search = RandomizedSearchCV(
            xgb_base, param_grid, n_iter=15, cv=3,
            scoring='r2', random_state=random_state, n_jobs=-1,
        )
        search.fit(X_train, y_train)
        xgb_model = search.best_estimator_
        print(f'最佳参数: {search.best_params_}')
        print(f'CV R2: {search.best_score_:.4f}')
    else:
        xgb_model = xgb.XGBRegressor(
            n_estimators=150, max_depth=6, learning_rate=0.07,
            random_state=random_state, objective='reg:squarederror',
            n_jobs=-1,
        )
        xgb_model.fit(X_train, y_train)

    xgb_results = evaluate_model(xgb_model, X_train, X_test, y_train, y_test)
    results_all['XGBoost'] = xgb_results
    models['XGBoost'] = xgb_model
    print(f'  R2_test={xgb_results["R2_test"]:.4f}  '
          f'MAE={xgb_results["MAE_test"]:.4f}  '
          f'RMSE={xgb_results["RMSE_test"]:.4f}  '
          f'MAPE={xgb_results["MAPE_test%"]:.1f}%')
    print()

    # ---- 模型对比 ----
    print('=== 模型对比 ===')
    print(f'{"模型":<12s} {"R2_test":>8s} {"MAE":>8s} {"RMSE":>8s} {"MAPE":>8s}')
    print('-' * 52)
    best_model = '线性回归'
    best_r2 = results_all['线性回归']['R2_test']
    for name, res in results_all.items():
        print(f'{name:<12s} {res["R2_test"]:>8.4f} {res["MAE_test"]:>8.4f} '
              f'{res["RMSE_test"]:>8.4f} {res["MAPE_test%"]:>7.1f}%')
        if res['R2_test'] > best_r2:
            best_r2 = res['R2_test']
            best_model = name
    print()
    print(f'>> 最优模型: {best_model} (R2={best_r2:.4f})')
    print()

    # ---- 特征重要性 ----
    importance_df = get_feature_importance_from_xgb(xgb_model, feature_cols)
    print('=== Top 15 特征重要性 (XGBoost) ===')
    for _, row in importance_df.head(15).iterrows():
        bar = '█' * max(1, int(row['importance_pct']))
        print(f'  {row["feature"]:<32s} {row["importance_pct"]:5.1f}%  {bar}')

    print()

    # ---- 线性模型系数 ----
    coef_df = get_coefficients_from_linear(lr, feature_cols)
    print('=== Top 10 线性回归系数（对 log_price 的边际效应）===')
    for _, row in coef_df.head(10).iterrows():
        direction = '+' if row['coefficient'] > 0 else '-'
        print(f'  {row["feature"]:<32s} {direction}{abs(row["coefficient"]):.4f}  '
              f'({row["price_impact"]})')

    return {
        'models': models,
        'results': results_all,
        'feature_importance': importance_df,
        'coefficients': coef_df,
        'best_model_name': best_model,
        'best_model': models[best_model],
        'feature_cols': feature_cols,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'scaler': scaler,
    }


if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    from src.data_loader import load_data, clean_data
    from src.analysis import build_all_features

    # 加载 & 清洗
    df = load_data('data/AB_NYC_2019.csv')
    df = clean_data(df)
    print(f'数据量: {len(df)}')
    print()

    # 特征工程
    features = build_all_features(df)

    # 建模
    output = build_price_model(features, tune=True)
