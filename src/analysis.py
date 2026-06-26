"""
核心分析模块
包含：EDA 统计、地理空间分析、特征工程
"""

import pandas as pd
import numpy as np


# ============ EDA 统计 ============

def eda_summary(df: pd.DataFrame) -> dict:
    """
    探索性数据分析汇总

    Returns
    -------
    dict — 各维度的统计 DataFrame
    """
    results = {}

    # 价格统计（全局）
    results['price_stats'] = df['price'].describe()

    # 房型分布
    results['room_type_dist'] = (
        df.groupby('room_type')
        .agg(
            房源数=('id', 'count'),
            均价=('price', 'mean'),
            中位价=('price', 'median'),
            最低价=('price', 'min'),
            最高价=('price', 'max'),
        )
        .sort_values('房源数', ascending=False)
        .round(1)
    )

    # 行政区分布
    results['borough_dist'] = (
        df.groupby('neighbourhood_group')
        .agg(
            房源数=('id', 'count'),
            均价=('price', 'mean'),
            中位价=('price', 'median'),
            房东数=('host_id', 'nunique'),
        )
        .sort_values('房源数', ascending=False)
        .round(1)
    )

    # 价格 Top 10 社区
    results['top10_expensive_neighbourhoods'] = (
        df.groupby('neighbourhood')
        .agg(房源数=('id', 'count'), 均价=('price', 'mean'))
        .query('房源数 >= 20')
        .sort_values('均价', ascending=False)
        .head(10)
        .round(1)
    )

    # 价格 Bottom 10 社区
    results['top10_cheapest_neighbourhoods'] = (
        df.groupby('neighbourhood')
        .agg(房源数=('id', 'count'), 均价=('price', 'mean'))
        .query('房源数 >= 20')
        .sort_values('均价', ascending=True)
        .head(10)
        .round(1)
    )

    return results


def correlations(df: pd.DataFrame) -> pd.DataFrame:
    """数值列相关性矩阵"""
    numeric_cols = [
        'price', 'minimum_nights', 'number_of_reviews',
        'reviews_per_month', 'calculated_host_listings_count',
        'availability_365', 'latitude', 'longitude'
    ]
    available = [c for c in numeric_cols if c in df.columns]
    return df[available].corr()


# ============ 地理空间分析 ============

# NYC 关键地标坐标
LANDMARKS = {
    'Midtown Manhattan': (40.7549, -73.9840),
    'Times Square': (40.7580, -73.9855),
    'Central Park': (40.7829, -73.9654),
    'Brooklyn Bridge': (40.7061, -73.9969),
    'JFK Airport': (40.6413, -73.7781),
    'Wall Street': (40.7074, -74.0113),
}


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    计算两点间的 Haversine 距离（千米）

    Parameters
    ----------
    lat1, lon1 : float — 点 1 经纬度
    lat2, lon2 : float — 点 2 经纬度

    Returns
    -------
    float — 距离（km）
    """
    R = 6371.0  # 地球半径 km
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c


def geo_analysis(df: pd.DataFrame) -> dict:
    """
    地理空间分析

    Returns
    -------
    dict — 包含：
        - neighbourhood_stats: 社区级价格聚合
        - borough_geo: 行政区级地理聚合（含经纬度中心）
    """
    results = {}

    # 社区价格聚合
    results['neighbourhood_stats'] = (
        df.groupby(['neighbourhood_group', 'neighbourhood'])
        .agg(
            房源数=('id', 'count'),
            均价=('price', 'mean'),
            中位价=('price', 'median'),
            均lat=('latitude', 'mean'),
            均lon=('longitude', 'mean'),
            均价_min_nights=('minimum_nights', 'mean'),
            均评价数=('number_of_reviews', 'mean'),
        )
        .query('房源数 >= 10')
        .round(1)
        .reset_index()
    )

    # 行政区地理中心
    results['borough_geo'] = (
        df.groupby('neighbourhood_group')
        .agg(
            房源数=('id', 'count'),
            均价=('price', 'mean'),
            中位价=('price', 'median'),
            中心lat=('latitude', 'mean'),
            中心lon=('longitude', 'mean'),
        )
        .round(1)
        .reset_index()
    )

    return results


# ============ 特征工程 ============

def compute_landmark_distances(df: pd.DataFrame,
                               landmarks: dict = None) -> pd.DataFrame:
    """
    计算每个房源到各关键地标的距离

    Parameters
    ----------
    df : pd.DataFrame — 含 latitude, longitude
    landmarks : dict — {名称: (lat, lon)}

    Returns
    -------
    pd.DataFrame — 每列为一个地标的距离（km）
    """
    if landmarks is None:
        landmarks = LANDMARKS

    dist_df = pd.DataFrame(index=df.index)
    lats = df['latitude'].values
    lons = df['longitude'].values

    for name, (llat, llon) in landmarks.items():
        col_name = f'dist_to_{name.lower().replace(" ", "_")}'
        # 向量化计算
        dist_df[col_name] = np.vectorize(haversine_distance)(lats, lons, llat, llon)

    return dist_df


def compute_neighbourhood_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    构建社区级聚合特征

    Returns
    -------
    pd.DataFrame — 列：neighbourhood_price_rank, neighbourhood_density 等
    """
    ng = df.groupby('neighbourhood')
    ng_median = ng['price'].median().to_dict()
    ng_count = ng['id'].count().to_dict()

    features = pd.DataFrame(index=df.index)
    features['neighbourhood_median_price'] = df['neighbourhood'].map(ng_median)
    features['neighbourhood_listing_count'] = df['neighbourhood'].map(ng_count)

    # 价格排位（该社区在所有社区中的价格百分位）
    medians = pd.Series(ng_median)
    features['neighbourhood_price_percentile'] = df['neighbourhood'].map(
        medians.rank(pct=True) * 100
    )

    return features


def build_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    构建完整特征矩阵

    Parameters
    ----------
    df : pd.DataFrame — 清洗后的数据

    Returns
    -------
    pd.DataFrame — 特征矩阵（含 target: log_price）
    """
    df = df.copy()

    # ---- 1. 房型编码 ----
    room_type_dummies = pd.get_dummies(df['room_type'], prefix='room')
    room_type_dummies = room_type_dummies.drop(columns=room_type_dummies.columns[-1])  # 去掉最后一列避免共线性

    # ---- 2. 行政区编码 ----
    borough_dummies = pd.get_dummies(df['neighbourhood_group'], prefix='borough')
    borough_dummies = borough_dummies.drop(columns=borough_dummies.columns[-1])

    # ---- 3. 地标距离 ----
    dist_features = compute_landmark_distances(df)

    # ---- 4. 社区特征 ----
    ng_features = compute_neighbourhood_features(df)

    # ---- 5. 基础房源特征 ----
    base_features = pd.DataFrame(index=df.index)
    base_features['minimum_nights'] = df['minimum_nights']
    base_features['availability_365'] = df['availability_365']
    base_features['number_of_reviews'] = df['number_of_reviews']
    base_features['reviews_per_month'] = df['reviews_per_month']
    base_features['calculated_host_listings_count'] = df['calculated_host_listings_count']
    base_features['is_professional_host'] = df['is_professional_host']
    base_features['has_reviews'] = df['has_reviews']
    base_features['latitude'] = df['latitude']
    base_features['longitude'] = df['longitude']

    # ---- 6. 衍生特征 ----
    # 评价密度（有评价的房源中，每个月的评价频率）
    base_features['review_density'] = np.where(
        base_features['number_of_reviews'] > 0,
        base_features['reviews_per_month'] / (base_features['number_of_reviews'] + 1),
        0
    )

    # ---- 7. 合并 ----
    features = pd.concat([
        base_features,
        room_type_dummies,
        borough_dummies,
        dist_features,
        ng_features,
    ], axis=1)

    # ---- 8. 添加目标变量 ----
    features['log_price'] = df['log_price'].values
    features['price'] = df['price'].values

    # ---- 9. 清理 ----
    features = features.replace([np.inf, -np.inf], np.nan).fillna(0)

    return features


def get_feature_info(features_df: pd.DataFrame) -> dict:
    """
    输出特征矩阵的基本信息

    Returns
    -------
    dict — 特征维度、缺失情况等
    """
    feature_cols = [c for c in features_df.columns
                    if c not in ('log_price', 'price')]
    return {
        '总特征数': len(feature_cols),
        '目标变量': 'log_price',
        '缺失列': [c for c in feature_cols if features_df[c].isnull().sum() > 0],
        '特征名': feature_cols,
    }


if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    from src.data_loader import load_data, clean_data

    df = load_data('data/AB_NYC_2019.csv')
    df = clean_data(df)

    # EDA
    results = eda_summary(df)
    print('=== 房型分布 ===')
    print(results['room_type_dist'])
    print()
    print('=== 行政区分布 ===')
    print(results['borough_dist'])
    print()

    # 地理分析
    geo = geo_analysis(df)
    print('=== 最贵社区 Top 5 ===')
    top5 = geo['neighbourhood_stats'].sort_values('均价', ascending=False).head(5)
    print(top5[['neighbourhood_group', 'neighbourhood', '房源数', '均价']])

    # 特征
    print()
    print('=== 构建特征矩阵 ===')
    features = build_all_features(df)
    info = get_feature_info(features)
    print(f'特征维度：{info["总特征数"]}')
    print(f'目标变量：{info["目标变量"]}')
