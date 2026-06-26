"""
数据加载与清洗模块
处理 NYC Airbnb 2019 数据集
"""

import pandas as pd
import numpy as np
from datetime import datetime


def load_data(filepath: str) -> pd.DataFrame:
    """
    加载原始数据

    Parameters
    ----------
    filepath : str
        数据文件路径（如 'data/AB_NYC_2019.csv'）

    Returns
    -------
    pd.DataFrame
    """
    df = pd.read_csv(filepath)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    数据清洗：
    1. 处理缺失值
    2. price 字段清洗
    3. 过滤异常房源
    4. 日期字段转换
    5. 添加衍生字段

    Parameters
    ----------
    df : pd.DataFrame — 原始数据

    Returns
    -------
    pd.DataFrame — 清洗后的数据
    """
    df = df.copy()
    initial_count = len(df)

    # ---- 1. 处理缺失值 ----
    # name / host_name 缺失填充为 'Unknown'
    df['name'] = df['name'].fillna('Unknown')
    df['host_name'] = df['host_name'].fillna('Unknown')

    # last_review 缺失填充为 NaT
    df['last_review'] = pd.to_datetime(df['last_review'], errors='coerce')

    # reviews_per_month 缺失填充为 0（即尚无评价）
    df['reviews_per_month'] = df['reviews_per_month'].fillna(0)

    # ---- 2. price 清洗 ----
    # 确保 price 为数值类型（原数据可能为字符串或数值）
    if df['price'].dtype == object:
        df['price'] = df['price'].str.replace('$', '', regex=False).str.replace(',', '', regex=False)
    df['price'] = pd.to_numeric(df['price'], errors='coerce')

    # ---- 3. 过滤异常房源 ----
    # 价格为 0 或缺失
    df = df[df['price'] > 0].copy()

    # 价格极端值：超过 $1000/晚（可能是豪宅/游艇/整栋楼，不在普通民宿讨论范围）
    df = df[df['price'] <= 1000].copy()

    # 最低入住天数异常值（>365 天的可能是录入错误）
    df = df[df['minimum_nights'] <= 365].copy()

    # ---- 4. 日期字段 ----
    if 'last_review' in df.columns:
        df['last_review'] = pd.to_datetime(df['last_review'], errors='coerce')

    # ---- 5. 衍生字段 ----
    # 对数价格（减轻右偏）
    df['log_price'] = np.log1p(df['price'])

    # 是否专业房东（房源数 > 1 视为专业）
    df['is_professional_host'] = (df['calculated_host_listings_count'] > 1).astype(int)

    # 是否有评价
    df['has_reviews'] = (df['number_of_reviews'] > 0).astype(int)

    cleaned_count = len(df)
    removed = initial_count - cleaned_count
    if removed > 0:
        print(f'数据清洗：移除 {removed} 条异常记录（{removed/initial_count*100:.1f}%），'
              f'保留 {cleaned_count} 条')

    return df


def get_basic_stats(df: pd.DataFrame) -> dict:
    """
    获取数据集基本统计信息

    Parameters
    ----------
    df : pd.DataFrame — 清洗后的数据

    Returns
    -------
    dict — 基本统计字典
    """
    stats = {
        '房源总数': len(df),
        '房东数': df['host_id'].nunique(),
        '社区数': df['neighbourhood'].nunique(),
        '行政区域数': df['neighbourhood_group'].nunique(),
        '房型分布': df['room_type'].value_counts().to_dict(),
        '价格范围': f"${df['price'].min():.0f} ~ ${df['price'].max():.0f}",
        '价格中位数': f"${df['price'].median():.0f}",
        '价格均值': f"${df['price'].mean():.0f}",
        '平均最低入住天数': f"{df['minimum_nights'].mean():.1f}",
        '平均评价数': f"{df['number_of_reviews'].mean():.1f}",
        '行政区域': df['neighbourhood_group'].value_counts().to_dict(),
        '专业房东占比': f"{df['is_professional_host'].mean()*100:.1f}%",
    }
    return stats


def sample_for_dev(df: pd.DataFrame, n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """
    开发调试用抽样

    Parameters
    ----------
    df : pd.DataFrame — 清洗后的数据
    n : int — 抽样数量
    seed : int — 随机种子

    Returns
    -------
    pd.DataFrame — 抽样数据
    """
    np.random.seed(seed)
    if n >= len(df):
        return df.copy()
    sampled = df.sample(n=n, random_state=seed)
    return sampled.reset_index(drop=True)


if __name__ == '__main__':
    # 快速自检
    import os
    filepath = 'data/AB_NYC_2019.csv'
    if os.path.exists(filepath):
        df = load_data(filepath)
        print(f'原始数据：{len(df)} 条')
        df = clean_data(df)
        print(f'清洗后：{len(df)} 条')
        stats = get_basic_stats(df)
        for k, v in stats.items():
            print(f'  {k}: {v}')
    else:
        print(f'请从 Kaggle 下载数据集放到 {filepath}')
        print('https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data')
