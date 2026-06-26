"""
可视化模块
统一管理项目所有图表：Plotly（交互式）、Folium（地图）、Matplotlib（静态）
"""

import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import folium
from folium.plugins import HeatMap
from branca.colormap import LinearColormap

# ============ 全局样式 ============

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

COLORS = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#3B1F2B', '#20A39E']
PALETTE = sns.color_palette(COLORS)
sns.set_style("whitegrid")
sns.set_palette(PALETTE)

PLOTLY_TEMPLATE = 'plotly_white'
COLOR_SEQ = px.colors.qualitative.Bold


# ============ 价格分布 ============

def plot_price_distribution(df: pd.DataFrame) -> go.Figure:
    """价格分布直方图 + boxplot（Plotly）"""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('价格分布（原始值）', '价格分布（log 变换）'),
        column_widths=[0.5, 0.5],
    )

    # 原始价格直方图
    fig.add_trace(
        go.Histogram(
            x=df['price'], nbinsx=80, name='原始价格',
            marker_color=COLORS[0], opacity=0.75,
            hovertemplate='价格: $%{x:.0f}<br>房源数: %{y}<extra></extra>',
        ),
        row=1, col=1,
    )

    # log 价格直方图
    fig.add_trace(
        go.Histogram(
            x=df['log_price'], nbinsx=50, name='Log 价格',
            marker_color=COLORS[2], opacity=0.75,
            hovertemplate='Log价格: %{x:.2f}<br>房源数: %{y}<extra></extra>',
        ),
        row=1, col=2,
    )

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=450,
        showlegend=False,
        title_text='NYC Airbnb 房源价格分布',
        title_x=0.5,
    )
    fig.update_xaxes(title_text='Price ($)', row=1, col=1)
    fig.update_xaxes(title_text='Log(Price+1)', row=1, col=2)
    fig.update_yaxes(title_text='房源数', row=1, col=1)
    fig.update_yaxes(title_text='房源数', row=1, col=2)

    return fig


def plot_price_boxplot(df: pd.DataFrame) -> go.Figure:
    """各房型价格箱线图"""
    fig = px.box(
        df, x='room_type', y='price',
        color='room_type',
        color_discrete_sequence=COLOR_SEQ,
        title='各房型价格分布箱线图',
        labels={'room_type': '房型', 'price': '价格 ($)'},
        template=PLOTLY_TEMPLATE,
    )
    fig.update_layout(showlegend=False, height=480)
    fig.update_yaxes(range=[0, df['price'].quantile(0.95)])  # 聚焦主体
    return fig


# ============ 房型 & 区域分析 ============

def plot_room_type_pie(df: pd.DataFrame) -> go.Figure:
    """房型占比饼图"""
    counts = df['room_type'].value_counts()
    fig = px.pie(
        values=counts.values, names=counts.index,
        color_discrete_sequence=COLOR_SEQ,
        title='房源类型分布',
        hole=0.4,
    )
    fig.update_traces(textposition='inside', textinfo='percent+label')
    fig.update_layout(template=PLOTLY_TEMPLATE, height=420)
    return fig


def plot_borough_prices(df: pd.DataFrame) -> go.Figure:
    """行政区均价柱状图"""
    borough = df.groupby('neighbourhood_group').agg(
        均价=('price', 'mean'),
        房源数=('id', 'count'),
    ).sort_values('均价', ascending=False).reset_index()

    fig = make_subplots(specs=[[{'secondary_y': True}]])

    fig.add_trace(
        go.Bar(
            x=borough['neighbourhood_group'], y=borough['均价'],
            name='均价 ($)', marker_color=COLORS[0],
            text=[f'${v:.0f}' for v in borough['均价']],
            textposition='outside',
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=borough['neighbourhood_group'], y=borough['房源数'],
            name='房源数', mode='markers+lines',
            marker=dict(size=12, color=COLORS[3]),
            line=dict(width=2, dash='dot'),
        ),
        secondary_y=True,
    )

    fig.update_layout(
        template=PLOTLY_TEMPLATE, height=480,
        title_text='各行政区均价 & 房源数',
        title_x=0.5,
    )
    fig.update_xaxes(title_text='行政区')
    fig.update_yaxes(title_text='均价 ($)', secondary_y=False)
    fig.update_yaxes(title_text='房源数', secondary_y=True)

    return fig


def plot_neighbourhood_top10(df: pd.DataFrame, ascending: bool = False) -> go.Figure:
    """社区均价 Top 10（或 Bottom 10）"""
    stats = (
        df.groupby('neighbourhood')
        .agg(均价=('price', 'mean'), 房源数=('id', 'count'))
        .query('房源数 >= 20')
        .sort_values('均价', ascending=ascending)
        .head(10)
        .reset_index()
    )

    title = f'{"最便宜" if ascending else "最贵"}社区 Top 10（房源数 ≥ 20）'
    fig = px.bar(
        stats, y='neighbourhood', x='均价',
        color='均价', color_continuous_scale='RdYlGn_r' if ascending else 'RdBu',
        title=title,
        text=[f'${v:.0f}' for v in stats['均价']],
        template=PLOTLY_TEMPLATE,
    )
    fig.update_layout(height=420)
    fig.update_yaxes(title='', autorange='reversed')
    fig.update_xaxes(title='均价 ($)')
    fig.update_coloraxes(showscale=False)
    return fig


# ============ 相关性热力图 ============

def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """数值特征相关性热力图（Plotly）"""
    from src.analysis import correlations
    corr = correlations(df)

    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns,
        y=corr.columns,
        colorscale='RdBu_r',
        zmid=0,
        text=np.round(corr.values, 2),
        texttemplate='%{text}',
        textfont={'size': 10},
        hovertemplate='%{x} vs %{y}<br>r = %{z:.3f}<extra></extra>',
    ))

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=580,
        title_text='特征相关性矩阵',
        title_x=0.5,
    )

    return fig


# ============ 地理可视化（Folium）============

def plot_folium_heatmap(df: pd.DataFrame, sample_n: int = 5000,
                        save_path: str = None) -> folium.Map:
    """
    房源地理热力图（Folium 交互地图）

    Parameters
    ----------
    df : pd.DataFrame — 含 latitude, longitude
    sample_n : int — 抽多少个点画热力（多了会卡）
    save_path : str — 可选，保存 HTML 路径

    Returns
    -------
    folium.Map
    """
    sampled = df.sample(n=min(sample_n, len(df)), random_state=42)

    # 以 NYC 为中心
    m = folium.Map(
        location=[40.7128, -74.0060],
        zoom_start=11,
        tiles='CartoDB positron',
        control_scale=True,
    )

    # 热力层
    heat_data = [[row['latitude'], row['longitude']]
                 for _, row in sampled.iterrows()]
    HeatMap(heat_data, radius=8, blur=5, max_zoom=13,
            min_opacity=0.3).add_to(m)

    if save_path:
        m.save(save_path)
        print(f'地图已保存至 {save_path}')

    return m


def plot_folium_price_map(df: pd.DataFrame, sample_n: int = 3000,
                          save_path: str = None) -> folium.Map:
    """
    房源价格散点地图（颜色=价格高低）

    Parameters
    ----------
    df : pd.DataFrame — 含 latitude, longitude, price
    sample_n : int — 抽样量
    save_path : str — 可选

    Returns
    -------
    folium.Map
    """
    sampled = df.sample(n=min(sample_n, len(df)), random_state=42)

    m = folium.Map(
        location=[40.7128, -74.0060],
        zoom_start=11,
        tiles='CartoDB positron',
        control_scale=True,
    )

    # 颜色映射：蓝色（低价）→ 绿色 → 红色（高价）
    colormap = LinearColormap(
        colors=['#2E86AB', '#20A39E', '#F18F01', '#C73E1D'],
        vmin=sampled['price'].min(),
        vmax=sampled['price'].quantile(0.95),
        caption='价格 ($/晚)',
    )
    colormap.add_to(m)

    for _, row in sampled.iterrows():
        color = colormap(row['price'])
        folium.CircleMarker(
            location=[row['latitude'], row['longitude']],
            radius=3,
            color=color,
            fill=True,
            fill_opacity=0.6,
            popup=f"${row['price']:.0f} — {row['room_type']}<br>{row.get('name', '')}",
        ).add_to(m)

    if save_path:
        m.save(save_path)
        print(f'地图已保存至 {save_path}')

    return m


# ============ 特征重要性 ============

def plot_feature_importance(importance_df: pd.DataFrame,
                            top_n: int = 15) -> go.Figure:
    """
    模型特征重要性

    Parameters
    ----------
    importance_df : pd.DataFrame — 含 'feature', 'importance' 列
    top_n : int — 展示 Top N

    Returns
    -------
    go.Figure
    """
    data = importance_df.head(top_n).sort_values('importance', ascending=True)

    fig = px.bar(
        data, x='importance', y='feature',
        orientation='h',
        color='importance',
        color_continuous_scale='Blues',
        title=f'Top {top_n} 特征重要性',
        template=PLOTLY_TEMPLATE,
    )
    fig.update_layout(height=450)
    fig.update_yaxes(title='')
    fig.update_xaxes(title='重要性')
    fig.update_coloraxes(showscale=False)

    return fig


# ============ 模型评估 ============

def plot_predictions_vs_actual(y_true: np.ndarray, y_pred: np.ndarray) -> go.Figure:
    """预测值 vs 真实值散点图"""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=y_true, y=y_pred,
        mode='markers',
        marker=dict(
            size=5, color=COLORS[0], opacity=0.3,
        ),
        name='预测',
        hovertemplate='真实: %{x:.2f}<br>预测: %{y:.2f}<extra></extra>',
    ))

    # 对角线（完美预测）
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    fig.add_trace(go.Scatter(
        x=[min_val, max_val], y=[min_val, max_val],
        mode='lines',
        line=dict(color=COLORS[3], dash='dash', width=2),
        name='完美预测',
    ))

    fig.update_layout(
        template=PLOTLY_TEMPLATE, height=480,
        title_text='预测值 vs 真实值',
        title_x=0.5,
    )
    fig.update_xaxes(title_text='真实 log(price)')
    fig.update_yaxes(title_text='预测 log(price)')

    return fig


def plot_model_comparison(results: dict) -> go.Figure:
    """
    多模型对比柱状图

    Parameters
    ----------
    results : dict — {模型名: {R2_test: ..., MAE_test: ..., RMSE_test: ...}}
    """
    models = list(results.keys())
    # 使用 results 中实际的 key 名
    metric_keys = ['R2_test', 'MAE_test', 'RMSE_test']
    metric_labels = ['R2 (越高越好)', 'MAE (log scale)', 'RMSE (log scale)']

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=metric_labels,
    )

    for i, (key, label) in enumerate(zip(metric_keys, metric_labels)):
        values = [results[m][key] for m in models]
        fig.add_trace(
            go.Bar(
                x=models, y=values,
                marker_color=COLORS[:len(models)],
                text=[f'{v:.3f}' for v in values],
                textposition='outside',
            ),
            row=1, col=i + 1,
        )

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=400,
        title_text='模型效果对比',
        title_x=0.5,
        showlegend=False,
    )
    fig.update_yaxes(title_text=metric_labels[0], row=1, col=1)
    fig.update_yaxes(title_text=metric_labels[1], row=1, col=2)
    fig.update_yaxes(title_text=metric_labels[2], row=1, col=3)

    return fig


# ============ 辅助：save_fig ============

def save_fig(fig, name: str, path: str = 'reports/'):
    """保存 Matplotlib 图为 PNG（兼容旧代码）"""
    fig.savefig(f'{path}{name}.png', dpi=150, bbox_inches='tight')


def save_plotly_fig(fig: go.Figure, name: str, path: str = 'reports/'):
    """保存 Plotly 图为 HTML"""
    fig.write_html(f'{path}{name}.html')
