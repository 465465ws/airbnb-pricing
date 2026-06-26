# NYC Airbnb 房源定价分析 (Airbnb Pricing Analysis)

基于 NYC Airbnb 2019 数据集（~5 万条房源），从数据清洗、探索性分析、地理空间可视化到价格预测模型的完整数据分析项目。

## 📁 项目结构

```
├── data/
│   └── AB_NYC_2019.csv              # 数据集（需从 Kaggle 下载）
├── notebooks/
│   └── airbnb_analysis.ipynb        # 主分析 Notebook（7步流程）
├── src/
│   ├── data_loader.py               # 数据加载与清洗
│   ├── analysis.py                  # EDA、地理分析、特征工程
│   ├── visualize.py                 # Matplotlib + Plotly + Folium 可视化
│   └── predict_model.py             # 价格回归预测模型
├── reports/
│   └── analysis_report.md           # 完整分析报告
├── requirements.txt
└── README.md
```

## 🎯 分析目标

预测 NYC 各区域 Airbnb 房源的合理定价，为房东提供定价策略建议。

## 📊 分析流程

1. **数据清洗** — 缺失值处理、异常房源过滤、price 字段标准化
2. **EDA** — 价格/房型/区域分布、相关性分析
3. **地理空间分析** — Folium 交互地图、区域价格热力
4. **特征工程** — 距市中心距离、房东经验、房源名称关键词
5. **价格预测模型** — 线性回归 / Ridge / XGBoost 回归对比
6. **模型解释** — 特征重要性、部分依赖图
7. **业务建议** — 定价策略、收入提升建议

## 🛠 技术栈

- **数据处理**: Pandas, NumPy
- **地理分析**: GeoPandas, Folium
- **可视化**: Plotly, Matplotlib, Seaborn
- **机器学习**: Scikit-learn, XGBoost
- **环境**: Jupyter Notebook

## 📦 数据获取

从 Kaggle 下载数据集：
https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data

将 `AB_NYC_2019.csv` 放入 `data/` 目录。

## 🚀 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 下载数据集放入 data/

# 3. 运行分析
jupyter notebook notebooks/airbnb_analysis.ipynb
```
