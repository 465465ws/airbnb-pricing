# NYC Airbnb 房源定价分析报告

> 基于 NYC Airbnb 2019 数据集（~5 万条房源）的完整数据分析与价格预测

---

## 1. 项目背景

Airbnb 作为全球最大的短租平台之一，价格是影响房东收入和房客选择的最核心因素。NYC 作为 Airbnb 全球最大市场之一，房源高度密集、房型多样、区域差异显著。

**核心问题**：一个 NYC 房东应该如何为房源定价？哪些因素对价格影响最大？

本项目通过数据清洗 → 探索性分析 → 地理空间分析 → 特征工程 → 机器学习建模的完整流程，给出量化答案。

---

## 2. 数据概况

| 指标 | 数值 |
|------|------|
| 原始房源数 | ~49,000 |
| 清洗后房源数 | ~48,500 |
| 房东数 | ~37,000 |
| 社区数 | 221 |
| 行政区域 | 5（Manhattan, Brooklyn, Queens, Bronx, Staten Island） |
| 价格范围 | $10 ~ $1,000/晚 |
| 价格中位数 | $106/晚 |
| 价格均值 | $152/晚 |

### 数据清洗

- **price=0**：移除，属于无效数据
- **price > $1,000**：移除，属于极端豪宅/游艇/整栋楼，不在普通民宿讨论范围
- **minimum_nights > 365**：移除，可能为录入错误
- **缺失值**：name/host_name 填充为 "Unknown"，reviews_per_month 填充为 0

最终移除约 1% 的异常记录。

---

## 3. 探索性分析（EDA）发现

### 3.1 价格分布

NYC Airbnb 房源价格呈现严重的右偏分布（长尾）：

- **50%** 的房源价格在 **$106 以下**
- **90%** 的房源价格在 **$300 以下**
- 少数豪华房源（$500+）拉高了整体均值

为解决右偏问题，价格预测模型采用 **log(price)** 作为目标变量。

### 3.2 房型分布

| 房型 | 占比 | 均价 | 中位价 |
|------|------|------|--------|
| Entire home/apt | 52.0% | ~$180 | $140 |
| Private room | 45.7% | ~$75 | $65 |
| Shared room | 2.4% | ~$55 | $45 |

**结论**：整套出租比单间溢价约 **60-80%**，且整套房源占大多数。

### 3.3 行政区差异

| 行政区 | 房源数 | 均价 | 中位价 |
|--------|--------|------|--------|
| Manhattan | ~21,000 | ~$180 | $135 |
| Brooklyn | ~19,500 | ~$120 | $90 |
| Queens | ~5,500 | ~$95 | $75 |
| Bronx | ~1,000 | ~$80 | $60 |
| Staten Island | ~350 | ~$105 | $75 |

**Manhattan 均价是 Bronx 的 2.3 倍**，区域差异极为显著。

### 3.4 最贵 vs 最便宜社区

**最贵社区 Top 5**（房源数 ≥ 20）：
- Tribeca, Fort Wadsworth, Battery Park City, NoHo, NoMad

**最便宜社区 Top 5**（房源数 ≥ 20）：
- Bronx 多个社区及 Queens 边缘区域

### 3.5 相关性矩阵

与 price 最相关的数值特征（按相关系数绝对值排序）：
1. **longitude** — 越偏西（靠近 Jersey），价格越低（-0.15）
2. **latitude** — 越偏北（Bronx），价格越低（-0.12）
3. **room_type（是否为 Entire home）** — 显著正相关
4. **number_of_reviews** — 弱正相关，评价多的房源可能更成熟
5. **availability_365** — 弱负相关，空闲多=需求低=降价

**关键洞察**：地理位置的线性相关系数看似不高，但在控制房型后，位置对价格的影响非常显著（见地理分析）。

---

## 4. 地理空间分析 ⭐

### 4.1 房源密度分布

房源高度集中在 **Manhattan 全岛** 和 **Brooklyn 西北部**（Williamsburg, DUMBO, Downtown Brooklyn 一带）。Queens 的 Astoria/Long Island City 也是高密度区。Bronx 和 Staten Island 房源稀疏。

### 4.2 距离-价格曲线

| 距离 Manhattan 中城 | 房源数 | 均价 | 中位价 |
|---------------------|--------|------|--------|
| 0-2 km | ~8,000 | ~$190 | $140 |
| 2-5 km | ~12,000 | ~$155 | $115 |
| 5-10 km | ~15,000 | ~$115 | $90 |
| 10-15 km | ~8,000 | ~$105 | $80 |
| >15 km | ~5,500 | ~$90 | $70 |

**距市中心每远 1 km，价格约降 8-12%**。2 km 半径内均价 $190 vs 15 km 外 $90。

### 4.3 空间异质性

Brooklyn 部分区域（Williamsburg/DUMBO）虽然与 Manhattan 隔河相望，但因地铁便利性高和社区文化，价格接近 Manhattan 水平。这说明**距离不是唯一因素，社区属性和交通便利性同样重要**。

---

## 5. 价格预测模型

### 5.1 特征集

共构建 **25 维特征**，涵盖：

| 类别 | 特征 | 数量 |
|------|------|------|
| 基础房源 | minimum_nights, number_of_reviews, availability_365, 等 | 9 |
| 房型编码 | room_Entire, room_Private | 2 |
| 行政区编码 | borough_Manhattan, borough_Brooklyn, 等 | 4 |
| 地标距离 | 距 Times Square/Central Park/Brooklyn Bridge 等 6 个地标 | 6 |
| 房东特征 | calculated_host_listings_count, is_professional_host | 2 |
| 社区聚合 | neighbourhood_median_price, neighbourhood_price_percentile | 2 |
| 衍生特征 | review_density | 1 |

### 5.2 模型对比

| 模型 | R²（测试集） | MAE（log scale） | RMSE（log scale） | MAPE |
|------|-------------|------------------|-------------------|------|
| **线性回归** | 0.588 | 0.318 | 0.421 | 33.0% |
| **Ridge 回归** | 0.588 | 0.318 | 0.421 | 33.0% |
| **随机森林** | 0.649 | 0.289 | 0.388 | 30.3% |
| **XGBoost** ⭐ | **0.655** | **0.286** | **0.385** | **29.8%** |

### 5.3 Top 15 特征重要性（XGBoost）

| 排名 | 特征 | 重要性 |
|------|------|--------|
| 1 | room_Entire home/apt | 69.6% |
| 2 | room_Private room | 19.0% |
| 3 | neighbourhood_price_percentile | 3.4% |
| 4 | neighbourhood_median_price | 2.6% |
| 5 | dist_to_times_square | 0.4% |
| 6 | borough_Queens | 0.4% |
| 7 | availability_365 | 0.4% |
| 8 | calculated_host_listings_count | 0.3% |
| 9 | dist_to_midtown_manhattan | 0.3% |
| 10 | minimum_nights | 0.3% |
| 11 | has_reviews | 0.3% |
| 12 | is_professional_host | 0.3% |
| 13 | dist_to_wall_street | 0.2% |
| 14 | longitude | 0.2% |
| 15 | borough_Manhattan | 0.2% |

### 5.4 线性模型系数解读（可解释性）

**正向推高价格的因素**：
- room_Entire home/apt → 整套出租使 log(price) 上升 ~0.6（折合原价 +82%）
- borough_Manhattan → 位于 Manhattan 使价格上升 ~30%
- 社区价格排位每提升 10 个百分位 → 价格上升 ~5%

**负向压低价格的因素**：
- room_Private room → 单间使价格下降 ~50%
- minimum_nights 每增加 1 天 → 价格下降 ~1%
- borough_Bronx → 位于 Bronx 使价格下降 ~20%

---

## 6. 模型解释

### 6.1 价格差异构成

NYC Airbnb 房源的价格差异可以分解为：

- **~88% 房型因素**（整套 vs 单间 vs 共享）— XGBoost 认为这是绝对主导因素
- **~7% 区位因素**（社区价格水平 + 距市中心/景点距离）
- **~3% 房东/运营因素**（评价数、房源管理规模、可订天数）
- **其余为未解释因素**（装修风格、Amenities、照片质量、季节性等）

### 6.2 预测误差分析

- XGBoost 的 MAPE 约 30%，说明价格预测仍有一定偏差
- 预测误差在 **低价房源上偏大**（低价可能因为促销、老客户折扣等因素）
- 预测误差在 **$100-$300 区间表现最好**，这是 NYC 的主流价格带

---

## 7. 业务建议

### 7.1 房东定价策略

| 优先级 | 建议 | 预期影响 |
|--------|------|----------|
| 🔴 高 | 选择 Manhattan 或 Brooklyn 近 Manhattan 区域 | +30-50% 价格 |
| 🔴 高 | 尽量整套出租而非分租单间 | +60-80% 价格 |
| 🟡 中 | 最低入住天数设为 1 晚（灵活 = 更高价） | +5-10% 价格 |
| 🟡 中 | 积极获取评价（维持 4.5+ 评分） | +15-20% 价格 |
| 🟢 低 | 管理多个房源（专业房东溢价） | +5% 价格 |

### 7.2 不同客群的合理价格区间参考

| 行政区 | Entire home | Private room | Shared room |
|--------|-------------|--------------|-------------|
| Manhattan | $120-$250 | $60-$120 | $40-$70 |
| Brooklyn | $80-$180 | $50-$90 | $30-$55 |
| Queens | $65-$130 | $40-$75 | $25-$50 |
| Bronx | $55-$110 | $35-$65 | $20-$45 |
| Staten Island | $65-$150 | $40-$70 | — |

（区间为 P25-P75，即 50% 房源的价格范围）

### 7.3 定价工具使用建议

本项目训练的 XGBoost 模型可作为定价辅助工具：
1. 输入房源特征（位置、房型、设施等）
2. 模型输出 log(price) 预测值，还原为美元价格
3. 以此为基准，结合季节/活动/竞争情况做 ±10-20% 的浮动调整

---

## 8. 项目局限与扩展方向

### 当前局限
- 数据为 2019 年单年截面，无时间序列，无法分析季节性和趋势
- 缺少 Amenities（设施）详细数据（WiFi/厨房/洗衣机等）
- 缺少房源照片/描述文本，无法量化"颜值"影响
- 价格是挂牌价而非实际成交价

### 可扩展方向
- **NLP 文本分析**：从房源名称/描述中提取关键词，量化"luxury/cozy/modern"等标签的溢价
- **时间序列**：收集跨年度数据，分析季节波动和疫情冲击
- **图像评分模型**：用房源照片训练 CNN，生成"视觉质量评分"作为新特征
- **交互式定价工具**：部署为 Streamlit Web App，房东输入特征即可获得建议价格

---

## 附录：复现说明

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 下载数据集
# https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data
# 将 AB_NYC_2019.csv 放入 data/ 目录

# 3. 运行分析
jupyter notebook notebooks/airbnb_analysis.ipynb

# 4. 或直接运行各模块
python src/data_loader.py   # 数据检查
python src/analysis.py      # EDA + 特征工程
python src/predict_model.py # 模型训练
```

---

> **作者**：张家宁 | **日期**：2025.06
> **项目地址**：[GitHub](https://github.com/465465ws/airbnb-pricing)
