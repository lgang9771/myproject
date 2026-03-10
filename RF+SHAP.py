import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
import numpy as np
import shap
import os

# 设置中文字体支持（混合字体：中文用黑体，英文用新罗马）
plt.rcParams["font.family"] = ["SimHei", "Times New Roman"]  # 中文黑体，英文新罗马
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 读取Excel文件
file_path = r"F:\2CDHE_V\data.xlsx"
data = pd.read_excel(file_path)

# 创建保存SHAP依赖图的目录
shap_dependence_dir = r"F:\2CDHE_V\shap_dependence_plots"
os.makedirs(shap_dependence_dir, exist_ok=True)

# 分离目标变量和特征变量
X = data.iloc[:, 1:]  # 特征变量，取第一列以外的所有列
y = data.iloc[:, 0]  # 目标变量，取第一列

# 拆分数据集为训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 定义并训练随机森林模型
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# SHAP分析 - 使用explainer(X_test)获取解释对象
explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test)  # 获取解释对象，包含更多信息

# 计算R²值（模型拟合度）
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)

# 获取随机森林内置的特征重要性（基尼不纯度）
gini_importance = model.feature_importances_

# 计算SHAP特征重要性（取绝对值的均值）
shap_importance = np.abs(shap_values.values).mean(axis=0)

# 整合结果到数据框
feature_importance_df = pd.DataFrame({
    '特征名称': X.columns,
    '基尼重要性（Gini）': gini_importance,
    'SHAP重要性': shap_importance
}).sort_values(by='SHAP重要性', ascending=False)  # 按SHAP值降序排列

# 打印结果
print("=" * 50)
print(f"随机森林模型拟合度（R²值）: {r2:.4f}")
print("\n特征重要性对比:")
print(feature_importance_df)
print("=" * 50)

# SHAP汇总图（特征重要性+分布）
plt.figure(figsize=(10, 8))  # 调整图片大小
plt.rcParams["font.family"] = ["Times New Roman"]
plt.rcParams['axes.unicode_minus'] = False  # 确保负号正确显示
# 创建从黄色到棕色的自定义颜色映射
from matplotlib.colors import LinearSegmentedColormap

yellow_brown_cmap = LinearSegmentedColormap.from_list(
    'green_to_red',
    ['#008080', '#40E0D0', '#FFDAB9', '#FFA500', '#B22222']  # 从浅黄色到深棕色
)

shap.summary_plot(
    shap_values,
    X_test,
    feature_names=X.columns,
    plot_type='dot',  # 可选'dot'(默认)或'bar'
    max_display=20,  # 最多显示的特征数量
    show=False,
    cmap=yellow_brown_cmap  # 使用自定义颜色映射
)

plt.tight_layout()  # 自动调整布局
plt.savefig(
    r'F:\2CDHE_V\shap_summary_plot.jpg',
    dpi=900,  # 提高DPI以获得更清晰的图片
    bbox_inches='tight'  # 确保图例和标题不被裁剪
)
plt.close()

# 新增：Mean Shapley Value图（特征重要性条形图）
plt.figure(figsize=(10, 8))
sorted_indices = np.argsort(shap_importance)[::-1]  # 按SHAP值降序排列
plt.barh(range(len(sorted_indices)), shap_importance[sorted_indices], color='skyblue')
plt.yticks(range(len(sorted_indices)), [X.columns[i] for i in sorted_indices])
plt.xlabel('平均SHAP值绝对值')
plt.title('特征重要性（基于SHAP值）')

# 添加数值标签
for i, v in enumerate(shap_importance[sorted_indices]):
    plt.text(v + 0.001, i, f'{v:.4f}', va='center')

plt.tight_layout()
plt.savefig(r'F:\2CDHE_V\mean_shapley_value.jpg', dpi=300, bbox_inches='tight')
plt.close()

# ---------------------- 新增：导出SHAP依赖图原始数据到Excel ----------------------
output_excel_path = r"F:\2CDHE_V\shap_dependence_data.xlsx"
with pd.ExcelWriter(output_excel_path, engine='openpyxl') as writer:
    for feature in X.columns:
        # 获取当前特征依赖图的原始数据
        # shap.dependence_plot 内部会基于 shap_values 和 X_test 生成数据，这里通过手动构建类似逻辑获取
        # 提取特征对应的SHAP值和特征本身的值
        feature_shap_values = shap_values.values[:, X.columns.get_loc(feature)]
        feature_values = X_test[feature].values

        # 整理成DataFrame
        dependence_data = pd.DataFrame({
            f'{feature} 特征值': feature_values,
            f'{feature} SHAP值': feature_shap_values
        })

        # 写入Excel，每个特征一个工作表
        dependence_data.to_excel(writer, sheet_name=feature, index=False)

print(f'SHAP依赖图原始数据已保存到: {output_excel_path}')
print(f'SHAP汇总图已保存到: F:\2CDHE_V\shap_summary_plot.jpg')
print(f'Mean Shapley Value图已保存到: F:\2CDHE_V\mean_shapley_value.jpg')
print(f'SHAP特征依赖图已保存到: {shap_dependence_dir}')