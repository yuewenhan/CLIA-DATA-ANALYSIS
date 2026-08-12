import streamlit as st
import pandas as pd
import numpy as np
import io
from itertools import combinations
from sklearn.metrics import roc_auc_score, roc_curve
from joblib import Parallel, delayed
import multiprocessing

# 1. 页面基本配置
st.set_page_config(page_title="IVD 研发加权与分析平台", layout="wide")
st.title("🔬 IVD 研发多指标分析与加权寻优平台")

# 2. 核心分析函数：计算单个评分的各项指标
def calculate_metrics(y, scores):
    auc = roc_auc_score(y, scores)
    fpr, tpr, thresholds = roc_curve(y, scores)
    youden_index = tpr - fpr
    best_index = np.argmax(youden_index)
    cutoff = thresholds[best_index]
    sensitivity = tpr[best_index]
    specificity = 1 - fpr[best_index]
    predictions = (scores >= cutoff).astype(int)
    accuracy = np.mean(predictions == y)
    return {
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "Accuracy": accuracy,
        "Cutoff": cutoff,
        "AUC": auc
    }

# 3. 动态生成 k 元权重组合（支持步长调节和多组别加权）
def generate_weights(k, step=0.1):
    steps_int = int(round(1.0 / step))
    def get_w(n, remaining):
        if n == 1:
            yield (remaining,)
            return
        for i in range(remaining + 1):
            for w in get_w(n - 1, remaining - i):
                yield (i,) + w
    for w_tuple in get_w(k, steps_int):
        yield tuple(round(x * step, 10) for x in w_tuple)

# 4. 数据归一化函数 (Min-Max Scale)
def min_max_scale(series):
    min_val = series.min()
    max_val = series.max()
    if max_val == min_val:
        return series * 0  # 避免分母为0
    return (series - min_val) / (max_val - min_val)

# 5. 侧边栏：数据录入
st.sidebar.header("📂 1. 数据录入")
data_source = st.sidebar.radio("选择数据源方式", ["上传 Excel 文件", "文本直接粘贴"])
df = None

if data_source == "上传 Excel 文件":
    uploaded_file = st.sidebar.file_uploader("上传 Excel", type=["xlsx"])
    if uploaded_file:
        df = pd.read_excel(uploaded_file)
else:
    st.sidebar.info("请在 Excel 中复制区域，直接粘贴到下方框内")
    text_data = st.sidebar.text_area("在此粘贴数据 (Tab分割):", height=200)
    if text_data:
        try:
            df = pd.read_csv(io.StringIO(text_data), sep='\t')
        except Exception as e:
            st.error(f"数据读取失败: {e}")

# 6. 主逻辑区
if df is not None:
    y_true = df.iloc[:, 1].values
    exp_cols = df.columns[2:].tolist()
    
    # 侧边栏：功能选择
    st.sidebar.header("⚙️ 2. 功能模块选择")
    mode = st.sidebar.radio("选择分析模式", ["ROC 批量分析", "多组别加权分析"])

    # 模式一：ROC 批量分析（格式保持不变）
    if mode == "ROC 批量分析":
        st.subheader("📊 单项 EXP - ROC 批量分析结果")
        results = []
        for col in exp_cols:
            metrics = calculate_metrics(y_true, df[col].values)
            results.append({
                "类型": "Single EXP",
                "组合": col,
                "Sensitivity": metrics["Sensitivity"],
                "Specificity": metrics["Specificity"],
                "符合率": metrics["Accuracy"],
                "Cutoff": metrics["Cutoff"],
                "AUC": metrics["AUC"]
            })
        
        res_df = pd.DataFrame(results).sort_values("AUC", ascending=False).reset_index(drop=True)
        res_df.insert(0, "Rank", range(1, len(res_df) + 1))
        
        st.dataframe(res_df, use_container_width=True)
        
        # 结果导出
        buf = io.BytesIO()
        res_df.to_excel(buf, index=False)
        st.sidebar.download_button("📥 下载单项分析报表", buf.getvalue(), "Single_EXP_Result.xlsx")

    # 模式二：多组别加权分析（支持多核并行、步长、组别数自定义及归一化选项）
    elif mode == "多组别加权分析":
        st.subheader("⚖️ 多组别加权寻优分析 (Parallel)")
        
        # 参数调整面板
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            k_combo = st.selectbox("组合组别数 (k)", [2, 3, 4], index=0, help="选择每次参与加权组合的EXP数量")
        with c2:
            step = st.slider("权重步长", 0.05, 0.5, 0.1, 0.05)
        with c3:
            top_n = st.number_input("展示前几名 (Top N)", min_value=1, max_value=20, value=5)
        with c4:
            use_norm = st.checkbox("启用数据归一化 (建议开启)", value=True, help="消除不同通道间量纲/量级差异的影响")

        if len(exp_cols) < k_combo:
            st.error(f"当前可用的 EXP 列数({len(exp_cols)})小于您选择的组合数({k_combo})，请检查您的数据表格结构！")
        else:
            if st.button("🚀 开始多核加权寻优计算", type="primary"):
                weight_list = list(generate_weights(k_combo, step))
                combinations_k = list(combinations(exp_cols, k_combo))
                
                # 多核并行配置
                cpu_count = multiprocessing.cpu_count()
                n_jobs = max(1, cpu_count - 1)
                
                # 预先处理数据（若勾选归一化，则对各EXP列做 Min-Max 缩放）
                processed_df = df.copy()
                if use_norm:
                    for col in exp_cols:
                        processed_df[col] = min_max_scale(processed_df[col])

                # 定义单个组合的寻优计算函数（供 joblib 调用）
                def analyze_combination_task(combo):
                    x_matrix = [processed_df[col].values for col in combo]
                    best_auc = -np.inf
                    best_res = None
                    for weights in weight_list:
                        # 矩阵加权求和计算综合 Score
                        scores = sum(w * x for w, x in zip(weights, x_matrix))
                        metrics = calculate_metrics(y_true, scores)
                        if metrics["AUC"] > best_auc:
                            best_auc = metrics["AUC"]
                            weight_str = " : ".join([f"{w:.1f}" for w in weights])
                            best_res = {
                                "类型": f"{k_combo}-EXP Weighted",
                                "组合": " + ".join(combo),
                                "权重": weight_str,
                                "Sensitivity": metrics["Sensitivity"],
                                "Specificity": metrics["Specificity"],
                                "符合率": metrics["Accuracy"],
                                "Cutoff": metrics["Cutoff"],
                                "AUC": metrics["AUC"]
                            }
                    return best_res

                # 执行多核并行计算
                with st.spinner(f"正在调用 {n_jobs} 个 CPU 核心并行计算共 {len(combinations_k)} 种组合..."):
                    weighted_results = Parallel(n_jobs=n_jobs, backend="loky")(
                        delayed(analyze_combination_task)(combo) for combo in combinations_k
                    )
                
                # 整理输出
                weighted_df = pd.DataFrame(weighted_results).sort_values("AUC", ascending=False).reset_index(drop=True)
                top_df = weighted_df.head(top_n).copy()
                top_df.insert(0, "Rank", range(1, len(top_df) + 1))
                
                st.success("🎉 加权寻优计算完成！")
                st.markdown(f"**Top {top_n} 最佳加权组合结果：**")
                st.dataframe(top_df, use_container_width=True)
                
                # 完整结果下载
                excel_buf = io.BytesIO()
                with pd.ExcelWriter(excel_buf, engine='openpyxl') as writer:
                    weighted_df.to_excel(writer, sheet_name="All_Combinations", index=False)
                    top_df.to_excel(writer, sheet_name=f"Top_{top_n}_Results", index=False)
                
                st.sidebar.download_button("📥 下载加权分析完整报表", excel_buf.getvalue(), "Weighted_Analysis_Summary.xlsx")
else:
    st.info("👋 请在左侧选择数据源并上传或粘贴数据，以启动分析平台。")