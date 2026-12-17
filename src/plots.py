"""Общие графики для обучения, ноутбука и отчёта."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.ticker import PercentFormatter
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

PLOTS = Path(__file__).resolve().parents[1] / "assets" / "plots"
INK, BLUE, SEA, RED, GOLD = "#142E49", "#2154BC", "#00796E", "#C33E33", "#A9670C"
COLORS = ["#748598", GOLD, "#7653A7", SEA, BLUE]
SHORT = ["Базовая LR", "LR", "Лес", "LightGBM", "Ансамбль"]
NAMES = [
    "eda_churn_distribution", "eda_categorical_churn", "eda_numeric_distributions",
    "eda_correlation_heatmap", "model_comparison_metrics", "roc_pr_curves",
    "confusion_matrices", "threshold_roi_optimization", "shap_summary",
    "shap_waterfall_example", "error_analysis", "calibration_curve",
]


def setup_plot_style():
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"], "font.size": 11,
        "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlepad": 12,
        "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#BACADA", "axes.grid": True,
        "axes.axisbelow": True, "grid.color": "#DEE7EF", "legend.frameon": False,
        "legend.fontsize": 10, "axes.unicode_minus": True, "axes.formatter.useoffset": False,
    })


def save(fig, number, bottom=None):
    fig.tight_layout(rect=(0, bottom or 0, 1, 1), pad=1.1)
    fig.savefig(PLOTS / f"{number:02}_{NAMES[number-1]}.png", dpi=300,
                facecolor="white", bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def generate_eda_plots(df):
    stayed, churned = df.Churn.value_counts().reindex(["No", "Yes"])
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.barh(["Ушли", "Остались"], [churned, stayed], color=[RED, BLUE], height=.52)
    for i, n in enumerate([churned, stayed]):
        ax.text(n+100, i, f"{n:,}  ·  {n/len(df):.2%}".replace(",", " ").replace(".", ","),
                va="center", weight="bold")
    ax.set(xlim=(0, 6900), xlabel="Число клиентов", title="Распределение клиентов по статусу")
    ax.grid(axis="y", visible=False)
    save(fig, 1)

    labels = {"Month-to-month": "Помесячно", "One year": "Один год", "Two year": "Два года",
              "Fiber optic": "Оптоволокно", "No": "Нет интернета", "Electronic check": "Электронный чек",
              "Mailed check": "Бумажный чек", "Bank transfer (automatic)": "Автоплатёж со счёта",
              "Credit card (automatic)": "Автоплатёж с карты"}
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.2), gridspec_kw={"height_ratios": [3,3,4]})
    for ax, col, title in zip(axes, ["Contract", "InternetService", "PaymentMethod"],
                              ["Договор", "Доступ в интернет", "Способ оплаты"]):
        rate = df.groupby(col).ChurnNum.mean().sort_values() * 100
        ax.barh([labels.get(k,k) for k in rate.index], rate, color=[BLUE]*(len(rate)-1)+[SEA], height=.55)
        for i,v in enumerate(rate):
            ax.text(v+.7, i, f"{v:.1f}%".replace(".", ","), va="center", weight="bold")
        ax.set(title=title, xlim=(0, 53))
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.grid(axis="y", visible=False)
    axes[-1].set_xlabel("Доля ушедших внутри группы")
    save(fig, 2)

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.9))
    for ax, col, title in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"],
                              ["Стаж, мес.", "Платёж, $ в месяц", "Начисления, $"]):
        for flag, color, label in [(0, BLUE, "Остались"), (1, RED, "Ушли")]:
            sns.kdeplot(x=df.loc[df.ChurnNum == flag, col].dropna(), ax=ax, fill=True,
                        color=color, alpha=.22, label=label, cut=0)
        ax.set(xlabel=title, ylabel="Плотность" if ax is axes[0] else "")
        ax.locator_params(axis="y", nbins=4)
    axes[2].ticklabel_format(axis="y", style="sci", scilimits=(0,0))
    fig.suptitle("Распределения внутри групп", weight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2)
    save(fig, 3, .09)

    from src.features import NUMERIC_COLS
    corr = df[NUMERIC_COLS + ["ChurnNum"]].corr()
    corr.index = corr.columns = ["Возраст 65+", "Стаж", "Платёж", "Начисления", "Ср. чек",
                                 "Отн. чека", "Услуги", "Без ТП¹", "Договор²", "Автооплата", "Отток"]
    fig, ax = plt.subplots(figsize=(9, 7.4))
    ax.grid(False)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True,
                linewidths=.6, ax=ax, annot_kws={"size": 9}, cbar_kws={"shrink":.72})
    ax.set_title("Парные корреляции Пирсона")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.text(.5, .01, "¹ Оптоволокно без техподдержки      ² Индекс риска договора", ha="center")
    save(fig, 4, .045)


def evaluation_plots(names, metrics, probs, actual, winner, threshold, thresholds, rois, f1s):
    fig, axes = plt.subplots(1, 3, figsize=(10, 4), sharey=True)
    for ax, key, title in zip(axes, ["ROC-AUC", "PR-AUC", "Brier"],
                              ["ROC-AUC ↑", "AP ↑", "Brier ↓"]):
        vals = [metrics[n][key] for n in names]
        ax.barh(SHORT[::-1], vals[::-1], color=COLORS[::-1], height=.54)
        for i,v in enumerate(vals[::-1]):
            ax.text(v*1.02, i, f"{v:.4f}".replace(".", ","), va="center", fontsize=10)
        ax.set_xlim(0,max(vals)*1.43)
        ax.set_title(title)
        ax.grid(axis="y",visible=False)
        ax.locator_params(axis="x", nbins=4)
    fig.suptitle("Качество на тесте  ·  стрелка показывает лучшее направление", weight="bold")
    save(fig, 5)

    fig, (roc, pr) = plt.subplots(1, 2, figsize=(10, 5))
    for n, label, col in zip(names, SHORT, COLORS):
        x,y,_ = roc_curve(actual, probs[n])
        p,r,_ = precision_recall_curve(actual, probs[n])
        roc.plot(x,y,color=col,label=label, lw=2 if n == winner else 1.3)
        pr.plot(r,p,color=col, lw=1.6 if n == winner else 1)
    roc.plot([0,1],[0,1],ls="--",color=INK,label="База")
    pr.axhline(actual.mean(),ls="--",color=INK)
    roc.set(title="ROC", xlabel="Доля ложных тревог (FPR)", ylabel="Полнота (TPR)")
    pr.set(title="Precision–Recall", xlabel="Полнота", ylabel="Точность срабатываний")
    fig.legend(*roc.get_legend_handles_labels(), loc="lower center", ncol=6)
    save(fig, 6, .1)

    fig, axes = plt.subplots(1,3,figsize=(10,3.85))
    for ax,n,v,title in zip(axes,[names[0],winner,winner],[.5,.5,threshold],
                            ["Базовая LR", SHORT[names.index(winner)], SHORT[names.index(winner)]]):
        ax.grid(False)
        sns.heatmap(confusion_matrix(actual, probs[n]>=v), annot=True, fmt="d",
                    cmap="Blues", vmin=0, vmax=1000, cbar=False, square=True, ax=ax,
                    annot_kws={"size":16,"weight":"bold"}, xticklabels=["Остался","Ушёл"],
                    yticklabels=["Остался","Ушёл"] if ax is axes[0] else False)
        ax.set(xlabel="Прогноз", ylabel="Факт" if ax is axes[0] else "")
        ax.set_title(f"{title}  ·  {v:.2f}".replace(".",","))
        ax.tick_params(axis="y", rotation=0)
    save(fig, 7)

    fig, axes = plt.subplots(2, 1, figsize=(8.7,5.6), sharex=True)
    for ax,vals,label,col in zip(axes,[np.array(rois)/1000,f1s],["Выгода, тыс. $","F1"],[BLUE,SEA]):
        ax.plot(thresholds, vals, color=col, lw=2.5)
        j = np.argmax(vals)
        ax.axvline(thresholds[j], color=col, ls="--", label=f"Максимум при {thresholds[j]:.2f}".replace(".",","))
        ax.axvline(.5, color=INK, ls=":", label="Порог 0,50")
        ax.scatter(thresholds[j],vals[j],color=col,zorder=4)
        ax.legend(loc="lower left")
        ax.set_ylabel(label)
    axes[0].set_title("Выбор порога на OOF-прогнозах")
    axes[-1].set_xlabel("Порог вероятности оттока")
    save(fig, 8)

    fig, ax = plt.subplots(figsize=(8,5))
    for n, label, col in zip(names[1:], SHORT[1:], COLORS[1:]):
        y,x = calibration_curve(actual, probs[n], n_bins=10, strategy="quantile")
        ax.plot(x,y,"o-",color=col,ms=4,label=f"{label}  ·  {metrics[n]['Brier']:.4f}".replace(".",","))
    ax.plot([0,1],[0,1],ls="--",color=INK,label="Идеальная линия")
    ax.set(title="Калибровка на тесте по десяти группам риска",xlabel="Средний прогноз",
           ylabel="Фактическая доля оттока")
    ax.legend(loc="upper left", title="Модель  ·  Brier")
    save(fig, 12)


def explanation_plots(shap_vals, labels, probabilities, errors):
    idx = int(np.argmax(probabilities))
    for num, vals, count, title in [
        (9, np.abs(shap_vals).mean(axis=0), 12, "Средний модуль вклада на тесте"),
        (10, shap_vals[idx], 10, f"Клиент №{idx} в тесте  ·  риск {probabilities[idx]:.1%}".replace(".",",")),
    ]:
        fig, ax = plt.subplots(figsize=(9,5.6))
        ids = np.argsort(abs(vals))[-count:]
        names = [labels[i].replace("Fiber optic","оптоволокно").replace("Electronic check","эл. чек")
                 .replace(": No",": нет").replace(": Yes",": да") for i in ids]
        ax.barh(names, vals[ids], color=[BLUE if num==9 else RED if v>0 else SEA for v in vals[ids]],height=.65)
        ax.axvline(0,color=INK,lw=1)
        ax.grid(axis="y",visible=False)
        ax.set_title(title)
        ax.set_xlabel("Среднее |SHAP|, усл. ед." if num==9 else "Вклад, усл. ед.    ← снижение риска     рост риска →")
        save(fig, num)
    fig, axes = plt.subplots(1,2,figsize=(9,4.4))
    groups = errors.Outcome.str[:2]
    for ax,key,title in zip(axes,["tenure","MonthlyCharges"],["Стаж, мес.","Платёж, $ в месяц"]):
        order=["TN","TP","FP","FN"]
        ax.boxplot([errors.loc[groups==k,key] for k in order],patch_artist=True,
                   boxprops={"facecolor":"#BDD7F9","edgecolor":BLUE},medianprops={"color":INK,"lw":2},
                   flierprops={"markersize":3,"alpha":.4})
        ax.set_xticks(range(1,5),order)
        ax.set(ylabel=title, xlabel="Исход классификации")
        ax.grid(axis="x",visible=False)
    fig.suptitle("Верные прогнозы (TN, TP) и ошибки (FP, FN)", weight="bold")
    save(fig,11)
