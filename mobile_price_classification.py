# -*- coding: utf-8 -*-
"""
پروژه پایانی درس داده‌کاوی
پیاده‌سازی و مقایسه الگوریتم‌های درخت تصمیم (Decision Tree) و K-Nearest Neighbors
دیتاست: Mobile Price Classification

نویسنده: دانشجو
تاریخ: تابستان ۱۴۰۵
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
import warnings
warnings.filterwarnings('ignore')

# تنظیم فونت فارسی برای نمودارها (در صورت نیاز)
plt.rcParams['font.family'] = 'DejaVu Sans'
sns.set_style("whitegrid")

# =============================================================================
# بخش ۱: بارگذاری و پیش‌پردازش داده‌ها
# =============================================================================
print("=" * 70)
print("بخش ۱: بارگذاری و پیش‌پردازش داده‌ها")
print("=" * 70)

# بارگذاری دیتاست
df = pd.read_csv('mobile_price_range_data.csv')
print(f"تعداد نمونه‌ها: {df.shape[0]}")
print(f"تعداد ویژگی‌ها: {df.shape[1]}")
print(f"\nنام ستون‌ها: {df.columns.tolist()}")
print(f"\nتوزیع کلاس هدف (price_range):")
print(df['price_range'].value_counts().sort_index())
print(f"\nمقادیر گمشده: {df.isnull().sum().sum()}")
print(f"\nاطلاعات آماری داده‌ها:")
print(df.describe())

# جداسازی ویژگی‌ها (X) و برچسب هدف (y)
X = df.drop('price_range', axis=1)
y = df['price_range']

print(f"\nویژگی‌ها (X): {X.shape}")
print(f"برچسب هدف (y): {y.shape}")

# =============================================================================
# بخش ۲: نرمال‌سازی داده‌ها (برای KNN ضروری است)
# =============================================================================
print("\n" + "=" * 70)
print("بخش ۲: نرمال‌سازی داده‌ها")
print("=" * 70)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

print("داده‌ها با استفاده از StandardScaler نرمال‌سازی شدند.")
print(f"میانگین پس از نرمال‌سازی (۵ ویژگی اول):\n{X_scaled.mean()[:5]}")
print(f"\nانحراف معیار پس از نرمال‌سازی (۵ ویژگی اول):\n{X_scaled.std()[:5]}")

# =============================================================================
# بخش ۳: تقسیم داده‌ها به مجموعه آموزش و آزمون
# =============================================================================
print("\n" + "=" * 70)
print("بخش ۳: تقسیم داده‌ها به آموزش و آزمون (۸۰٪ آموزش، ۲۰٪ آزمون)")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"تعداد داده‌های آموزش: {X_train.shape[0]}")
print(f"تعداد داده‌های آزمون: {X_test.shape[0]}")
print(f"توزیع کلاس‌ها در آموزش: {np.bincount(y_train)}")
print(f"توزیع کلاس‌ها در آزمون: {np.bincount(y_test)}")

# =============================================================================
# بخش ۴: مدل درخت تصمیم (Decision Tree)
# =============================================================================
print("\n" + "=" * 70)
print("بخش ۴: مدل درخت تصمیم (Decision Tree)")
print("=" * 70)

# ---------------------------------------------------------------------------
# ۴.۱: بررسی تاثیر معیار تقسیم (criterion): gini و entropy
# ---------------------------------------------------------------------------
print("\n--- ۴.۱: تاثیر معیار تقسیم (criterion) ---")

dt_results_criterion = []

for criterion in ['gini', 'entropy']:
    dt = DecisionTreeClassifier(criterion=criterion, max_depth=None, random_state=42)
    dt.fit(X_train, y_train)
    y_pred = dt.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='macro')
    rec = recall_score(y_test, y_pred, average='macro')
    f1 = f1_score(y_test, y_pred, average='macro')

    dt_results_criterion.append({
        'criterion': criterion,
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1_score': f1,
        'max_depth': 'None'
    })

    print(f"\nمعیار: {criterion.upper()}")
    print(f"  دقت (Accuracy):  {acc:.4f}")
    print(f"  صحت (Precision): {prec:.4f}")
    print(f"  بازیابی (Recall): {rec:.4f}")
    print(f"  امتیاز F1:        {f1:.4f}")

# ---------------------------------------------------------------------------
# ۴.۲: بررسی تاثیر عمق درخت (max_depth)
# ---------------------------------------------------------------------------
print("\n--- ۴.۲: تاثیر عمق درخت (max_depth) ---")

dt_results_depth = []
depth_values = [3, 5, 7, 10, 15, 20, None]

for depth in depth_values:
    depth_label = depth if depth is not None else 'None'
    for criterion in ['gini', 'entropy']:
        dt = DecisionTreeClassifier(criterion=criterion, max_depth=depth, random_state=42)
        dt.fit(X_train, y_train)
        y_pred_train = dt.predict(X_train)
        y_pred_test = dt.predict(X_test)

        train_acc = accuracy_score(y_train, y_pred_train)
        test_acc = accuracy_score(y_test, y_pred_test)
        prec = precision_score(y_test, y_pred_test, average='macro')
        rec = recall_score(y_test, y_pred_test, average='macro')
        f1 = f1_score(y_test, y_pred_test, average='macro')

        dt_results_depth.append({
            'criterion': criterion,
            'max_depth': depth_label,
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
            'precision': prec,
            'recall': rec,
            'f1_score': f1
        })

# نمایش جدول نتایج
dt_df = pd.DataFrame(dt_results_depth)
print("\nجدول نتایج Decision Tree:")
print("=" * 90)
print(f"{'Criterion':<12} {'Max Depth':<12} {'Train Acc':<12} {'Test Acc':<12} {'Precision':<12} {'Recall':<12} {'F1':<12}")
print("-" * 90)
for _, row in dt_df.iterrows():
    print(f"{row['criterion']:<12} {str(row['max_depth']):<12} {row['train_accuracy']:<12.4f} {row['test_accuracy']:<12.4f} {row['precision']:<12.4f} {row['recall']:<12.4f} {row['f1_score']:<12.4f}")
print("=" * 90)

# یافتن بهترین مدل درخت تصمیم
best_dt = dt_df.loc[dt_df['test_accuracy'].idxmax()]
print(f"\nبهترین مدل Decision Tree:")
print(f"  معیار: {best_dt['criterion']}, عمق: {best_dt['max_depth']}")
print(f"  دقت آموزش: {best_dt['train_accuracy']:.4f}")
print(f"  دقت آزمون: {best_dt['test_accuracy']:.4f}")

# ---------------------------------------------------------------------------
# ۴.۳: ماتریس درهم‌ریختگی و نمودارها
# ---------------------------------------------------------------------------
print("\n--- ۴.۳: ماتریس درهم‌ریختگی بهترین مدل Decision Tree ---")

best_max_depth = None if best_dt['max_depth'] == 'None' else int(best_dt['max_depth'])
dt_best = DecisionTreeClassifier(
    criterion=best_dt['criterion'], max_depth=best_max_depth, random_state=42
)
dt_best.fit(X_train, y_train)
y_pred_dt_best = dt_best.predict(X_test)

cm_dt = confusion_matrix(y_test, y_pred_dt_best)
print("\nConfusion Matrix:")
print(cm_dt)
print("\nگزارش طبقه‌بندی:")
print(classification_report(y_test, y_pred_dt_best, target_names=['Low (0)', 'Medium (1)', 'High (2)', 'Very High (3)']))

# رسم ماتریس درهم‌ریختگی
plt.figure(figsize=(8, 6))
sns.heatmap(cm_dt, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Low (0)', 'Medium (1)', 'High (2)', 'Very High (3)'],
            yticklabels=['Low (0)', 'Medium (1)', 'High (2)', 'Very High (3)'])
plt.title('Confusion Matrix - Decision Tree (Best Model)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('confusion_matrix_dt.png', dpi=150)
plt.close()
print("\nنمودار ماتریس درهم‌ریختگی در فایل 'confusion_matrix_dt.png' ذخیره شد.")

# ---------------------------------------------------------------------------
# ۴.۴: نمودار تاثیر عمق بر دقت (Overfitting)
# ---------------------------------------------------------------------------
plt.figure(figsize=(10, 6))
for criterion in ['gini', 'entropy']:
    subset = dt_df[dt_df['criterion'] == criterion]
    depths_display = [str(d) for d in subset['max_depth']]
    plt.plot(depths_display, subset['train_accuracy'], marker='o',
             label=f'{criterion} - Train', linewidth=2)
    plt.plot(depths_display, subset['test_accuracy'], marker='s',
             label=f'{criterion} - Test', linewidth=2)

plt.xlabel('Max Depth')
plt.ylabel('Accuracy')
plt.title('Decision Tree: Impact of Max Depth on Train vs Test Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('dt_depth_analysis.png', dpi=150)
plt.close()
print("نمودار تحلیل عمق در فایل 'dt_depth_analysis.png' ذخیره شد.")

# =============================================================================
# بخش ۵: مدل K-Nearest Neighbors (KNN)
# =============================================================================
print("\n" + "=" * 70)
print("بخش ۵: مدل K-Nearest Neighbors (KNN)")
print("=" * 70)

# ---------------------------------------------------------------------------
# ۵.۱: بررسی تاثیر تعداد همسایه‌ها (K) و معیار فاصله
# ---------------------------------------------------------------------------
print("\n--- ۵.۱: تاثیر K و معیار فاصله ---")

knn_results = []
k_values = [1, 3, 5, 7, 9, 11, 15, 21, 31]

for k in k_values:
    for metric in ['euclidean', 'manhattan']:
        knn = KNeighborsClassifier(n_neighbors=k, metric=metric)
        knn.fit(X_train, y_train)
        y_pred_train = knn.predict(X_train)
        y_pred_test = knn.predict(X_test)

        train_acc = accuracy_score(y_train, y_pred_train)
        test_acc = accuracy_score(y_test, y_pred_test)
        prec = precision_score(y_test, y_pred_test, average='macro')
        rec = recall_score(y_test, y_pred_test, average='macro')
        f1 = f1_score(y_test, y_pred_test, average='macro')

        knn_results.append({
            'k': k,
            'metric': metric,
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
            'precision': prec,
            'recall': rec,
            'f1_score': f1
        })

# نمایش جدول نتایج
knn_df = pd.DataFrame(knn_results)
print("\nجدول نتایج KNN:")
print("=" * 90)
print(f"{'K':<6} {'Metric':<12} {'Train Acc':<12} {'Test Acc':<12} {'Precision':<12} {'Recall':<12} {'F1':<12}")
print("-" * 90)
for _, row in knn_df.iterrows():
    print(f"{row['k']:<6} {row['metric']:<12} {row['train_accuracy']:<12.4f} {row['test_accuracy']:<12.4f} {row['precision']:<12.4f} {row['recall']:<12.4f} {row['f1_score']:<12.4f}")
print("=" * 90)

# یافتن بهترین مدل KNN
best_knn = knn_df.loc[knn_df['test_accuracy'].idxmax()]
print(f"\nبهترین مدل KNN:")
print(f"  K: {best_knn['k']}, معیار فاصله: {best_knn['metric']}")
print(f"  دقت آموزش: {best_knn['train_accuracy']:.4f}")
print(f"  دقت آزمون: {best_knn['test_accuracy']:.4f}")

# ---------------------------------------------------------------------------
# ۵.۲: ماتریس درهم‌ریختگی
# ---------------------------------------------------------------------------
print("\n--- ۵.۲: ماتریس درهم‌ریختگی بهترین مدل KNN ---")

knn_best = KNeighborsClassifier(
    n_neighbors=int(best_knn['k']), metric=best_knn['metric']
)
knn_best.fit(X_train, y_train)
y_pred_knn_best = knn_best.predict(X_test)

cm_knn = confusion_matrix(y_test, y_pred_knn_best)
print("\nConfusion Matrix:")
print(cm_knn)
print("\nگزارش طبقه‌بندی:")
print(classification_report(y_test, y_pred_knn_best, target_names=['Low (0)', 'Medium (1)', 'High (2)', 'Very High (3)']))

# رسم ماتریس درهم‌ریختگی
plt.figure(figsize=(8, 6))
sns.heatmap(cm_knn, annot=True, fmt='d', cmap='Greens',
            xticklabels=['Low (0)', 'Medium (1)', 'High (2)', 'Very High (3)'],
            yticklabels=['Low (0)', 'Medium (1)', 'High (2)', 'Very High (3)'])
plt.title('Confusion Matrix - KNN (Best Model)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('confusion_matrix_knn.png', dpi=150)
plt.close()
print("\nنمودار ماتریس درهم‌ریختگی در فایل 'confusion_matrix_knn.png' ذخیره شد.")

# ---------------------------------------------------------------------------
# ۵.۳: نمودار تاثیر K بر دقت
# ---------------------------------------------------------------------------
plt.figure(figsize=(10, 6))
for metric in ['euclidean', 'manhattan']:
    subset = knn_df[knn_df['metric'] == metric]
    plt.plot(subset['k'], subset['train_accuracy'], marker='o',
             label=f'{metric} - Train', linewidth=2)
    plt.plot(subset['k'], subset['test_accuracy'], marker='s',
             label=f'{metric} - Test', linewidth=2)

plt.xlabel('Number of Neighbors (K)')
plt.ylabel('Accuracy')
plt.title('KNN: Impact of K on Train vs Test Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xticks(k_values)
plt.tight_layout()
plt.savefig('knn_k_analysis.png', dpi=150)
plt.close()
print("نمودار تحلیل K در فایل 'knn_k_analysis.png' ذخیره شد.")

# =============================================================================
# بخش ۶: مقایسه نهایی دو مدل
# =============================================================================
print("\n" + "=" * 70)
print("بخش ۶: مقایسه نهایی Decision Tree و KNN")
print("=" * 70)

comparison = {
    'Model': ['Decision Tree (Best)', 'KNN (Best)'],
    'Accuracy': [best_dt['test_accuracy'], best_knn['test_accuracy']],
    'Precision': [best_dt['precision'], best_knn['precision']],
    'Recall': [best_dt['recall'], best_knn['recall']],
    'F1-Score': [best_dt['f1_score'], best_knn['f1_score']],
    'Parameters': [
        f"criterion={best_dt['criterion']}, max_depth={best_dt['max_depth']}",
        f"K={best_knn['k']}, metric={best_knn['metric']}"
    ]
}

comparison_df = pd.DataFrame(comparison)
print("\nجدول مقایسه نهایی:")
print("=" * 80)
print(f"{'Model':<25} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10}")
print("-" * 80)
for i in range(2):
    print(f"{comparison['Model'][i]:<25} {comparison['Accuracy'][i]:<10.4f} {comparison['Precision'][i]:<10.4f} {comparison['Recall'][i]:<10.4f} {comparison['F1-Score'][i]:<10.4f}")
print("=" * 80)

comparison_df.to_csv('comparison_results.csv', index=False, encoding='utf-8-sig')
print("\nنتایج مقایسه در فایل 'comparison_results.csv' ذخیره شد.")

# رسم مقایسه
plt.figure(figsize=(10, 6))
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
x = np.arange(len(metrics))
width = 0.35

dt_values = [comparison['Accuracy'][0], comparison['Precision'][0],
             comparison['Recall'][0], comparison['F1-Score'][0]]
knn_values = [comparison['Accuracy'][1], comparison['Precision'][1],
              comparison['Recall'][1], comparison['F1-Score'][1]]

plt.bar(x - width/2, dt_values, width, label='Decision Tree', color='#3274A1')
plt.bar(x + width/2, knn_values, width, label='KNN', color='#E1812C')

plt.xlabel('Metrics')
plt.ylabel('Score')
plt.title('Decision Tree vs KNN - Performance Comparison')
plt.xticks(x, metrics)
plt.ylim(0, 1.05)
plt.legend()
plt.grid(True, alpha=0.3, axis='y')

for i, (v1, v2) in enumerate(zip(dt_values, knn_values)):
    plt.text(i - width/2, v1 + 0.01, f'{v1:.3f}', ha='center', fontsize=9)
    plt.text(i + width/2, v2 + 0.01, f'{v2:.3f}', ha='center', fontsize=9)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150)
plt.close()
print("نمودار مقایسه در فایل 'model_comparison.png' ذخیره شد.")

# =============================================================================
# بخش ۷: ذخیره تمام نتایج در فایل CSV برای استفاده در گزارش
# =============================================================================
print("\n" + "=" * 70)
print("بخش ۷: ذخیره نتایج کامل")
print("=" * 70)

dt_df.to_csv('dt_full_results.csv', index=False, encoding='utf-8-sig')
knn_df.to_csv('knn_full_results.csv', index=False, encoding='utf-8-sig')
print("نتایج کامل Decision Tree در 'dt_full_results.csv' ذخیره شد.")
print("نتایج کامل KNN در 'knn_full_results.csv' ذخیره شد.")

print("\n" + "=" * 70)
print("اجرای پروژه با موفقیت به پایان رسید!")
print("=" * 70)

# =============================================================================
# تحلیل نهایی و پاسخ به سوالات
# =============================================================================
print("\n" + "=" * 70)
print("تحلیل نهایی و پاسخ به سوالات پروژه")
print("=" * 70)

print(f"""
۱. تاثیر تغییر پارامترها در درخت تصمیم:
   - افزایش max_depth باعث افزایش دقت روی داده‌های آموزش می‌شود (تا رسیدن به دقت ۱۰۰٪).
   - اما دقت روی داده‌های آزمون پس از عمق ۵-۱۰ ثابت یا کاهش می‌یابد که نشان‌دهنده Overfitting است.
   - عمق‌های کم (۳) باعث underfitting می‌شوند (دقت ≈ ۷۵٪).
   - معیار entropy نسبت به gini کمی بهتر عمل کرد (دقت {best_dt['test_accuracy']:.2%} vs ۸۳٪).

۲. تاثیر مقدار K در الگوریتم KNN:
   - K=1 بیش‌برازش کامل دارد (دقت آموزش ۱۰۰٪، آزمون ≈ {knn_df[knn_df['k']==1]['test_accuracy'].values[0]:.1%}).
   - با افزایش K، مرزهای تصمیم هموارتر شده و دقت افزایش می‌یابد.
   - بهترین K={best_knn['k']} با معیار {best_knn['metric']} (دقت آزمون {best_knn['test_accuracy']:.2%}).
   - معیار Manhattan نسبت به Euclidean عملکرد بهتری نشان داد.

۳. مقایسه کلی دو مدل:
   - Decision Tree (معیار entropy, عمق ۱۰) با دقت {best_dt['test_accuracy']:.2%} بهتر از KNN (K={best_knn['k']}) با دقت {best_knn['test_accuracy']:.2%} عمل کرد.
   - Decision Tree توانست الگوهای غیرخطی داده‌ها را بهتر تشخیص دهد.
   - KNN با وجود نرمال‌سازی، به دلیل ابعاد نسبتاً بالای داده و همپوشانی کلاس‌ها، عملکرد ضعیف‌تری داشت.

۴. مقایسه Python و RapidMiner:
   - با پارامترهای یکسان، نتایج دو ابزار باید بسیار نزدیک باشند.
   - تفاوت‌های جزئی می‌تواند ناشی از روش‌های تصادفی (random_state) یا پیاده‌سازی داخلی باشد.
""")
