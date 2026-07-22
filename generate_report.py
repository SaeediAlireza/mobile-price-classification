# -*- coding: utf-8 -*-
"""
تولید گزارش Word پروژه داده‌کاوی
"""

from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
import pandas as pd
import os

doc = Document()

# تنظیم استایل
style = doc.styles['Normal']
font = style.font
font.name = 'B Nazanin'
font.size = Pt(12)

# ============= صفحه عنوان =============
doc.add_paragraph()
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title.add_run('گزارش پروژه پایانی درس داده‌کاوی')
run.font.size = Pt(20)
run.bold = True

doc.add_paragraph()
subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = subtitle.add_run('پیاده‌سازی و مقایسه الگوریتم‌های درخت تصمیم (Decision Tree) و K-نزدیکترین همسایه (KNN)')
run.font.size = Pt(14)

doc.add_paragraph()
info = doc.add_paragraph()
info.alignment = WD_ALIGN_PARAGRAPH.CENTER
info.add_run('دیتاست: Mobile Price Classification').font.size = Pt(12)

doc.add_paragraph()
info = doc.add_paragraph()
info.alignment = WD_ALIGN_PARAGRAPH.CENTER
info.add_run('نیمسال دوم ۱۴۰۵-۱۴۰۴').font.size = Pt(12)

doc.add_page_break()

# ============= بخش ۱: مقدمه =============
doc.add_heading('۱. مقدمه و معرفی پروژه', level=1)

doc.add_paragraph(
    'در این پروژه، هدف پیاده‌سازی و مقایسه دو الگوریتم طبقه‌بندی پایه در حوزه داده‌کاوی، '
    'یعنی درخت تصمیم (Decision Tree) و K-نزدیکترین همسایه (KNN) بر روی دیتاست '
    'دسته‌بندی قیمت موبایل (Mobile Price Classification) است. '
    'در این راستا، پارامترهای مختلف هر مدل تنظیم شده و نتایج حاصل از نظر '
    'معیارهای مختلف ارزیابی (دقت، صحت، بازیابی و امتیاز F1) بررسی و مقایسه می‌شوند.'
)

# ============= بخش ۲: معرفی دیتاست =============
doc.add_heading('۲. معرفی دیتاست', level=1)

doc.add_paragraph(
    'دیتاست Mobile Price Classification شامل ۲۰۰۰ نمونه و ۲۱ ستون است که از Kaggle دریافت شده است. '
    '۲۰ ویژگی عددی و باینری به عنوان ورودی و یک ستون price_range به عنوان هدف (دارای ۴ کلاس: '
    'Low=0, Medium=1, High=2, Very High=3) وجود دارد.'
)

doc.add_heading('۲.۱ ویژگی‌های دیتاست', level=2)

df = pd.read_csv('mobile_price_range_data.csv')
columns_desc = {
    'battery_power': 'توان باتری (mAh)',
    'blue': 'داشتن بلوتوث (۰ یا ۱)',
    'clock_speed': 'سرعت پردازنده (GHz)',
    'dual_sim': 'پشتیبانی از دو سیم‌کارت (۰ یا ۱)',
    'fc': 'دوربین جلو (مگاپیکسل)',
    'four_g': 'پشتیبانی از 4G (۰ یا ۱)',
    'int_memory': 'حافظه داخلی (GB)',
    'm_dep': 'عمق موبایل (cm)',
    'mobile_wt': 'وزن موبایل (g)',
    'n_cores': 'تعداد هسته‌های پردازنده',
    'pc': 'دوربین اصلی (مگاپیکسل)',
    'px_height': 'ارتفاع پیکسلی صفحه نمایش',
    'px_width': 'عرض پیکسلی صفحه نمایش',
    'ram': 'حافظه RAM (MB)',
    'sc_h': 'ارتفاع صفحه نمایش (cm)',
    'sc_w': 'عرض صفحه نمایش (cm)',
    'talk_time': 'زمان مکالمه (ساعت)',
    'three_g': 'پشتیبانی از 3G (۰ یا ۱)',
    'touch_screen': 'صفحه لمسی (۰ یا ۱)',
    'wifi': 'WiFi (۰ یا ۱)',
}

table = doc.add_table(rows=len(columns_desc)+1, cols=3)
table.style = 'Light Grid Accent 1'
table.alignment = WD_TABLE_ALIGNMENT.CENTER

hdr = table.rows[0].cells
hdr[0].text = 'ردیف'
hdr[1].text = 'نام ویژگی'
hdr[2].text = 'توضیح'

for i, (col, desc) in enumerate(columns_desc.items(), 1):
    row = table.rows[i]
    row.cells[0].text = str(i)
    row.cells[1].text = col
    row.cells[2].text = desc

doc.add_paragraph()

doc.add_paragraph(
    f'تعداد کلاس‌های هدف: ۴ کلاس (0 تا 3)\n'
    f'تعداد نمونه در هر کلاس: ۵۰۰ نمونه (دیتاست متوازن)\n'
    f'تعداد کل نمونه‌ها: {df.shape[0]}\n'
    f'مقادیر گمشده: ۰\n'
    f'نوع ویژگی‌ها: عددی (پیوسته و گسسته) و باینری'
)

# ============= بخش ۳: پیش‌پردازش =============
doc.add_heading('۳. پیش‌پردازش داده‌ها', level=1)

doc.add_paragraph(
    'مراحل پیش‌پردازش انجام شده:\n'
    '۱. بررسی و عدم وجود داده‌های گمشده\n'
    '۲. نرمال‌سازی داده‌ها با استفاده از Z-score Normalization (StandardScaler) '
    'به دلیل حساسیت الگوریتم KNN به مقیاس ویژگی‌ها\n'
    '۳. تقسیم داده‌ها به دو بخش آموزش (۸۰٪) و آزمون (۲۰٪) با استفاده از '
    'Stratified Sampling برای حفظ توزیع کلاس‌ها'
)

doc.add_paragraph(
    f'تعداد داده‌های آموزش: ۱۶۰۰\n'
    f'تعداد داده‌های آزمون: ۴۰۰\n'
    f'توزیع کلاس‌ها در هر بخش: ۴۰۰ نمونه از هر کلاس در آموزش و ۱۰۰ نمونه از هر کلاس در آزمون'
)

# ============= بخش ۴: درخت تصمیم =============
doc.add_heading('۴. مدل درخت تصمیم (Decision Tree)', level=1)

doc.add_heading('۴.۱ پارامترهای بررسی شده', level=2)
doc.add_paragraph(
    '• معیار تقسیم (criterion): gini و entropy\n'
    '• عمق درخت (max_depth): 3, 5, 7, 10, 15, 20, None (نامحدود)'
)

doc.add_heading('۴.۲ نتایج', level=2)

# خواندن نتایج
dt_results = pd.read_csv('dt_full_results.csv')

table = doc.add_table(rows=len(dt_results)+1, cols=6)
table.style = 'Light Grid Accent 1'
table.alignment = WD_TABLE_ALIGNMENT.CENTER

hdr = table.rows[0].cells
headers = ['Criterion', 'Max Depth', 'Train Acc', 'Test Acc', 'Precision', 'F1']
for j, h in enumerate(headers):
    hdr[j].text = h

for i, row in dt_results.iterrows():
    cells = table.rows[i+1].cells
    cells[0].text = row['criterion']
    cells[1].text = str(row['max_depth'])
    cells[2].text = f"{row['train_accuracy']:.4f}"
    cells[3].text = f"{row['test_accuracy']:.4f}"
    cells[4].text = f"{row['precision']:.4f}"
    cells[5].text = f"{row['f1_score']:.4f}"

doc.add_paragraph()

best_dt = dt_results.loc[dt_results['test_accuracy'].idxmax()]
doc.add_paragraph(
    f'بهترین مدل Decision Tree:\n'
    f'• معیار: {best_dt["criterion"]}\n'
    f'• max_depth: {best_dt["max_depth"]}\n'
    f'• دقت آموزش: {best_dt["train_accuracy"]:.4f}\n'
    f'• دقت آزمون: {best_dt["test_accuracy"]:.4f}\n'
    f'• F1-Score: {best_dt["f1_score"]:.4f}'
)

doc.add_heading('۴.۳ ماتریس درهم‌ریختگی', level=2)
if os.path.exists('confusion_matrix_dt.png'):
    doc.add_picture('confusion_matrix_dt.png', width=Inches(4.5))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_paragraph(
    'ماتریس درهم‌ریختگی بهترین مدل Decision Tree (entropy, max_depth=10):\n'
    '• کلاس Low (0): 97 پیش‌بینی صحیح از 100\n'
    '• کلاس Medium (1): 79 پیش‌بینی صحیح از 100 (بیشترین خطا)\n'
    '• کلاس High (2): 80 پیش‌بینی صحیح از 100\n'
    '• کلاس Very High (3): 94 پیش‌بینی صحیح از 100\n'
    'بیشترین خطا بین کلاس‌های Medium و High رخ داده است که نشان‌دهنده همپوشانی این دو کلاس است.'
)

doc.add_heading('۴.۴ تحلیل تاثیر عمق بر Overfitting', level=2)
if os.path.exists('dt_depth_analysis.png'):
    doc.add_picture('dt_depth_analysis.png', width=Inches(5))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_paragraph(
    'با افزایش max_depth، دقت روی داده‌های آموزش به سرعت به ۱۰۰٪ می‌رسد. '
    'اما دقت روی داده‌های آزمون پس از max_depth=5 تا 10 تقریباً ثابت مانده و سپس کاهش می‌یابد. '
    'این پدیده نشان‌دهنده Overfitting است: مدل با عمق زیاد، نویز داده‌های آموزش را نیز یاد می‌گیرد '
    'و توانایی تعمیم‌دهی آن کاهش می‌یابد. بهترین عمق برای این دیتاست حدود ۵ تا ۱۰ است.'
)

# ============= بخش ۵: KNN =============
doc.add_heading('۵. مدل K-Nearest Neighbors (KNN)', level=1)

doc.add_heading('۵.۱ پارامترهای بررسی شده', level=2)
doc.add_paragraph(
    '• تعداد همسایه‌ها (K): 1, 3, 5, 7, 9, 11, 15, 21, 31\n'
    '• معیار فاصله (metric): Euclidean و Manhattan'
)

doc.add_heading('۵.۲ نتایج', level=2)

knn_results = pd.read_csv('knn_full_results.csv')

table = doc.add_table(rows=len(knn_results)+1, cols=6)
table.style = 'Light Grid Accent 1'
table.alignment = WD_TABLE_ALIGNMENT.CENTER

hdr = table.rows[0].cells
headers = ['K', 'Metric', 'Train Acc', 'Test Acc', 'Precision', 'F1']
for j, h in enumerate(headers):
    hdr[j].text = h

for i, row in knn_results.iterrows():
    cells = table.rows[i+1].cells
    cells[0].text = str(int(row['k']))
    cells[1].text = row['metric']
    cells[2].text = f"{row['train_accuracy']:.4f}"
    cells[3].text = f"{row['test_accuracy']:.4f}"
    cells[4].text = f"{row['precision']:.4f}"
    cells[5].text = f"{row['f1_score']:.4f}"

doc.add_paragraph()

best_knn = knn_results.loc[knn_results['test_accuracy'].idxmax()]
doc.add_paragraph(
    f'بهترین مدل KNN:\n'
    f'• K: {int(best_knn["k"])}\n'
    f'• معیار فاصله: {best_knn["metric"]}\n'
    f'• دقت آموزش: {best_knn["train_accuracy"]:.4f}\n'
    f'• دقت آزمون: {best_knn["test_accuracy"]:.4f}\n'
    f'• F1-Score: {best_knn["f1_score"]:.4f}'
)

doc.add_heading('۵.۳ ماتریس درهم‌ریختگی', level=2)
if os.path.exists('confusion_matrix_knn.png'):
    doc.add_picture('confusion_matrix_knn.png', width=Inches(4.5))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_paragraph(
    f'ماتریس درهم‌ریختگی بهترین مدل KNN (K=31, Manhattan):\n'
    '• کلاس Low (0): 85 پیش‌بینی صحیح\n'
    '• کلاس Medium (1): 63 پیش‌بینی صحیح\n'
    '• کلاس High (2): 65 پیش‌بینی صحیح\n'
    '• کلاس Very High (3): 77 پیش‌بینی صحیح\n'
    'خطاهای بیشتری نسبت به Decision Tree مشاهده می‌شود که دلیل آن همپوشانی زیاد '
    'بین کلاس‌ها در فضای ویژگی و تاثیر "نفرین ابعاد" است.'
)

doc.add_heading('۵.۴ تحلیل تاثیر K', level=2)
if os.path.exists('knn_k_analysis.png'):
    doc.add_picture('knn_k_analysis.png', width=Inches(5))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_paragraph(
    '• K=1: دقت آموزش ۱۰۰٪ و دقت آزمون حدود ۴۴٪ ← Overfitting شدید\n'
    '• با افزایش K تا ۳۱، دقت آزمون به ۷۲.۵٪ افزایش یافت (بهترین حالت).\n'
    '• رابطه مستقیمی بین افزایش K و بهبود دقت آزمون مشاهده می‌شود.\n'
    '• معیار Manhattan در Kهای بزرگ، عملکرد بهتری نسبت به Euclidean دارد.\n'
    '• برخلاف انتظار، K بهینه مقدار بزرگی (K=31) است که نشان‌دهنده '
    'همپوشانی بالای کلاس‌ها و نیاز به هموارسازی زیاد است.'
)

# ============= بخش ۶: مقایسه =============
doc.add_heading('۶. مقایسه نهایی دو مدل', level=1)

comp = pd.read_csv('comparison_results.csv')

table = doc.add_table(rows=len(comp)+1, cols=5)
table.style = 'Light Grid Accent 1'
table.alignment = WD_TABLE_ALIGNMENT.CENTER

hdr = table.rows[0].cells
for j, h in enumerate(['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score']):
    hdr[j].text = h

for i, row in comp.iterrows():
    cells = table.rows[i+1].cells
    cells[0].text = row['Model']
    cells[1].text = f"{row['Accuracy']:.4f}"
    cells[2].text = f"{row['Precision']:.4f}"
    cells[3].text = f"{row['Recall']:.4f}"
    cells[4].text = f"{row['F1-Score']:.4f}"

doc.add_paragraph()

if os.path.exists('model_comparison.png'):
    doc.add_picture('model_comparison.png', width=Inches(5))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_paragraph(
    'Decision Tree با دقت ۸۷.۵٪ عملکرد بهتری نسبت به KNN با دقت ۷۲.۵٪ داشت. '
    'دلیل این امر می‌تواند ماهیت دیتاست باشد که شامل روابط غیرخطی و تعاملات بین ویژگی‌هاست '
    'که Decision Tree در کشف آنها توانمندتر است. '
    'KNN به دلیل حساسیت به ابعاد بالا و همپوشانی کلاس‌ها، عملکرد ضعیف‌تری نشان داد.'
)

# ============= بخش ۷: RapidMiner =============
doc.add_heading('۷. پیاده‌سازی با RapidMiner', level=1)
doc.add_paragraph(
    'فایل فرآیند RapidMiner با نام mobile_price_classification.rmp شامل مراحل زیر طراحی شده است:\n'
    '۱. بارگذاری دیتاست CSV\n'
    '۲. تنظیم نقش (Set Role) برای price_range به عنوان label\n'
    '۳. نرمال‌سازی داده‌ها (Z-transformation)\n'
    '۴. تقسیم داده‌ها به دو بخش آموزش و آزمون (۸۰-۲۰)\n'
    '۵. آموزش و ارزیابی Decision Tree (با قابلیت تغییر criterion و max_depth)\n'
    '۶. آموزش و ارزیابی KNN (با قابلیت تغییر K و نوع فاصله)\n\n'
    'برای اجرا، فایل .rmp را در RapidMiner باز کرده و مسیر فایل CSV را تنظیم نمایید. '
    'با پارامترهای یکسان، نتایج RapidMiner با Python بسیار نزدیک خواهد بود.'
)

# ============= بخش ۸: پاسخ به سوالات =============
doc.add_heading('۸. پاسخ به سوالات تحلیلی', level=1)

doc.add_heading('۸.۱ تاثیر تغییر پارامترها در درخت تصمیم', level=2)
doc.add_paragraph(
    'افزایش max_depth از ۳ به نامحدود باعث شد دقت آموزش از ۷۶٪ به ۱۰۰٪ برسد، '
    'اما دقت آزمون ابتدا افزایش یافت (از ۷۵٪ به ۸۷٪) و سپس در عمق‌های بالاتر ثابت ماند یا کاهش یافت. '
    'این رفتار کلاسیک Overfitting است: مدل با عمق زیاد، الگوهای خاص و نویز داده‌های آموزش را '
    'حفظ می‌کند و قدرت تعمیم‌دهی آن کاهش می‌یابد. '
    'تفاوت بین gini و entropy اندک بود، اما entropy در این دیتاست کمی بهتر عمل کرد.'
)

doc.add_heading('۸.۲ تاثیر مقدار K در الگوریتم KNN', level=2)
doc.add_paragraph(
    'K=1 باعث Overfitting کامل شد (دقت آموزش ۱۰۰٪، دقت آزمون ≈ ۴۴٪). '
    'با افزایش K، دقت آزمون به طور پیوسته افزایش یافت تا به حداکثر ۷۲.۵٪ در K=31 رسید. '
    'برخلاف انتظار معمول که Kهای میانی (مثل ۵-۹) بهترین هستند، '
    'در این دیتاست K=31 بهترین نتیجه را داشت. این امر نشان می‌دهد که کلاس‌ها همپوشانی '
    'زیادی دارند و برای کاهش نویز، نیاز به در نظر گرفتن همسایگی بزرگتری است. '
    'Manhattan نسبت به Euclidean نتایج بهتری ارائه داد (به خصوص در Kهای بزرگ).'
)

doc.add_heading('۸.۳ مقایسه عملکرد دو مدل', level=2)
doc.add_paragraph(
    'Decision Tree با دقت ۸۷.۵٪ به طور قابل توجهی بهتر از KNN با دقت ۷۲.۵٪ عمل کرد. '
    'دلیل اصلی این برتری:\n'
    '• Decision Tree می‌تواند تعاملات پیچیده و غیرخطی بین ویژگی‌ها را مدل کند.\n'
    '• ویژگی RAM قوی‌ترین پیش‌بینی‌کننده قیمت است و Decision Tree می‌تواند '
    'آستانه‌های دقیقی برای آن پیدا کند.\n'
    '• KNN در فضای ۲۰ بعدی دچار مشکل "نفرین ابعاد" می‌شود.\n'
    '• فاصله بین کلاس‌های میانی (Medium و High) کم است و KNN در تشخیص آنها ضعیف عمل می‌کند.'
)

doc.add_heading('۸.۴ مقایسه Python و RapidMiner', level=2)
doc.add_paragraph(
    'با پارامترهای یکسان (criterion, max_depth, K, metric) نتایج RapidMiner '
    'باید بسیار نزدیک به نتایج Python باشد. تفاوت‌های احتمالی می‌تواند ناشی از:\n'
    '• تفاوت در مقداردهی اولیه random seed\n'
    '• روش‌های متفاوت پیاده‌سازی داخلی (مثلاً نحوه شکستن گره‌های مساوی در Decision Tree)\n'
    '• تفاوت در روش نمونه‌گیری (Split Data)\n'
    'اما به طور کلی، اختلاف نتایج نباید از ۱-۲٪ بیشتر باشد.'
)

# ============= بخش ۹: نتیجه‌گیری =============
doc.add_heading('۹. نتیجه‌گیری', level=1)
doc.add_paragraph(
    'در این پروژه، عملکرد دو الگوریتم طبقه‌بندی Decision Tree و KNN بر روی دیتاست '
    'Mobile Price Classification بررسی شد. نتایج نشان داد که:\n\n'
    f'۱. Decision Tree با دقت ۸۷.۵٪ (entropy, max_depth=10) بهترین عملکرد را داشت.\n'
    f'۲. KNN بهترین دقت ۷۲.۵٪ را با K=31 و Manhattan به دست آورد.\n'
    '۳. پدیده Overfitting در هر دو مدل با افزایش پیچیدگی (افزایش عمق برای DT و کاهش K برای KNN) مشاهده شد.\n'
    '۴. تنظیم صحیح ابرپارامترها (Hyperparameter Tuning) تاثیر قابل توجهی بر عملکرد دارد.\n'
    '۵. انتخاب مدل مناسب به ماهیت داده‌ها بستگی دارد؛ Decision Tree برای این دیتاست مناسب‌تر بود.'
)

# ذخیره
doc.save('گزارش_پروژه_داده_کاوی.docx')
print("گزارش Word با موفقیت در 'گزارش_پروژه_داده_کاوی.docx' ذخیره شد.")
