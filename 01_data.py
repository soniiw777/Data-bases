# %% [markdown]
# # Тема 1. Данные и их качество
# **Автомобильный бизнес · январь 2018 — август 2026**  
# Наблюдение — значение показателя для одного региона в одном месяце. Индекс hh равен числу активных резюме на одну вакансию. Рост индекса означает усиление конкуренции среди соискателей. Индекс не измеряет число трудоустройств.
#
# Задача — отделить исходные числа от дополнений из архивов и статистических оценок. Расчёты выполняются локально. Для повторного запуска нужны папка `data` из комплекта и пакеты из `requirements.txt`. Все результаты сохраняются в `tables` и `figures`.
# %%
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from IPython.display import display

ROOT = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
DATA, T, FIG = ROOT / 'data', ROOT / 'tables', ROOT / 'figures'
for folder in [T, FIG]:
    folder.mkdir(exist_ok=True, parents=True)
pd.set_option('display.max_columns', 25)
pd.set_option('display.width', 180)
pd.set_option('display.float_format', lambda v: f'{v:.5g}')
plt.rcParams.update({'figure.dpi': 108, 'font.family': 'DejaVu Sans',
                     'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#a5b5c2', 'axes.labelcolor': '#324e65',
                     'axes.titleweight': 'bold', 'text.color': '#193451',
                     'xtick.color': '#37536b', 'ytick.color': '#37536b'})
navy, teal, amber, red = '#183955', '#087f7e', '#e89a38', '#b34741'
palette = [teal, amber, '#526cad', red, '#893f7b']
divmap = LinearSegmentedColormap.from_list('contrast', [red, '#fafaf7', teal])
dates = pd.date_range('2018-01-01', '2026-08-01', freq='MS')
xs = [f'X{i}' for i in range(1, 14)]
labels = dict(zip(['Y'] + xs, [
    'Активные резюме на вакансию', 'Занятость, %', 'Заработная плата, руб.',
    'Стоимость набора, руб.', 'Вклады, млн руб.', 'Кредиторская задолженность, млн руб.',
    'Прибыльные организации, %', 'Объём платных услуг, % г/г', 'Потребительские цены, % г/г',
    'Промышленное производство, % г/г', 'Грузовые тарифы, % к декабрю',
    'Умершие, чел.', 'Преступления с начала года, ед.', 'Ввод жилья, тыс. м²']))

def save(name, table, index=True):
    table.to_csv(T / (name + '.csv'), index=index, encoding='utf-8-sig')

def plot_done(fig, name):
    fig.savefig(FIG / (name + '.png'), dpi=165, bbox_inches='tight', facecolor='white')
    plt.show()
    plt.close(fig)

# %% [markdown]
# ## 1.1. Исходный Y
# В «автомобильный бизнес.xlsx» метаданные содержат неверную границу листа. Читаем все ячейки в обычном режиме, включая строки 25–105. Регионы берём из исторической таблицы. В новом файле оставляем соответствующие им территории. Объединение происходит по названиям и датам, без предположений о порядке строк.
# %%
from openpyxl import load_workbook
import re
def norm(s):
    return re.sub(r'\s+', ' ', str(s)).strip().casefold().replace(' - чувашия', '')

hist = load_workbook(DATA / 'автомобильный бизнес.xlsx', data_only=True, read_only=False).active
assert hist['B10'].value.strip() == 'Автомобильный бизнес'
old = list(hist.values)
months = 'январь февраль март апрель май июнь июль август сентябрь октябрь ноябрь декабрь'.split()
assert [a.strip() for a in old[11][1:]] == [f'{months[d.month-1]} {d.year}' for d in dates[:64]]
rows = [r for r in old[12:] if r[0] and 'федеральный округ' not in norm(r[0])
        and norm(r[0]) != 'российская федерация']
hh = load_workbook(DATA / 'hh.index.xlsx', read_only=False, data_only=True)
def recent(j):
    sh = hh.worksheets[j]
    assert 'Автомобильный бизнес' in sh['A1'].comment.text
    arr = list(sh.values)
    df = pd.DataFrame(arr[1:], columns=arr[0]).iloc[:, :21].set_index('Месяц')
    df.columns = pd.to_datetime(df.columns)
    assert df.columns.equals(dates[-20:]) and df.index.is_unique
    return df.astype(float)

vac, res = recent(0), recent(1)
mapper = {norm(r):r for r in vac.index}
assert len(mapper) == len(vac)
names = [mapper[norm(r[0])] for r in rows]
regions = pd.Index(sorted(names), name='Регион')
assert len(regions) == 84 and regions.is_unique
v, r = vac.loc[regions], res.loc[regions]
ratio = r.div(v.where(v > 0))
early = pd.DataFrame([row[1:] for row in rows], index=names, columns=dates[:64], dtype=float)
y0 = pd.concat([early, ratio], axis=1).reindex(index=regions, columns=dates)
y0.index.name = 'Регион'
save('Y_raw', y0)
save('Вакансии', v)
save('Резюме', r)
display(y0.iloc[:5, [0, 63, 64, 83, 84, -1]])
# %% [markdown]
# ## 1.2. Контроль отношения и добавление архива
# Первый и второй листы дают знаменатель и числитель соответственно. Третий содержит отдельно опубликованный индекс для сверки. В анализе сохраняется полная точность частного. С мая 2023 по декабрь 2024 в двух приложениях нет значений. Отдельная выгрузка из архивных снимков stats.hh.ru содержит поле hhindex для кода 19. Сохраняем приоритет приложений на пересечениях.
# %%
official = recent(2).loc[regions]
dev = (ratio - official).abs()
print('Сопоставимых частных', dev.count().sum(), 'максимальное расхождение', round(dev.max().max(), 5))
print('Расхождений более 0,05', (dev > 0.0500001).sum().sum(), 'нулевых знаменателей', (v == 0).sum().sum())
arch = pd.read_csv(DATA / 'hh_archive.csv', parse_dates=['Дата'])
arch = arch.pivot(index='Регион', columns='Дата', values='hhindex').reindex(index=regions, columns=dates)
gap = dates[64:84]
ya = y0.copy()
ya[gap] = arch[gap]
audit = []
for period, span in [('2022', dates[48:60]), ('01–04.2023', dates[60:64]), ('01.2025', dates[84:85])]:
    b = y0[span] if period != '01.2025' else official[span]
    diff = (arch[span] - b).stack()
    audit.append([period, len(diff), (diff == 0).sum(), diff.median(), diff.abs().median(),
                  (diff.abs() / b.stack().reindex(diff.index)).median()*100])
audit = pd.DataFrame(audit, columns=['Период','Пар','Совпало','Медиана разности','Медиана модуля','Медиана отклонения, %'])
display(audit)
save('Сверка версий', audit, False)
print('Из файла пользователя', y0.count().sum(), 'из архива', arch[gap].count().sum(),
      'осталось оценить', ya.isna().sum().sum())
print(ya.isna().sum(axis=1).loc[lambda s: s>0].sort_values(ascending=False))
save('Y_archive', arch[gap])
save('Y_facts', ya)
# %% [markdown]
# Архивные снимки за [2022–2023](https://web.archive.org/web/20240123132529id_/https://stats.hh.ru/api/v1/data/RU) и [2024](https://web.archive.org/web/20250206131555id_/https://stats.hh.ru/api/v1/data/RU) дают фактические данные для большей части разрыва. Официальные серии разных выпусков расходятся. В справке ИАС отмечена смена классификатора с 2022 г. [Комментарий hh.ru](https://hh.ru/article/31451) описывает в том числе изменения для менеджеров по продажам в автобизнесе. Скачок на границе серий нельзя целиком объяснять конъюнктурой. Ниже проверим влияние альтернативной версии на средние.
# %% [markdown]
# ## 1.3. Восстановление редких и длинных пропусков Y
# По методике restore_missing_data-3 с Яндекс Диска сравним методы на временно скрытых фактах. Используем линейную интерполяцию, сезонную регрессию с изломами тренда каждые два года и два варианта с поправкой на уровень рынка. Последние позволяют переносить общие изменения конкуренции на малые рынки. Медиану остальных регионов считаем без исследуемой строки. Отношение к ней сглаживаем в логарифмах. Для границы ряда обычная интерполяция сохраняет крайний известный уровень.
# %%
from scipy.ndimage import gaussian_filter1d
def candidates(y, market):
    t = np.arange(len(y))
    ok = np.isfinite(y)
    assert (y[ok] > 0).all() and (market > 0).all()
    interp = lambda a: np.interp(t, t[ok], a[ok])
    # Изломы и эффекты месяца с регуляризацией для коротких рядов.
    M = np.column_stack([np.ones(len(t)), t/12,
                         *[np.maximum(0,(t-k)/12) for k in range(24,len(t),24)],
                         np.eye(12)[t%12]])
    penalties = np.diag([0, 0.1] + [1.0]*(M.shape[1]-14) + [2]*12)
    coef = np.linalg.solve(M[ok].T @ M[ok] + penalties, M[ok].T @ np.log(y[ok]))
    fit = np.exp(np.clip(M @ coef, np.log(y[ok].min()), np.log(y[ok].max())))
    rel = np.log(y/market)
    local = gaussian_filter1d(interp(rel), 2.0, mode='nearest')
    return {'Линейная':interp(y), 'Тренд и месяц':fit,
            'Медианный масштаб':market * np.exp(np.nanmedian(rel)),
            'Локальный масштаб':market * np.exp(local)}

def runs(mask):
    return np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2)

markets = {name:ya.drop(index=name).median().to_numpy() for name in regions}
gaps = [(name, left, right) for name, row in ya.iterrows()
        for left, right in runs(row.isna().to_numpy())]
print('Интервалов с пропусками', len(gaps), 'самый длинный', max(b-a for _,a,b in gaps))
# %% [markdown]
# Для каждого реального разрыва подбираем до трёх **полностью известных** блоков такой же длины и с тем же положением относительно начала и конца ряда. Если у самого региона нет такого блока, берём похожие по полноте ряды. Сравниваем ошибки отдельно для коротких и длинных пропусков. WAPE равна сумме модулей ошибок, делённой на сумму фактов. Метрики служат для выбора метода внутри набора данных.
# %%
def validation_blocks(frame, gaps):
    rng = np.random.default_rng(42)
    trials = set()
    for name, a, b in gaps:
        width = b-a
        pool = (frame.count(axis=1)-frame.loc[name].count()).abs().sort_values(kind='stable')
        pool = [name] + pool.drop(name).index.tolist()
        count = 0
        for other in pool:
            y = frame.loc[other].to_numpy()
            starts = [0] if a == 0 else ([len(y)-width] if b == len(y)
                                        else rng.permutation(np.arange(1, len(y)-width)))
            for l in starts:
                u = l + width
                if np.isfinite(y[max(0,l-1):u+1]).all() and np.isfinite(y).sum()-width >= 15:
                    if (other,l,u) in trials:
                        continue
                    trials.add((other,l,u))
                    count += 1
                    if count == 3:
                        break
            if count == 3:
                break
    return sorted(trials)

def group(length):
    return '1–3 мес.' if length <= 3 else '4 мес. и более'

errors = []
for name,a,b in validation_blocks(ya,gaps):
    hidden = ya.loc[name].to_numpy(copy=True)
    truth, hidden[a:b] = hidden[a:b].copy(), np.nan
    for method, est in candidates(hidden,markets[name]).items():
        errors.extend((group(b-a),method,name,dates[j],y,e) for j,y,e in zip(range(a,b),truth,est[a:b]))
errors = pd.DataFrame(errors,columns=['Длина','Метод','Регион','Месяц','Факт','Прогноз'])
def quality(x):
    delta = (x.Прогноз-x.Факт).abs()
    return pd.Series({'Точек':len(x),'MAE':delta.mean(),'RMSE':np.sqrt((delta**2).mean()),
                      'MAPE, %':(delta/x.Факт).mean()*100,'WAPE, %':delta.sum()/x.Факт.sum()*100})
va = errors.groupby(['Длина','Метод']).apply(quality, include_groups=False).reset_index()
winners = va.loc[va.groupby('Длина')['WAPE, %'].idxmin()].set_index('Длина')['Метод'].to_dict()
va['Выбор'] = np.where(va.Метод == va.Длина.map(winners),'Да','')
display(va)
save('Проверка методов Y', va, False)
# %%
def restore_y(frame):
    out = frame.copy()
    log = []
    for name, s in frame.iterrows():
        if not s.isna().any():
            continue
        estimates = candidates(s.to_numpy(), frame.drop(index=name).median().to_numpy())
        for a,b in runs(s.isna().to_numpy()):
            method = winners[group(b-a)]
            for j in range(a,b):
                values = [z[j] for z in estimates.values()]
                out.loc[name,dates[j]] = estimates[method][j]
                log.append([name,dates[j],b-a,method,estimates[method][j],min(values),max(values),*values])
    return out, pd.DataFrame(log,columns=['Регион','Месяц','Длина','Метод','Оценка','Мин.','Макс.',*estimates])

Y, logy = restore_y(ya)
assert Y.notna().all().all() and (Y > 0).all().all()
np.testing.assert_allclose(Y.where(ya.notna()),ya,equal_nan=True)
src = pd.DataFrame('ИАС',index=regions,columns=dates)
src[dates[-20:]] = 'Р/В'
src[gap] = 'Архив'
src = src.mask(ya.isna(),'Оценка')
save('Источник Y', src)
save('Изменения Y', logy, False)
save('Y',Y)
display(logy.head())
counts = pd.DataFrame({val:src.eq(val).sum(axis=1) for val in ['ИАС','Архив','Р/В','Оценка']})
counts['Доля оценок'] = counts.Оценка / len(dates)
annual_mean = lambda d: d.T.groupby(d.columns.year).mean().mean()
alt = ya.copy()
alt[dates[48:64]] = arch[dates[48:64]].combine_first(ya[dates[48:64]])
counts['Y основной'] = annual_mean(Y)
counts['Y с заменой 2022–04.2023'] = annual_mean(restore_y(alt)[0])
counts['Изменение'] = counts.iloc[:,-1]-counts.iloc[:,-2]
display(counts.sort_values('Оценка', ascending=False).head(8))
print('Корреляция двух вариантов',counts.iloc[:,5:7].corr().iloc[0,1])
published = ya.copy()
published[dates[-20:]] = official
counts['Y с листом hh.индекс'] = annual_mean(restore_y(published)[0])
counts['Эффект замены Р/В'] = counts.iloc[:,-1]-counts['Y основной']
save('Покрытие Y',counts)
comp = pd.concat([v.stack(), r.stack(), ratio.stack(), official.stack(), dev.stack()], axis=1)
comp.columns = ['Вакансии','Резюме','Резюме / вакансии','hh.индекс','Модуль разности']
comp.index.names = ['Регион','Месяц']
save('Сверка индекса',comp.sort_values('Модуль разности',ascending=False))
display(comp.nlargest(5,'Модуль разности'))
print('Медиана модуля разности на пересечении', comp.iloc[:,-1].median())
for k in ['Y с заменой 2022–04.2023','Y с листом hh.индекс']:
    print(k,'r =',round(counts['Y основной'].corr(counts[k]),5))
# %%
fig,ax = plt.subplots(figsize=(11,3.8), layout='constrained')
ax.fill_between(dates, Y.quantile(.25),Y.quantile(.75), color='#d7eee9', label='Межквартильный интервал')
ax.plot(dates, Y.median(), color=teal, lw=2.3, label='Медиана регионов')
ax.plot(dates, ya.median(), ls=':', color=navy, lw=1.6, label='Медиана без оценок')
ax.axvspan(gap.min(), dates[84], color=amber, alpha=.16, label='Период архива')
ax.set(ylabel='Резюме на вакансию',title='Динамика конкуренции в автомобильном бизнесе')
ax.grid(axis='y', alpha=.2)
ax.legend(frameon=False, loc='upper left',ncol=2,fontsize=9)
plot_done(fig,'01_trend')
# %% [markdown]
# **Что означают расхождения.** Из 8 736 значений Y в приложениях есть 6 816. Из архива добавлены 1 644 факта, ещё 276 значений (3,16 %) получены статистически. Для Ингушетии и Ненецкого АО это 73 месяца из 104, для Чукотки — 49. При такой доле оценок сравнения этих регионов ненадёжны. Велик и разброс на проверочных блоках. Минимум и максимум четырёх вариантов в журнале описывают чувствительность к методу, а не доверительный интервал.
#
# В 518 случаях из 1 641 разница между частным и опубликованным индексом больше 0,05. Например, в мае 2026 г. в Чеченской республике 113 резюме и одна вакансия дают 113, а на третьем листе стоит 81,1. При малом знаменателе округление входных величин способно сильно изменить частное. Точную причину расхождений из файла установить нельзя. По заданию использовано Р/В. Для проверки устойчивости повторно рассчитаны региональные средние с опубликованным индексом.
# %% [markdown]
# ## 1.4. Чтение и согласование X1–X13
# Для Архангельской и Тюменской областей берём строки без самостоятельных округов. X4 рассчитываем из вкладов в рублях и валюте, X5 переводим из тысяч в миллионы рублей. X12 оставляем с начала года согласно основному листу. Для 2026 г. это особенно важно при сравнении с полными годами. В X1 сохранили повторяющиеся квартальные значения, с 2022 г. меняется возрастной охват.
#
# Следующие функции проверяют размерности, выбирают способ восстановления на скрытых блоках и ведут журнал по каждой изменённой ячейке. Отдельно проверяются сбои в распределении депозитов по автономным округам, доля прибыльных организаций в декабре 2019 г. и разрывы в рядах тарифов и ввода жилья.
# %%
"""Импорт и восстановление X1–X13 из книги ЕМИСС.

Методические материалы курса «Лекции ОРБД» на Яндекс Диске
https://disk.yandex.ru/d/3pNh3eXysw-FpA
Data_cleaning.ipynb — контроль типов, ключей, распределений и индикаторов пропусков.
restore_missing_data-3.ipynb — сетка MS, сезонность, тренд, маскирование блоков,
сопоставление RMSE и MAPE, разброс сценариев. Код адаптирован к панели регионов.
"""
import numpy as np
import pandas as pd
from openpyxl import load_workbook

DATES = pd.date_range('2018-01-01', '2026-08-01', freq='MS')
FACTORS = [f'X{i}' for i in range(1, 14)]
SKFO = ['Республика Дагестан', 'Кабардино-Балкарская республика',
        'Карачаево-Черкесская Республика', 'Республика Северная Осетия-Алания',
        'Чеченская республика', 'Ставропольский край']
ING = 'Республика Ингушетия'
ARCH = 'Архангельская область'
TYUM = 'Тюменская область'
CHILDREN = {ARCH: ['Ненецкий АО'], TYUM: ['Ханты-Мансийский АО - Югра', 'Ямало-Ненецкий АО']}


def _region(s):
    """Название как в hh. Областные итоги вместе с АО исключены."""
    s = ' '.join(s.split()).removeprefix('в том числе ').removeprefix('г. ')
    if ('федеральный округ' in s or s.startswith('Российская Федерация')
        or 'Севастополь' in s or s.startswith(('ГУ МВД', 'Федеральная территория', 'За пределами'))
        or s in (ARCH, TYUM) or '(с а/о' in s):
        return None
    if s.startswith((ARCH, TYUM)):
        return ARCH if s.startswith(ARCH) else TYUM
    aliases = {
        'Город Москва': 'Москва', 'Город Санкт-Петербург': 'Санкт-Петербург',
        'Ненецкий автономный': 'Ненецкий АО', 'Ханты-Мансийский автономный': 'Ханты-Мансийский АО - Югра',
        'Ямало-Ненецкий автономный': 'Ямало-Ненецкий АО', 'Чукотский автономный': 'Чукотский АО',
        'Еврейская автономная': 'Еврейская АО', 'Кабардино-Балкарская': 'Кабардино-Балкарская республика',
        'Кемеровская область': 'Кемеровская область', 'Республика Адыгея': 'Республика Адыгея',
        'Республика Северная Осетия': 'Республика Северная Осетия-Алания',
        'Республика Татарстан': 'Республика Татарстан', 'Чеченская': 'Чеченская республика',
        'Чувашская Республика': 'Чувашская Республика', 'Краснодарский край': 'Краснодарский край',
        'Республика Бурятия': 'Республика Бурятия', 'Забайкальский край': 'Забайкальский край'
    }
    return next((name for prefix, name in aliases.items() if s.startswith(prefix)), s)


def _align(sheets):
    """Объединяем только непересекающиеся отрезки одного региона.

    При единственном конфликте X10 приоритет у полной строки «кроме Ненецкого…».
    Краснодарский край с Сириусом для X2 и X13 продолжается с изменением охвата,
    для X5 и X6 сохраняем непрерывный ряд края без отдельной территории.
    """
    sources = {key: sheets[key] for key in FACTORS}
    a, b = sheets['X4 в рублях'], sheets['X4 в валюте']
    assert a.index.equals(b.index) and a.isna().equals(b.isna())
    sources['X4'] = a + b
    sources['X5'] = sheets['X5 тыс.руб'] / 1000
    aligned, mapping = {}, []
    for k, table in sources.items():
        by_region = {}
        for label, series in table.iterrows():
            region = _region(label)
            if region is None or (k in ['X5', 'X6'] and 'Сириус' in label):
                continue
            by_region.setdefault(region, []).append((label, series))
        out = {}
        for region, rows in by_region.items():
            series = pd.Series(np.nan, index=DATES)
            for label, fragment in sorted(rows, key=lambda x: -x[1].count()):
                overlap = series.notna() & fragment.notna()
                if overlap.any():
                    assert k == 'X10' and region == ARCH and list(series.index[overlap]) == [pd.Timestamp('2018-12-01')]
                used = fragment.where(series.isna()).dropna()
                series.loc[used.index] = used
                if label != region or len(rows) > 1:
                    mapping.append([k, region, label, len(used), int(overlap.sum())])
            out[region] = series
        if k == 'X1':
            regions = sorted(out)
            assert len(regions) == 84
        assert set(out) == set(regions) - ({ING} if k == 'X10' else set())
        aligned[k] = pd.DataFrame(out).T.reindex(regions).rename_axis('Регион')
    log = pd.DataFrame(mapping, columns=['X', 'Регион', 'Строка источника', 'Принято', 'Пересечений'])
    return aligned, log


def _read_x(path):
    book = load_workbook(path, read_only=True, data_only=True)
    metadata = list(book['Источники'].values)[5:18]
    cols = ['X', 'По заданию', 'Показатель ЕМИСС', 'Единица', 'Период по паспорту',
            'Примечание источника', 'Источник', 'Дополнение']
    dictionary = pd.DataFrame(metadata, columns=cols)
    dictionary['X'] = FACTORS
    month_names = 'янв фев мар апр май июн июл авг сен окт ноя дек'.split()
    header = [f'{month_names[d.month-1]} {d.year}' for d in DATES]
    sheets = {}
    for key in FACTORS + ['X4 в рублях', 'X4 в валюте', 'X5 тыс.руб']:
        rows = list(book[key].values)
        # В книге 6 строк паспорта, затем ключ и 104 месяца. Порядок проверяем явно.
        assert rows[6][0] == 'Регион' and list(rows[6][1:]) == header, key
        table = pd.DataFrame(rows[7:], columns=rows[6]).set_index('Регион')
        assert table.index.is_unique and not table.index.hasnans
        table.columns = DATES
        # X4 и X5 имеют формулы без сохранённых результатов. Используем их исходные листы.
        if key not in ('X4', 'X5'):
            assert all(pd.api.types.is_number(v) and not isinstance(v, bool)
                       for v in table.to_numpy().ravel() if pd.notna(v)), key
        sheets[key] = table.astype(float)
    book.close()
    assert sheets['X4'].index.equals(sheets['X4 в рублях'].index)
    assert sheets['X5'].index.equals(sheets['X5 тыс.руб'].index)
    return sheets, dictionary


class _Audit:
    """Общая шкала отбора — MAPE, чтобы крупные регионы не получали больший вес."""

    def __init__(self, raw):
        self.raw = raw
        self.clean = {k: v.copy() for k, v in raw.items()}
        self.tests, self.changes = [], []

    def choose(self, k, goal, split, trials, fixed=None):
        # Каждый элемент trials — скрытый факт и прогнозы одинаковой формы.
        actual = np.concatenate([np.ravel(obs) for obs, _ in trials])
        assert np.isfinite(actual).all() and (actual > 0).all()
        scores = {}
        for name in trials[0][1]:
            pred = np.concatenate([np.ravel(p[name]) for _, p in trials])
            error = pred - actual
            assert np.isfinite(error).all()
            scores[name] = (100*np.mean(np.abs(error)/actual), np.sqrt(np.mean(error**2)))
        best = fixed or min(scores, key=scores.get)
        for name, (mape, rmse) in scores.items():
            selected = 'Да' if name == best else 'Нет'
            rule = 'Задан по смыслу' if fixed else 'Минимум MAPE'
            self.tests.append([k, goal, name, len(actual), mape, rmse, selected, rule, split])
        return best

    def assign(self, k, idx, dates, reason, method, candidates):
        """Сохраняем исходное значение и разброс методов, без трактовки как ДИ."""
        rows, dates = list(idx), list(dates)
        vals = np.stack([np.asarray(x).reshape(len(rows), len(dates)) for x in candidates.values()])
        chosen = np.asarray(candidates[method]).reshape(len(rows), len(dates))
        lo, hi = vals.min(axis=0), vals.max(axis=0)
        self.clean[k].loc[rows, dates] = chosen
        for i, row in enumerate(rows):
            for j, date in enumerate(dates):
                self.changes.append([k, row, date.strftime('%Y-%m'), self.raw[k].at[row, date],
                                     chosen[i, j], reason, method, lo[i, j], hi[i, j]])


def _forecasts(k, train, h):
    """Методы 1–4 из restore_missing_data-3 и простые сезонные ориентиры.

    Строки матрицы — месяцы, столбцы — регионы. Модель каждого региона использует
    только предшествующую историю. Для X6 исключаем непроверенный декабрь 2019 г.
    """
    y = train.T.to_numpy(copy=True)
    n = len(y)
    if k == 'X6':
        y[DATES[:n] == '2019-12-01'] = np.nan
    last_year = np.tile(y[-12:], ((h+11)//12, 1))[:h]
    drift = np.nanmean(y[12:] - y[:-12], axis=0)
    period = (np.arange(h)//12+1)[:, None]
    recent = np.nanmedian(y[-6:] / y[-18:-12], axis=0)
    previous = np.repeat(y[-1:], h, axis=0)
    res = {'Последнее наблюдение': previous, 'Сезонный лаг 12': last_year,
           'Лаг 12 + средний прирост': last_year + period*drift,
           'Лаг 12 × медиана темпов за 6 мес.': last_year * recent}
    # Переменные месяцев кодируются 12 столбцами без отдельной константы.
    t = np.arange(n+h)
    known = np.isfinite(y).all(axis=1)
    for name, knots in [('Тренд и месяц', []), ('Гибкий тренд и месяц', range(24, n, 24))]:
        slopes = [np.maximum(0, t-cut) for cut in knots]
        X = np.column_stack([t, *slopes, np.eye(12)[t % 12]])
        penalty = np.diag([0] + [1]*len(slopes) + [0]*12)
        A = X[:n][known]
        beta = np.linalg.solve(A.T @ A + penalty, A.T @ y[known])
        res[name] = X[n:] @ beta
    if k == 'X11':
        # Вариант без продолжения пандемического скачка в будущее.
        typical = np.median(y[-24:].reshape(2, 12, -1), axis=0)
        res['Два последних сезонных цикла'] = np.tile(typical, ((h+11)//12, 1))[:h]
        # Отдельный сценарий обычного года. Пандемические месяцы остаются
        # в исторической панели и в тестовых целях, но не задают сезонный профиль.
        base = train.T.loc[~train.columns.year.isin([2020, 2021, 2022])]
        reference = base.groupby(base.index.month).median()
        res['Медиана месяца вне 2020–2022'] = reference.loc[DATES[n:n+h].month].to_numpy()
    bound = 100 if k in ('X1', 'X6') else np.inf
    precision = {'X1': 1, 'X2': 2, 'X5': 3, 'X6': 2, 'X11': 0}[k]
    return {name: v.T.clip(0, bound).round(precision) for name, v in res.items()}


def _tails(audit):
    for k in ['X1', 'X2', 'X5', 'X6', 'X11']:
        table = audit.raw[k]
        h = int(table.isna().all().sum())
        assert not table.iloc[:, :-h].isna().any().any()
        # Одинаковая длина прогнозов на тесте и в исходнике. Для X11 три
        # непересекающихся окна по 18 месяцев, включая пандемические периоды.
        if k == 'X11':
            starts = ['2020-09', '2022-03', '2023-09']
        else:
            starts = [f'{year}-07' if k == 'X1' else f'{year}-08' for year in (2023, 2024, 2025)]
        trials = []
        for start in starts:
            cut = DATES.get_loc(pd.Timestamp(start))
            trials.append((table.iloc[:, cut:cut+h].values, _forecasts(k, table.iloc[:, :cut], h)))
        reason = f'Прогноз на {h} мес.'
        selected = audit.choose(k, reason, 'Начала блоков ' + ', '.join(starts), trials)
        actual = _forecasts(k, table.iloc[:, :-h], h)
        audit.assign(k, table.index, DATES[-h:], reason, selected, actual)


def _profit(audit, sheets):
    """Контроль X6. У 83 из 84 субъектов в декабре 2019 стоит ровно 100 %
    при 73,49 % по РФ. Меняем только синхронные сотни. Декабрь оцениваем
    по ноябрю и типичной разности, учитывая накопление с начала года.
    """
    table = audit.raw['X6']
    rows = table.index[table['2019-12-01'].eq(100)]
    assert len(rows) == 83
    rf = sheets['X6'].loc['Российская Федерация'].combine_first(
        sheets['X6'].loc['Российская Федерация без учета новых субъектов (с 01.01.2023)'])
    dec = DATES[DATES.month == 12]
    target = pd.Timestamp('2019-12-01')
    observed = dec.drop(target)
    diffs = table.loc[rows].diff(axis=1)[observed]

    def scenarios(date):
        nov = table.loc[rows, date - pd.DateOffset(months=1)]
        shift = diffs.drop(columns=date, errors='ignore').median(axis=1)
        data = {'Ноябрь': nov, 'Ноябрь + медиана сдвига': nov + shift,
                'Ноябрь + изменение РФ': nov + rf.diff()[date]}
        return {key: v.clip(0, 100).round(2).values for key, v in data.items()}

    trials = [(table.loc[rows, d].values, scenarios(d)) for d in observed]
    goal = 'X6 = 100 % в декабре 2019'
    best = audit.choose('X6', goal, 'По одному декабрю 2018, 2020–2025', trials)
    audit.assign('X6', rows, [target], goal, best, scenarios(target))


def _deposits(audit, sheets):
    """Сначала исправляем нулевые доли АО. Затем заполняем 4 общих пропуска."""
    raw = audit.raw['X4']
    for region, children in CHILDREN.items():
        labels = [region] + children
        parts, corrupt, trials = [], pd.Series(False, index=DATES), []
        for key in ['X4 в рублях', 'X4 в валюте']:
            source = sheets[key]
            table = source.loc[[_region(r) in labels for r in source.index]].rename(index=_region).loc[labels]
            total = source.loc[region]
            zeros = table.loc[children].eq(0).all()
            assert (table.loc[region, zeros] == total[zeros]).all()
            corrupt |= zeros
            shares = table / table.sum(min_count=len(labels))
            shares.loc[:, zeros] = np.nan
            parts.append((table, total, shares, zeros))
            # Доли оцениваем от соседних известных месяцев. В контроле скрыты
            # 18 месяцев разбиения области на части, но доступна общая сумма.
            for start in ['2018-02-01', '2024-01-01']:
                block = pd.date_range(start, periods=18, freq='MS')
                hidden = shares.copy()
                hidden.loc[:, block] = np.nan
                candidates = {m: (p[block] * total[block]).values for m, p in _shares(hidden).items()}
                trials.append((table[block].values, candidates))
        reason = 'АО и область • ' + region
        selected = audit.choose('X4', reason, 'Доли компонент, 18 мес. с 02.2018 и 01.2024', trials)
        estimates = {}
        for table, total, shares, zeros in parts:
            for method, p in _shares(shares).items():
                comp = table.copy()
                comp.loc[:, zeros] = p.loc[:, zeros] * total[zeros]
                assert np.allclose(comp.loc[:, zeros].sum(), total[zeros])
                estimates[method] = estimates.get(method, 0) + comp.loc[:, corrupt].values
        audit.assign('X4', labels, DATES[corrupt], reason, selected, estimates)
    table = audit.clean['X4']
    missing = DATES[raw.isna().all()]
    assert len(missing) == 4

    def single(date):
        i = DATES.get_loc(date)
        left, right = table.iloc[:, i-1].values, table.iloc[:, i+1].values
        return {'Линейная интерполяция': (left+right)/2, 'Предыдущий месяц': left,
                'Следующий месяц': right}

    test = pd.to_datetime(['2018-07', '2018-10', '2019-02', '2020-07',
                           '2023-10', '2024-02', '2024-07', '2025-02', '2025-07', '2025-10'])
    trials = [(raw[d].values, single(d)) for d in test]
    goal = 'Нет общих месячных данных'
    best = audit.choose('X4', goal, '10 одиночных пропусков в феврале, июле, октябре', trials)
    for d in missing:
        audit.assign('X4', table.index, [d], goal, best, single(d))


def _shares(q):
    return {'Линейная интерполяция долей': q.T.interpolate().T,
            'Доли до разрыва': q.ffill(axis=1), 'Доли после разрыва': q.bfill(axis=1)}


def _tariffs(audit):
    """X10. Пропущен год КБР, отсутствует вся строка Ингушетии."""
    x = audit.raw['X10']
    kbr = 'Кабардино-Балкарская республика'
    assert x.loc[ING].isna().all()

    def estimate(year):
        dates = pd.date_range(f'{year}-01', periods=12, freq='MS')
        later = np.array([x.loc[kbr, dates + pd.DateOffset(years=j)].values for j in [1, 2, 3]])
        return {'Следующий год': later[0], 'Медиана трёх следующих лет': np.median(later, axis=0),
                'Медиана соседей СКФО': x.loc[SKFO, dates].drop(index=kbr).median().values}

    trials = [(x.loc[kbr, str(y)+'-01':str(y)+'-12'].values, estimate(y)) for y in [2019, 2020, 2021, 2022]]
    goal = 'Начало ряда КБР'
    best = audit.choose('X10', goal, 'По одному году с 2019 по 2022', trials)
    audit.assign('X10', [kbr], DATES[:12], goal, best, estimate(2018))

    # Без единой собственной точки нельзя оценить собственный тренд Ингушетии.
    # Отложим по субъекту СКФО целиком, чтобы проверить точность замены на аналог.
    def proxy(region):
        rest = x.drop(index=region)
        peers = [r for r in SKFO if r != region]
        return {'Медиана субъектов СКФО': rest.loc[peers].median().values,
                'Среднее субъектов СКФО': rest.loc[peers].mean().values,
                'Медиана всех субъектов': rest.median().values}
    trials = []
    for r in SKFO:
        keep = x.loc[r].notna().values
        trials.append((x.loc[r].values[keep], {k: v[keep] for k, v in proxy(r).items()}))
    goal = 'Прокси Ингушетии'
    method = audit.choose('X10', goal, 'Поочерёдно скрыты регионы СКФО', trials,
                          fixed='Медиана субъектов СКФО')
    audit.assign('X10', [ING], DATES, goal, method, proxy(ING))


def _housing(audit, sheets):
    """Сверка с контрольными итогами. Единица округления — 0,1 тыс. м²."""
    table = audit.raw['X13']
    source = sheets['X13']
    dfo = ['Республика Бурятия', 'Забайкальский край', 'Республика Саха (Якутия)',
           'Камчатский край', 'Приморский край', 'Хабаровский край', 'Амурская область',
           'Магаданская область', 'Сахалинская область', 'Еврейская АО', 'Чукотский АО']
    total = source.loc['Дальневосточный федеральный округ'].combine_first(
        source.loc['Дальневосточный федеральный округ (до 03.11.2018)'])
    # По балансу строк в данной выгрузке с октября 2018 года округ
    # включает Бурятию и Забайкалье. До октября исключаем их из суммы.
    east = table.loc[dfo].copy()
    east.loc[dfo[:2], :'2018-09'] = 0
    groups = [(source.loc[ARCH], table.loc[[ARCH, 'Ненецкий АО']]),
              (source.loc['Северо-Кавказский федеральный округ'], table.loc[SKFO+[ING]]),
              (total, east)]
    for overall, detail in groups:
        residual = (overall - detail.sum()).round(1)
        # Проверяем месяцы с известными и пропущенными объемами отдельно.
        known = detail.notna().all()
        assert residual[known].abs().max() <= .2
        assert residual[~known].abs().max() <= .2
        # Правило для малых остатков в пределах ошибки округления проверяем,
        # скрывая по одному значению у регионов с неполным рядом.
        test = []
        method = 'Баланс с порогом 0,2'
        for r in detail.index[detail.isna().any(axis=1)]:
            use = known & detail.loc[r].gt(0)
            amount = detail.loc[r, use]
            delta = (overall[use] - detail.drop(index=r).loc[:, use].sum()).round(1)
            test.append((amount.values, {method: delta.where(delta.gt(.2), 0).values,
                                         'Положительный остаток': delta.clip(lower=0).values}))
            absent = detail.columns[detail.loc[r].isna()]
            zero = np.zeros(len(absent))
            audit.assign('X13', [r], absent, 'Баланс в пределах округления', method,
                         {method: zero, 'Остаток без порога': residual[absent].clip(lower=0).values})
        audit.choose('X13', 'Баланс • '+str(overall.name).split(' федеральный')[0],
                     'Полные месяцы, скрыто по одному положительному значению',
                     test, fixed=method)


def _special(sheets):
    crime = sheets['X12']
    first = crime.index.get_loc('Приволжский федеральный округ')
    detail = crime.iloc[first+1:first+15]
    assert (detail.sum().loc['2024-11':'2024-12'] == crime.iloc[first].loc['2024-11':'2024-12']).all()
    return pd.DataFrame([
        ['Все', 'Территориальный охват', '84 субъекта с названиями из hh. Архангельская и Тюменская области взяты без автономных округов.'],
        ['X1', 'Дискретность измерений', 'Почти все доступные региональные записи квартальные и повторяются по месяцам. В марте 2021 есть месячные данные. С 2022 возраст 15+ вместо 15–72 лет.'],
        ['X2, X13', 'Краснодарский край', 'С января 2026 для зарплаты и с мая 2026 для жилья в источнике есть только ряд с учётом территории «Сириус».'],
        ['X4', 'Сумма в миллионах рублей', 'Вклады в рублях и валюте сложены по компонентам. Два фрагмента Бурятии и Забайкалья объединены по фактическим датам заполнения.'],
        ['X4', 'Технические нули', 'В 20 месяцах рублёвых и в 21 месяце валютных вкладов суммы без АО равны итогам с АО, все три АО имеют нули. Распределение восстановлено при сохранении общих сумм.'],
        ['X5, X6', 'Сопоставимость', 'Использован непрерывный ряд Краснодарского края. X5 переведён из тысяч в миллионы рублей. X6 нарастающим итогом за год.'],
        ['X6', 'Декабрь 2019', '83 из 84 значений равны 100 % при 73,49 % по стране. Для них применена оценка. Исходные 83,33 % Ингушетии сохранены.'],
        ['X10', 'Архангельская область', 'В декабре 2018 принято 112,06 из основной строки без НАО. Короткий ряд «без АО» содержит 111,97. В мае 2019 короткие строки дополняют обе области.'],
        ['X10', 'Прокси Ингушетии', 'В источнике нет строки региона. Месячная медиана доступных субъектов СКФО устойчива к крайним тарифам, но индивидуальная динамика неизвестна.'],
        ['X11', 'Горизонт 18 месяцев', 'С марта 2025 по август 2026 значения прогнозные. Разброс альтернатив не является доверительным интервалом.'],
        ['X12', 'Накопительный показатель', 'Использован основной лист X12. В Удмуртии итог декабря 2024 ниже ноября на 73. Обе суммы по ПФО подтверждены по 14 субъектам, корректировка не вносилась.'],
        ['X13', 'Баланс территорий', 'Все 62 пропуска оценены нулём. Расхождение с итогом области или округа не больше 0,2 тыс. м², как и для полных месяцев. Точные значения в пределах округления неизвестны.'],
        ['Все', 'Ошибка проверки', 'MAPE дана в процентах по ненулевым целям. RMSE измеряется в единицах показателя. В журнале минимум и максимум относятся к проверенным методам.']
    ], columns=['X', 'Вопрос', 'Решение'])


def prepare_x(path):
    """Возвращает исходные и обработанные таблицы X и журналы проверки.

    path — путь к книге «данные для основы работы с БД.xlsx».
    Регион — индекс строки. Каждый столбец соответствует началу месяца.
    """
    sheets, dictionary = _read_x(path)
    raw, mapping = _align(sheets)
    audit = _Audit(raw)
    _tails(audit)
    _deposits(audit, sheets)
    _profit(audit, sheets)
    _tariffs(audit)
    _housing(audit, sheets)

    changes = pd.DataFrame(audit.changes, columns=[
        'X', 'Регион', 'Месяц', 'Было', 'Стало', 'Причина', 'Метод', 'Мин. методов', 'Макс. методов'])
    tests = pd.DataFrame(audit.tests, columns=[
        'X', 'Задача', 'Метод', 'Проверено', 'MAPE, %', 'RMSE', 'Выбран', 'Правило', 'Контрольные данные'])
    assert not changes.duplicated(['X', 'Регион', 'Месяц']).any()

    stats = []
    for k, frame in raw.items():
        new = audit.clean[k]
        assert frame.shape == new.shape == (84, 104)
        assert np.isfinite(new.values).all() and (new.values >= 0).all()
        assert frame.index.is_unique and frame.columns.equals(DATES)
        assert frame.index.equals(raw['X1'].index)
        if k in ('X1', 'X6'):
            assert (new.values <= 100).all()
        if k in ('X11', 'X12'):
            assert (new.values == np.rint(new.values)).all()
        v = frame.to_numpy().ravel()
        v = v[np.isfinite(v)]
        q1, q3 = np.quantile(v, [.25, .75])
        outliers = (v < q1-1.5*(q3-q1)) | (v > q3+1.5*(q3-q1))
        count = int((frame.notna() & frame.ne(new)).sum().sum())
        missing = int(frame.isna().sum().sum())
        assert (changes.X == k).sum() == count + missing
        stats.append([k, frame.size, missing, count, int(new.isna().sum().sum()),
                      int(frame.duplicated().sum()), int(frame.index.duplicated().sum()),
                      int(outliers.sum()), float(pd.Series(v).value_counts(normalize=True).max()*100)])
    checks = {'Справочник X': dictionary, 'Сверка названий': mapping,
              'Контроль X': pd.DataFrame(stats, columns=[
                  'X', 'Ячеек', 'Пропуски до', 'Заменено чисел', 'Пропуски после', 'Дубли строк',
                  'Дубли ключа', 'За 1,5 IQR до', 'Доля моды до, %']),
              'Проверка методов X': tests, 'Изменения X': changes,
              'Особые случаи X': _special(sheets)}
    return raw, audit.clean, checks

# %%
rawx,cleanx,checks = prepare_x(DATA / 'данные для основы работы с БД.xlsx')
for key, tab in checks.items():
    save(key,tab,False)
    print(key, tab.shape)
    display(tab if len(tab)<=20 else tab.head(6))
raw = {'Y':y0, **rawx}
data = {'Y':Y, **cleanx}
for key, frame in data.items():
    assert frame.index.equals(regions) and frame.columns.equals(dates)
    assert np.isfinite(frame.values).all() and (frame>=0).all().all(),key
    if key in ['X1','X6']:
        assert frame.max().max()<=100
    save(key,frame)
# %% [markdown]
# ## 1.5. Качество всех 14 таблиц
# Дубли ключей и полные совпадения строк проверяем раздельно. Среди непустых значений ищем месяцы, где более 95 % наблюдений одинаковы. Выбросы считаем по правилу Тьюки отдельно внутри каждого месяца (сравнение регионов) и каждой строки (динамика региона). Флаги дают повод для проверки. Размеры регионов и реальные шоки сохраняем.
# %%
def fences(a,axis):
    q1,q3 = np.nanquantile(a,[.25,.75],axis=axis,keepdims=True)
    return (a<q1-1.5*(q3-q1)) | (a>q3+1.5*(q3-q1))

def check(k, initial, result):
    vals = initial.to_numpy()
    cols = initial.loc[:,initial.notna().any()]
    modes = cols.apply(lambda s:s.value_counts(normalize=True).max())
    by_m = fences(cols.values,0)
    by_r = fences(vals,1) if initial.count(axis=1).min()>0 else fences(initial.dropna(how='all').values,1)
    dup = pd.Index([norm(s) for s in initial.index]).duplicated().sum()
    return [k, len(initial), len(initial.columns), initial.isna().sum().sum(), initial.isna().mean().mean(),
            int(dup), initial.columns.duplicated().sum(),initial.duplicated().sum(),
            (initial.notna() & initial.apply(pd.to_numeric,errors='coerce').isna()).sum().sum(),
            by_m.sum(),by_r.sum(), ', '.join(d.strftime('%m.%Y') for d in modes[modes>.95].index) or 'Нет',
            (initial.notna() & ~np.isclose(initial,result,rtol=1e-12,atol=1e-10)).sum().sum(),
            result.isna().sum().sum()]

qa = pd.DataFrame([check(k,raw[k],data[k]) for k in data], columns=[
     'Код','Регионов','Месяцев','Пусто до','Доля пропусков','Дубль ключа','Дубль даты','Дубль ряда',
     'Не числа','Выбросы по месяцам','Выбросы по регионам','Мода >95%','Исправлено чисел','Пусто после'])
save('Качество',qa,False)
display(qa)
print('Ячеек',sum(x.size for x in data.values()),'изначально пустых',qa['Пусто до'].sum(),
      'исправленных чисел',qa['Исправлено чисел'].sum())
# %%
fig,axs = plt.subplots(2,1,figsize=(11,6.6),height_ratios=[1,1.3],layout='constrained')
share = np.array([tbl.isna().mean().values for tbl in raw.values()])
im = axs[0].imshow(share, aspect='auto', vmin=0,vmax=1,cmap='YlOrRd',interpolation='nearest')
axs[0].set_yticks(range(14),data.keys(),fontsize=8)
axs[0].set_title('Доля пропусков в приложениях по месяцам')
fig.colorbar(im,ax=axs[0],format='{x:.0%}',shrink=.8)
lack = ya[ya.isna().any(axis=1)]
axs[1].imshow(lack.isna(),aspect='auto',cmap=LinearSegmentedColormap.from_list('gap',['#e8f3f5',red]),interpolation='nearest')
axs[1].set_yticks(range(len(lack)),lack.index,fontsize=8)
axs[1].set_title('Красным отмечены оставшиеся пропуски Y после добавления архива')
for ax in axs:
    ax.set_xticks(range(0,104,12),range(2018,2027))
plot_done(fig,'01_gaps')
# %% [markdown]
# ## 2. Описательная статистика
# Средние по панели дают одинаковый вес каждой паре «регион и месяц». В теме 2 отдельно вычисляются средние по годам с равными весами лет. Среднее региональных индексов не равно отношению общих чисел резюме и вакансий в стране.
# %%
def describe(frame_dict):
    rows = []
    for k,tbl in frame_dict.items():
        s = tbl.stack()
        rows.append([k,s.size,s.mean(),s.std(),s.min(),s.quantile(.25),s.median(),
                     s.quantile(.75),s.max(),s.skew(),s.kurt(),100*s.std()/s.mean()])
    return pd.DataFrame(rows,columns=['Код','N','Среднее','Ст. откл.','Минимум','Q1','Медиана',
                                      'Q3','Максимум','Асимметрия','Эксцесс','CV, %'])
stats = describe(data)
save('Статистика',stats,False)
save('До обработки',describe(raw),False)
display(stats)
yearly = pd.DataFrame({k:df.T.groupby(dates.year).mean().mean(axis=1) for k,df in data.items()})
yearly.index.name = 'Год'
display(yearly)
save('Динамика',yearly)
print('Максимальный Y',Y.stack().idxmax(), Y.stack().max())
# %% [markdown]
# ## 3. Гистограммы и диаграммы размаха
# Для сильно скошенных показателей рядом со шкалой полной выборки полезно видеть основной диапазон. Поэтому ось значений гистограмм Y, X4, X5 и X13 преобразована по формуле ln(1+x), отметки показывают исходные значения. Ящики с усами построены в исходных единицах. Точки за усами показаны полупрозрачным цветом.
# %%
from matplotlib.ticker import FuncFormatter, MaxNLocator
for key, frame in data.items():
    values = frame.values.ravel()
    fig,(ax,bx) = plt.subplots(1,2,figsize=(11.2,3.05),layout='constrained',
                              gridspec_kw={'width_ratios':[1.35,1]})
    fig.suptitle(f'{key}   {labels[key]}',fontweight='bold',fontsize=12)
    islog = key in ['Y','X4','X5','X13']
    if islog:
        bins = np.expm1(np.linspace(np.log1p(values.min()),np.log1p(values.max()),42))
        bins[[0,-1]] = [values.min(),values.max()]
        ax.set_xscale('function',functions=(np.log1p,np.expm1))
        ticks = [a for a in [0,1,3,10,30,100,300,1000,3000,10000,30000,100000,300000,1000000,
                              3000000,10000000,30000000] if values.min()<=a<=values.max()]
        ax.set_xticks(ticks[::max(1,int(np.ceil(len(ticks)/7)))])
        ax.set_xlim(values.min(), values.max())
    ax.hist(values,bins=bins if islog else 40,color=teal,edgecolor='white',linewidth=.45)
    ax.set(ylabel='Частота', xlabel='Шкала ln(1 + x)' if islog else 'Значение')
    ax.grid(axis='y',alpha=.16)
    bx.boxplot(values,orientation='horizontal',widths=.38, patch_artist=True,showmeans=True,
               boxprops={'facecolor':'#c3e6e2','edgecolor':teal},medianprops={'color':navy,'linewidth':2},
               meanprops={'marker':'D','markerfacecolor':amber,'markeredgecolor':'white'},
               flierprops={'markersize':3,'markeredgecolor':red,'alpha':.3})
    bx.set_yticks([])
    bx.set_xlabel('Ромб обозначает среднее')
    bx.grid(axis='x',alpha=.16)
    def fmt(x,pos):
        return f'{x/1e6:g} млн' if abs(x)>=1e6 else f'{x/1e3:g} тыс.' if abs(x)>=1000 else f'{x:g}'
    for a in [ax,bx]:
        a.xaxis.set_major_formatter(FuncFormatter(fmt))
        a.tick_params(axis='x',labelsize=8)
        if a is bx or not islog:
            a.xaxis.set_major_locator(MaxNLocator(5))
    plot_done(fig,'01_dist_'+key)
# %% [markdown]
# ## Итоги первой темы
# В 14 таблицах 122 304 ячейки. Пустых в исходных данных было 4 366. Кроме них изменены 188 чисел в X4 и X6. У 83 регионов X6 был ровно 100 % за декабрь 2019 г. при 73,49 % по стране. Для этих ячеек взят ноябрьский уровень с поправкой на обычный декабрьский сдвиг. Для вкладов восстановлена разбивка по областям и округам с сохранением общих сумм. В X13 для 62 незаполненных ячеек баланс территории в пределах округления дал оценку ноль.
#
# X11 с марта 2025 г. представляет собой прогноз. Медиана одноимённых месяцев вне 2020–2022 гг. дала MAPE 13,46 % на проверке. Для X10 Ингушетии отсутствуют все месяцы, поэтому использована медиана других субъектов СКФО. Это характеристика окружения региона. Её нельзя трактовать как наблюдаемый тариф Ингушетии.
#
# Медиана Y равна 2,30, среднее — 3,86. У половины наблюдений индекс между 1,50 и 3,94. В январе 2026 г. в Дагестане на две вакансии приходилось 301 резюме. Такой максимум (150,5) повышает среднее. Рост к 2026 г. виден и по медиане, поэтому не сводится к единичным высоким значениям. Среди X сильнее всего вправо скошены вклады и задолженность. На графиках X7 и X9 заметны отдельные глубокие спады и резкие подъёмы. Высокая неоднородность объясняет, зачем в следующей теме стандартизировать признаки и исследовать нетипичные регионы отдельно.
#
# Методические ориентиры — [материалы курса](https://disk.yandex.ru/d/3pNh3eXysw-FpA), лекции 4–6, слайды 51–76, Data_cleaning.ipynb и restore_missing_data-3.ipynb. Организация вычислений опирается на [data_quality.ipynb](https://github.com/wsrdf/data-analysis-lab) и пример Суханова по теме 1. Все показатели и выводы рассчитаны заново для автомобильного бизнеса.
