# %% [markdown]
# # Тема 2. Кластеризация регионов
# **Автомобильный бизнес · январь 2018 — август 2026**  
# Исходные данные — результат первой темы. Для сравнения регионов каждому из девяти лет даём одинаковый вес. Формируем две структуры на одних и тех же территориях. Идентификаторы групп действуют только внутри своей структуры.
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

from scipy.cluster.hierarchy import linkage, dendrogram, fcluster, cut_tree
from scipy.spatial.distance import cdist, squareform, pdist
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import adjusted_rand_score, silhouette_score, balanced_accuracy_score
from sklearn.metrics.cluster import contingency_matrix
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

# %% [markdown]
# ## 1. Таблица «Кластеризация»
# Сначала считаем годовые средние из 12 месяцев, а в 2026 г. из восьми. Затем для каждого региона считаем простое среднее девяти годовых величин. Итоговая таблица содержит 15 столбцов с учётом названия региона.
# %%
def monthly(key):
    path = T / (key+'.csv')
    df = (pd.read_csv(path,index_col=0) if path.exists() else
          pd.read_excel(ROOT/'02_Восстановленные_данные.xlsx',sheet_name=key,index_col=0))
    df.columns = pd.to_datetime(df.columns)
    assert df.columns.equals(dates) and df.index.is_unique and df.notna().all().all()
    return df

annual = pd.concat({k:monthly(k).T.groupby(dates.year).mean().T.stack()
                    for k in ['Y']+xs},axis=1)
annual.index.names = ['Регион','Год']
full = annual.groupby(level=0).mean()
assert full.shape == (84,14) and len(annual) == 84*9
save('Средние по годам',annual)
save('Кластеризация',full)
display(annual.head(9).round(2))
display(full.head().round(2))
# %% [markdown]
# ## 2. Тепловая карта корреляций
# Матрица Пирсона описывает 84 региона. Значения около единицы показывают, что несколько факторов могут давать очень похожую информацию.
# %%
def heat(ax, table, title, size=9, lo=-1, hi=1, fmt='.2f'):
    im = ax.imshow(table, vmin=lo, vmax=hi, cmap=divmap,aspect='auto')
    ax.set_xticks(range(table.shape[1]),table.columns,rotation=35,ha='right',fontsize=size+1)
    ax.set_yticks(range(len(table)),table.index,fontsize=size+1)
    for (i,j), v in np.ndenumerate(table.values):
        ax.text(j,i,format(v,fmt),ha='center',va='center',fontsize=size,
                color='white' if abs(v)>hi*.67 else navy)
    ax.set_title(title,pad=12)
    return im

def zscores(frame):
    return (frame - frame.mean())/frame.std(ddof=1)

corr = full.corr()
corr.index.name='Код'
save('Корреляции',corr)
fig,ax=plt.subplots(figsize=(11,8),layout='constrained')
heat(ax,corr,'Связи между показателями по 84 регионам')
plot_done(fig,'02_corr')
display(corr.Y.iloc[1:].sort_values(key=abs,ascending=False).round(3))
# %% [markdown]
# ## 3. Поиск нетипичных регионов
# Для первичного поиска используем все 14 показателей, включая Y, как в образце Суханова. Вычитаем среднее и делим на выборочное стандартное отклонение. Ближайший сосед объединяет группы по минимальному евклидову расстоянию. Смотрим последние слияния дендрограммы. В кластеры на следующем этапе войдут только X.
# %%
z0 = zscores(full)
single = linkage(z0, method='single')
save('Стандартизация',z0)
last = pd.DataFrame({'Расстояние':single[-16:,2], 'Размер после слияния':single[-16:,3].astype(int)})
last['Прирост'] = last['Расстояние'].diff()
display(last.round(3))
save('Слияния',last,False)
# %%
cut = 3.0
lab0 = pd.Series(fcluster(single,t=cut,criterion='distance'),index=full.index)
out = lab0[lab0 != lab0.mode().iloc[0]].index
assert 0 < len(out) <= 15
one = full.drop(index=out)
save('Кластеризация_1.0',one)
fig,ax = plt.subplots(figsize=(10.7,15),layout='constrained')
dendrogram(single, labels=full.index.tolist(), orientation='right', ax=ax,
           leaf_font_size=8.1,color_threshold=cut,above_threshold_color=red,link_color_func=lambda i: red if single[i-len(full),2]>cut else teal)
ax.axvline(cut,color=navy,ls='--',label='Граница 3,0')
ax.legend(frameon=False)
ax.set(xlabel='Расстояние',title='Нетипичные регионы по методу ближайшего соседа')
for txt in ax.get_yticklabels():
    if txt.get_text() in out:
        txt.set_color(red)
        txt.set_fontweight('bold')
plot_done(fig,'02_single')
# %% [markdown]
# Граница 3 проходит внутри заметного разрыва между соседними высотами слияний. В основной компоненте 73 субъекта. Остальные 11 проверим по величине отклонений. Возможные причины — гипотезы, которые нельзя установить по одной дендрограмме.
# %%
reasons = {
 'Москва':'Централизация вкладов и обязательств, крупный рынок. Величины X4 и X5 зависят и от места регистрации компаний.',
 'Московская область':'Масштаб подмосковного строительства согласуется с высоким вводом жилья и численностью населения.',
 'Санкт-Петербург':'Крупный городской рынок и концентрация организаций могут повышать совокупную задолженность.',
 'Кабардино-Балкарская республика':'При единичных вакансиях даже умеренное число резюме резко повышает Y. Быстро растут платные услуги.',
 'Республика Дагестан':'Небольшой знаменатель повышает Y. Сильные колебания тарифов X10 могут зависеть от структуры перевозок.',
 'Республика Северная Осетия-Алания':'Высокие тарифные индексы и относительно низкая занятость. Возможны различия в составе перевозчиков.',
 'Республика Тыва':'Высокие темпы услуг могут отражать низкую исходную базу, а низкая занятость — ограниченный спрос на труд.',
 'Ханты-Мансийский АО - Югра':'Сочетание высоких заработков и замедленного роста цен может быть связано с отраслевой специализацией.',
 'Чеченская республика':'Очень мало опубликованных вакансий на фоне активных резюме. Отношение резко реагирует на отдельные публикации.',
 'Чукотский АО':'Условия Севера повышают цены и зарплату. Для индекса труда дополнительно существенна доля оценок.',
 'Ямало-Ненецкий АО':'Высокая занятость и зарплата согласуются с отраслевой структурой и северными надбавками.'}
dist0 = squareform(pdist(z0))
np.fill_diagonal(dist0,np.inf)
def deviations(s):
    return ', '.join(f'{key} ({s[key]:+.2f})' for key in s.abs().nlargest(3).index)
special = pd.DataFrame({'Ближайший регион':full.index[dist0.argmin(axis=1)],
                        'Расстояние':dist0.min(axis=1),'Три отклонения, z':z0.apply(deviations, axis=1),
                        'Гипотеза':pd.Series(reasons)}, index=full.index).loc[out]
assert special.Гипотеза.notna().all()
save('Нетипичные',special)
display(z0.loc[out].round(2))
for name,hyp in special.iterrows():
    print(name,'—',hyp.iloc[2],'.',hyp.iloc[3])
# %% [markdown]
# ## 4. Отбор информативных факторов
# Пересчитываем корреляции для 73 наблюдений и транспонируем стандартизованную матрицу X. Для двух стандартизованных факторов квадрат евклидова расстояния равен 2(n−1)(1−r). При полном связывании разрез по r = 0,70 объединяет группы, где все пары положительно коррелируют хотя бы на этом уровне. Внутри такой группы оставляем фактор с наибольшим |r с Y|. Затем среди представителей оставляем факторы с двусторонним p < 0,05. Порог используется для разведочного отбора без поправки на 13 сравнений.
# %%
rv = pd.DataFrame([(k,*pearsonr(one.Y,one[k]),corr.loc[k,'Y'],labels[k]) for k in xs],
                  columns=['Фактор','r с Y','p','r до исключения','Содержание']).set_index('Фактор')
zt = zscores(one[xs]).T
zt.index.name='Фактор'
save('Транспонирование',zt)
border = np.sqrt(2*(len(one)-1)*.30)
def group_factors(keys, ax, title):
    tree = linkage(zt.loc[keys],method='complete')
    dendrogram(tree,labels=keys,ax=ax,color_threshold=border,above_threshold_color=navy,leaf_rotation=0)
    ax.axhline(border,color=red,ls='--')
    ax.set(title=title,ylabel='Расстояние')
    return pd.Series(fcluster(tree,t=border,criterion='distance'),index=keys)

fig,axes = plt.subplots(1,2,figsize=(11.4,3.8),layout='constrained')
groups = group_factors(xs,axes[0],'Шаг 1. Все факторы')
represent = rv['r с Y'].abs().groupby(groups).idxmax()
stage = [k for k in xs if k in represent.values]
group_factors(stage,axes[1],'Шаг 2. По одному представителю')
plot_done(fig,'02_factors')
selected = [k for k in stage if rv.loc[k,'p']<.05]
rv['Группа'] = groups
rv['Представитель'] = groups.map(represent)
rv['Решение'] = ['Оставить' if k in selected else 'Сходство с '+rv.loc[k,'Представитель']
                 if k not in stage else 'p ≥ 0,05' for k in xs]
two=one[['Y']+selected]
save('Вектор корреляций',rv)
save('Кластеризация_2.0',two)
display(rv)
print('Оставлены',selected)
# %% [markdown]
# Наибольшая связь у Y с занятостью (X1, обратная), с динамикой платных услуг (X7, прямая) и зарплатой (X2, обратная). X2 представляет также близкий к нему X3. Среди показателей масштаба ни один из представителей не проходит второй порог. Y остаётся в таблицах для интерпретации и регрессии. На расстояния в кластеризации он напрямую не влияет, но участвовал в предварительном отборе признаков и исключении нетипичных регионов.
# %% [markdown]
# ## 5. Кластеризация двух таблиц
# ### 5.1. Число кластеров и согласование номеров
# Сравним k от 2 до 5. Для каждой таблицы нужен результат с достаточным количеством согласованных примеров обоих классов для LDA и с возможностью построить множественные регрессии. Ориентируемся на минимум восемь согласованных регионов в каждом классе и согласие Уорда с k-средних, а также на силуэт. Размер 8 — рабочая граница для этой небольшой выборки.
# %%
from sklearn.metrics import adjusted_rand_score as ari
spaces = {'1.0':zscores(one[xs]), '2.0':zscores(two[selected])}
methods = ['Ближний','Дальний','Уорд','k-средних']
def align(a, ref, k):
    counts = np.zeros((k,k),int)
    np.add.at(counts,(a,ref),1)
    rows,cols = linear_sum_assignment(-counts)
    perm = np.empty(k,int)
    perm[rows] = cols
    return perm

def core(z,k):
    raw = [cut_tree(linkage(z,method=m),n_clusters=k).ravel() for m in ['single','complete','ward']]
    with threadpool_limits(limits=1):
        raw.append(KMeans(n_clusters=k,n_init=60,random_state=42).fit_predict(z))
    # Класс 1 соответствует крупнейшей группе Уорда. Названия остальных задаёт порядок их размеров.
    ref = np.argsort(np.argsort(-np.bincount(raw[2]),kind='stable'),kind='stable')[raw[2]]
    mat = np.column_stack([align(a,ref,k)[a] for a in raw])
    freq = np.column_stack([(mat==c).mean(axis=1) for c in range(k)])
    ok = freq.max(axis=1)>=.75
    return mat, freq, ok

comparison=[]
for key,z in spaces.items():
    for k in range(2,6):
        mat,freq,known=core(z,k)
        n_train = np.bincount(freq[known].argmax(axis=1),minlength=k)
        comparison.append([key,k,*[silhouette_score(z,a) for a in mat.T],
                           ari(*mat.T[2:]),known.sum(),n_train.min(),', '.join(map(str,n_train))])
diagnostic = pd.DataFrame(comparison, columns=['Таблица','k']+methods+['ARI Уорд и k','Ядро','Мин. в ядре','Ядра по классам'])
save('Выбор k',diagnostic,False)
display(diagnostic)
# %% [markdown]
# Выбираем **два класса** в обоих пространствах. Дополнительные классы при k ≥ 3 дают слишком мало согласованных примеров хотя бы в одной группе. Номера классов произвольны. Венгерский алгоритм на таблице сопряжённости максимизирует совпадения с Уордом. Лишь после согласования номеров можно подсчитывать доли голосов.
# %%
K=2
fig,axes=plt.subplots(2,3,figsize=(12,5.3),layout='constrained')
for row,(key,z) in enumerate(spaces.items()):
    for ax,m,title in zip(axes[row],['single','complete','ward'],methods):
        tree = linkage(z,method=m)
        mid = tree[-2:,2].mean()
        dendrogram(tree,ax=ax,no_labels=True,color_threshold=mid,above_threshold_color=navy)
        ax.axhline(mid,ls='--',color=red)
        ax.set(title=f'{key}   {title}',ylabel='Расстояние')
plot_done(fig,'02_trees')
# %% [markdown]
# ### 5.2. Нечёткая классификация и дополнительный метод
# FANNY минимизирует взвешенную сумму попарных **евклидовых расстояний** внутри классов. Используем показатель нечёткости 1,3 и 20 стартов. Значения U — степени принадлежности с суммой 1. Они не являются калиброванными вероятностями. Дополнительный метод — k-медоидов. При k = 2 можно перебрать все пары медоидов и точно минимизировать сумму расстояний до ближайшего из них.
# %%
import warnings
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.special import softmax


def fanny(Z, k, m=1.3, seed=42) -> np.ndarray:
    """Степени принадлежности FANNY по евклидовым расстояниям между строками Z.

    Критерий R cluster::fanny — сумма (w.T @ D @ w) / (2 * sum(w))
    по кластерам, где w = U[:, c] ** m. Минимум ищем с 20 стартов.
    https://stat.ethz.ch/R-manual/R-devel/library/cluster/html/fanny.html
    """
    Z = np.asarray(Z, dtype=float)
    if Z.ndim != 2 or not Z.size or not np.isfinite(Z).all():
        raise ValueError("Нужна непустая числовая матрица без пропусков.")
    if not isinstance(k, (int, np.integer)) or not 0 < k < len(Z) / 2:
        raise ValueError("Требуется целое число кластеров 0 < k < n/2.")
    if not np.isfinite(m) or m <= 1 or len(np.unique(Z, axis=0)) < k:
        raise ValueError("Нужно m > 1 и не менее k разных наблюдений.")
    if k == 1:
        return np.ones((len(Z), 1))

    D = squareform(pdist(Z, metric="euclidean"))
    D /= D.max()  # общий масштаб не меняет минимум
    rng = np.random.default_rng(seed)
    best, result = np.inf, None
    for _ in range(20):
        U = rng.dirichlet(np.ones(k), size=len(Z))
        for _ in range(2000):
            W = U ** m
            mass = W.sum(axis=0)
            if np.any(mass == 0):
                break
            V = W / mass
            A = D @ V
            # Производная критерия по W. Условие минимума в строке
            # даёт U[i, c], пропорциональное delta[i, c] ** (-1 / (m - 1)).
            delta = A - 0.5 * (V * A).sum(axis=0)
            update = softmax(-np.log(delta.clip(min=1e-15)) / (m - 1), axis=1)
            if np.max(np.abs(update - U)) < 1e-9:
                cost = 0.5 * (W * A).sum()
                if cost < best:
                    best, result = cost, U
                break
            U = update
    if result is None:
        raise RuntimeError("Ни один старт FANNY не сошёлся.")
    if not (np.all(result >= 0) and np.allclose(result.sum(axis=1), 1)):
        raise ArithmeticError("Некорректные степени принадлежности FANNY.")
    if np.max(np.abs(result - 1 / k)) < 1e-6:
        warnings.warn("Все принадлежности близки к 1/k. Попробуйте уменьшить m.")
    return result

# %%
from itertools import combinations
def medoids(z):
    D=squareform(pdist(z))
    pair=min(combinations(range(len(D)),2),key=lambda p:D[:,p].min(axis=1).sum())
    print('Медоиды',*z.index[list(pair)])
    return D[:,pair].argmin(axis=1)

def partitions(z):
    votes, freq, known = core(z,K)
    ref = votes[:,2]
    u=fanny(z,K,m=1.3,seed=42)
    assert np.unique(u.argmax(axis=1)).size==K and np.allclose(u.sum(axis=1),1)
    u=u[:,np.argsort(align(u.argmax(axis=1),ref,K))]
    med=medoids(z)
    methods_all = pd.DataFrame(votes+1,columns=methods,index=z.index)
    methods_all['FANNY'] = u.argmax(axis=1)+1
    methods_all['Медоиды'] = align(med,ref,K)[med]+1
    agree = pd.DataFrame([[ari(a,b) for a in methods_all.values.T] for b in methods_all.values.T],
                         index=methods_all.columns,columns=methods_all.columns).rename_axis('Метод')
    f = methods_all.copy()
    f[['Частота 1','Частота 2']] = freq
    f['Голосование'] = np.where(known,1+freq.argmax(axis=1),np.nan)
    f[['U1','U2']] = u
    return f,agree

freqs,aris = {},{}
for key,z in spaces.items():
    print('Структура',key)
    freqs[key],aris[key]=partitions(z)
    save('ARI_'+key,aris[key])
    f=freqs[key]
    print('Голоса 3 из 4 или лучше',f.Голосование.count(),'спорных',f.Голосование.isna().sum())
    print('Средний максимум U',f[['U1','U2']].max(axis=1).mean())
    display(f.head())
fig,axs = plt.subplots(1,2,figsize=(11.8,4.1),layout='constrained')
for ax,(key,ar) in zip(axs,aris.items()):
    heat(ax,ar,'Согласованность ARI для '+key)
plot_done(fig,'02_ari')
# %% [markdown]
# ### 5.3. Сравнение решений
# Индекс Рэнда с поправкой на случайность (ARI) равен единице при совпадающих разбиениях, около нуля при случайном согласии и может быть отрицательным. На обеих таблицах ближайший сосед склонен к эффекту цепочки. Наблюдения через близких соседей собираются в одну многочисленную группу. Поэтому высокий силуэт одного метода сам по себе недостаточен.
# %% [markdown]
# ## 6. Два линейных дискриминантных правила
# Для каждой структуры берём только регионы с частотой не ниже 0,75. Априорные вероятности классов равны их долям в обучающей части. LDA использует общую ковариационную матрицу с автоматической регуляризацией из-за тесной связи объёмных X. Для каждого пространства правило имеет вид D = b₀ + Σ bⱼ zⱼ. Если D > 0, выбирается класс 2, иначе класс 1. В согласованных строках сохраняем голоса независимо от ответа LDA.
# %%
rules,summary = [],[]
for key,z in spaces.items():
    f=freqs[key]
    ok=f.Голосование.notna()
    train=f.loc[ok,'Голосование'].astype(int)
    lda=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto')
    cv = cross_val_predict(lda,z.loc[ok],train,cv=LeaveOneOut())
    lda.fit(z.loc[ok],train)
    f['D'] = lda.decision_function(z)
    f['LDA'] = lda.predict(z)
    f['P2 LDA'] = lda.predict_proba(z)[:,1]
    f['Основание'] = np.where(ok,'Голоса','LDA')
    f['Итоговый кластер'] = f.Голосование.fillna(f.LDA).astype(int)
    assert np.array_equal(f.LDA,(f.D>0).astype(int)+1)
    assert np.allclose(f[['Частота 1','Частота 2']].sum(axis=1),1)
    rules.append([key,'Константа',lda.intercept_[0],np.nan,np.nan])
    for name,val in zip(z.columns,lda.coef_[0]):
        rules.append([key,name,val,one[name].mean(),one[name].std()])
    labels_final=f['Итоговый кластер']
    summary.append([key,ok.sum(),(~ok).sum(),*lda.priors_,balanced_accuracy_score(train,cv),
                   (cv==train).mean(),(f.loc[ok,'FANNY']==train).mean(),
                   (f.loc[ok,'Медоиды']==train).mean(),f[['U1','U2']].max(axis=1).mean(),
                   ari(labels_final,f.FANNY),ari(labels_final,f.Медоиды),silhouette_score(z,labels_final)])
    print('Правило',key,'D =',round(lda.intercept_[0],4),
          ''.join(f' {c:+.4f}·z({x})' for x,c in zip(z.columns,lda.coef_[0])))
    print('Состав по классам',labels_final.value_counts().to_dict())
    display(f.loc[~ok])
    save('Частоты_'+key,f)
    with pd.option_context('display.max_rows',100):
        display(f[['Частота 1','Частота 2','Голосование','U1','U2','FANNY','Медоиды','Основание','Итоговый кластер']])
rules=pd.DataFrame(rules,columns=['Таблица','Член','Коэффициент','Среднее X','Ст. откл. X'])
summary=pd.DataFrame(summary,columns=['Таблица','Обучение','Заполнено LDA','Доля 1','Доля 2',
    'LOO баланс','LOO точность','Совпало FANNY','Совпало медоиды','Средний макс. U',
    'ARI итог и FANNY','ARI итог и медоиды','Силуэт итога'])
save('LDA',rules,False)
save('Согласие',summary,False)
display(summary)
# %% [markdown]
# Точность LOO получена при поочерёдном исключении одного региона из обучения LDA. Она характеризует воспроизведение согласованных меток. Это внутренняя проверка, поскольку истинные метки классов неизвестны. Для долей совпадений с FANNY и медоидами знаменатель равен числу согласованных регионов.
# %% [markdown]
# ## 7. Профили и сопоставление
# Считаем средние в натуральных единицах и стандартных отклонениях от среднего 73 регионов. Для сравнимости на обоих графиках показываем все переменные. В 2.0 значения остальных десяти факторов только описывают результат.
# %%
profiles, zprofiles, project = [],[],[]
fig,axs = plt.subplots(2,1,figsize=(11.6,4.9),layout='constrained')
for ax,(key,z) in zip(axs,spaces.items()):
    classes=freqs[key]['Итоговый кластер']
    avg=one.groupby(classes).mean()
    avgz=zscores(one).groupby(classes).mean()
    for tab,dest in [(avg,profiles),(avgz,zprofiles)]:
        for i,row in tab.iterrows():
            dest.append([key,i,(classes==i).sum(),*row])
    heat(ax,avgz,f'Структура {key}. Отклонения от средних уровней',9,-2.5,2.5,'.1f')
    centers=z.groupby(classes).mean()
    dz=pd.Series(np.linalg.norm(z.values-centers.loc[classes].values,axis=1),index=z.index)
    radius=dz.groupby(classes).quantile(.95)
    proj=((full.loc[out,z.columns]-one[z.columns].mean())/one[z.columns].std())
    d=cdist(proj,centers)
    for name,distances in zip(out,d):
        group=distances.argmin()+1
        project.append([key,name,*distances,group,radius[group],group if distances.min()<=radius[group] else np.nan])
plot_done(fig,'02_profiles')
for rows,title in [(profiles,'Профили'),(zprofiles,'Профили z')]:
    df=pd.DataFrame(rows,columns=['Структура','Кластер','Регионов',*full.columns])
    display(df.round(3))
    save(title,df,False)
project=pd.DataFrame(project,columns=['Структура','Регион','До центра 1','До центра 2','Ближайший','Радиус 95%','Условно'])
save('Условное отнесение',project,False)
display(project)
# %% [markdown]
# Нетипичный регион условно относим к ближайшему центру только в пределах 95-го процентиля расстояний собственной группы. Пустая ячейка означает, что критерий не выполнен. Это описательная проверка, условные метки не используются в регрессиях.
# %%
joint=pd.DataFrame({key:f['Итоговый кластер'] for key,f in freqs.items()})
cross=pd.crosstab(joint['1.0'],joint['2.0'],rownames=['Структура 1.0'],colnames=['Структура 2.0'])
display(cross)
print('ARI двух итоговых структур',ari(joint['1.0'],joint['2.0']))
save('Классы',joint.rename(columns={'1.0':'Структура 1.0','2.0':'Структура 2.0'}))
fig,axs=plt.subplots(1,2,figsize=(11.5,4.3),layout='constrained')
for ax,(key,z) in zip(axs,spaces.items()):
    pc=PCA(n_components=2)
    uv=pc.fit_transform(z)
    for cl in [1,2]:
        ii=(joint[key]==cl).values
        ax.scatter(*uv[ii].T,s=42,alpha=.86,color=palette[cl-1],label=f'Класс {cl} ({ii.sum()})',edgecolor='white',linewidth=.6)
    ax.legend(frameon=False,fontsize=9)
    ax.set(title='Структура '+key,xlabel=f'ГК 1 ({pc.explained_variance_ratio_[0]:.1%})',
           ylabel=f'ГК 2 ({pc.explained_variance_ratio_[1]:.1%})')
    ax.grid(alpha=.12)
plot_done(fig,'02_pca')
# %% [markdown]
# Проверим устойчивость к составу выборки. В каждом из 100 повторов оставляем случайные 85 % строк без возвращения и заново стандартизируем X. Сопоставляем результаты Уорда и k-средних с итоговой классификацией на общих регионах. Расчёт условен на выбранных факторах и k. Это проверка двух базовых методов, а не повтор всего отбора.
# %%
rng=np.random.default_rng(42)
stability=[]
with threadpool_limits(limits=1):
    for key,z in spaces.items():
        scores=[]
        for _ in range(100):
            idx=rng.choice(z.index,size=round(.85*len(z)),replace=False)
            small=zscores(one.loc[idx,z.columns])
            groups1=cut_tree(linkage(small,'ward'),n_clusters=2).ravel()
            groups2=KMeans(n_clusters=2,n_init=20,random_state=42).fit_predict(small)
            scores.append([ari(joint.loc[idx,key],g) for g in [groups1,groups2]])
        for method,s in zip(['Уорд','k-средних'],np.array(scores).T):
            stability.append([key,method,*np.quantile(s,[.1,.5,.9])])
stability=pd.DataFrame(stability,columns=['Структура','Метод','ARI P10','Медиана ARI','ARI P90'])
display(stability)
save('Устойчивость',stability,False)
# %% [markdown]
# ## Итоги второй темы
# **Структура 1.0.** В первом кластере 59 регионов. Второй выделяет 14 крупных экономик. В среднем на них приходится по 654 млрд руб. вкладов против 191 млрд руб. в первом, а ввод жилья составляет 201 против 49 тыс. м². Средний индекс различается слабо (3,39 против 3,54). Величина рынка сама по себе мало говорит о конкуренции.
#
# **Структура 2.0.** У 65 регионов первого кластера занятость в среднем составляет 60,46 %, зарплата — 57,8 тыс. руб. У восьми регионов второго кластера — 67,10 % и 108,8 тыс. руб. Вторая группа включает северные и дальневосточные регионы. Средний Y в ней ниже (2,82 против 3,60). Для Ненецкого АО это сравнение особенно чувствительно к восстановлению пропусков.
#
# На согласованных строках FANNY совпадает с голосованием в 88,1 % и 81,9 % случаев, медоиды — в 95,5 % и 98,6 %. Неопределёнными были 6 и 1 регион. Медианный ARI при повторных подвыборках выше у второй структуры. Сравнение самих структур даёт ARI = −0,101. Их малые классы не пересекаются. Это два различных способа описать одни территории.
#
# Для Кабардино-Балкарии, Северной Осетии и Чечни в обеих структурах допустима условная связь с первым классом. Для Тывы она проходит только по 13 факторам, для Дагестана — только по трём. Для остальных шести расстояния слишком велики.
#
# Методические ориентиры — [лекции 7–9, слайды 14–22 и 29–30](https://disk.yandex.ru/d/3pNh3eXysw-FpA), пример Суханова по теме 2, [clustering.ipynb](https://github.com/wsrdf/data-analysis-lab) и [определение критерия FANNY](https://stat.ethz.ch/R-manual/R-devel/library/cluster/html/fanny.html).
