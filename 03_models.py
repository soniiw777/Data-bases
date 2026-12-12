# %% [markdown]
# # Тема 3. Множественная регрессия
# **Автомобильный бизнес · региональные средние за 2018–2026 гг.**  
# Единица наблюдения — регион. Сначала строим полную модель Y по 13 факторам для всех 84 регионов. Затем сравниваем компактные модели по той же выборке, для 73 типичных субъектов и для каждого из четырёх кластеров. Повторное использование одного региона в двух структурах не образует независимых выборок.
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

import statsmodels.api as sm
from itertools import combinations
from statsmodels.stats.diagnostic import het_breuschpagan
from scipy.stats import shapiro
from threadpoolctl import threadpool_limits

def input_table(k):
    f = T / (k+'.csv')
    return pd.read_csv(f,index_col=0) if f.exists() else pd.read_excel(ROOT/'03_Кластеризация.xlsx',sheet_name=k,index_col=0)

d = input_table('Кластеризация')
typ = input_table('Кластеризация_1.0')
selected = input_table('Кластеризация_2.0').columns.drop('Y').tolist()
sets = {'Все регионы':d,'Типичные':typ}
for tag in ['1.0','2.0']:
    cl = input_table('Частоты_'+tag)['Итоговый кластер'].astype(int)
    assert cl.index.equals(typ.index)
    for num in [1,2]:
        sets[f'{tag} К{num}'] = typ.loc[cl==num]
print('Размеры выборок', {key:len(df) for key,df in sets.items()})
print('Отобранные для структуры 2.0 факторы', selected)
# %% [markdown]
# ## 1. Базовая спецификация и проверка значимости
# Метод наименьших квадратов со свободным членом. F-тест проверяет совместную гипотезу о нулевых наклонах. Для отдельных коэффициентов приведены t-тесты и 95%-е доверительные интервалы. HC3 даёт отдельную проверку при неодинаковой дисперсии ошибок. Для сопоставления силы эффектов используем стандартизованные коэффициенты β. VIF показывает, насколько коллинеарность увеличивает дисперсию оценки.
# %%
def fit(df,cols):
    return sm.OLS(df.Y,sm.add_constant(df[list(cols)],has_constant='add')).fit()

def coefficients(model):
    hc=model.get_robustcov_results(cov_type='HC3')
    exog=model.model.exog[:,1:]
    vif=np.diag(np.linalg.inv(np.corrcoef(exog.T)))
    beta=model.params.iloc[1:].values*exog.std(axis=0)/model.model.endog.std()
    ci=model.conf_int()
    tab=pd.DataFrame({'b':model.params,'SE':model.bse,'t':model.tvalues,
                      'p':model.pvalues,'Низ 95%':ci[0],'Верх 95%':ci[1],
                      'p HC3':hc.pvalues,'β':np.r_[np.nan,beta],'VIF':np.r_[np.nan,vif]})
    return tab.rename(index={'const':'Константа'}).rename_axis('Член')

def equation(model):
    b=model.params
    return 'Y = '+f'{b.iloc[0]:.6g}'+''.join(f' {v:+.6g}·{k}' for k,v in b.iloc[1:].items())

baseline=fit(d,xs)
print(equation(baseline))
print(f'R² = {baseline.rsquared:.4f}, F = {baseline.fvalue:.3f}, p(F) = {baseline.f_pvalue:.5g}')
display(coefficients(baseline))
# %% [markdown]
# ## 2. Правило выбора компактной модели
# Во всех группах одинаковый набор кандидатов X1–X13. Кластер определяет состав наблюдений. Ограничение только тремя факторами 2.0 рассматриваем дополнительно. Это позволяет различить эффект состава регионов и эффект сокращения набора переменных.
#
# 1. Рассматриваем модели с двумя или тремя предикторами. Для малой выборки ограничиваем размер формулой floor(n/4), но не менее двух. Это рабочее ограничение сложности.
# 2. Оставляем наборы с максимальным VIF не больше 5. Выбираем минимальный BIC. Сравнение BIC корректно только на одной выборке. Оценивание ведём в исходных единицах.
# 3. Реализуем быстрый расчёт R² через ортонормированные столбцы QR. Разность BIC модели с константой и модели с q факторами равна −n·ln(1−R²) − q·ln(n). Максимум этой разности даёт минимум BIC.
# %%
def screen(df, pool, limit):
    v=df[pool].to_numpy()
    z=(v-v.mean(axis=0))/v.std(axis=0)
    n=len(z)
    blocks=[]
    for q in range(2,limit+1):
        ids=np.array(list(combinations(range(len(pool)),q)))
        a=z[:,ids].transpose(1,0,2)
        corr=a.transpose(0,2,1)@a/n
        good=np.linalg.eigvalsh(corr)[:,0]>1e-10
        a,ids,corr=a[good],ids[good],corr[good]
        vmax=np.diagonal(np.linalg.inv(corr),axis1=1,axis2=2).max(axis=1)
        keep=vmax<=5
        if keep.any():
            Q=np.linalg.qr(a[keep],mode='reduced')[0]
            cols=[tuple(pool[i] for i in row) for row in ids[keep]]
            blocks.append((Q,cols,vmax[keep]))
    return blocks

def scores(blocks,Y):
    Y=Y-Y.mean(axis=0,keepdims=True)
    Y=Y/np.linalg.norm(Y,axis=0,keepdims=True)
    rows=[]
    for Q,cols,_ in blocks:
        r2=((Q.transpose(0,2,1)@Y)**2).sum(axis=1)
        rows.append(-len(Y)*np.log(np.maximum(1-r2,1e-15))-Q.shape[2]*np.log(len(Y)))
    return np.vstack(rows)

def best(df,pool,limit,detail=False):
    blocks=screen(df,pool,limit)
    names=[c for _,group,_ in blocks for c in group]
    values=scores(blocks,df.Y.to_numpy()[:,None]).ravel()
    top=names[values.argmax()]
    if not detail:
        return top
    vif=np.concatenate([b[2] for b in blocks])
    rank=pd.DataFrame({'Факторы':[', '.join(c) for c in names],
                       'VIF макс.':vif,'Выигрыш BIC':values}).sort_values('Выигрыш BIC',ascending=False)
    return top,rank,blocks

def max_q(n):
    return min(3,max(2,n//4))

chosen={}
tops=[]
for title,df in sets.items():
    cols,rank,blocks = best(df,xs,max_q(len(df)),True)
    chosen[title]=cols
    print(title,'из',len(rank),'наборов выбран',cols)
    tops.append(rank.head(5).assign(Выборка=title,Место=range(1,6)))
candidates=pd.concat(tops,ignore_index=True)[['Выборка','Место','Факторы','VIF макс.','Выигрыш BIC']]
save('Отбор моделей',candidates,False)
display(candidates)
# %% [markdown]
# ## 3. Модели и диагностика
# Обычное p(F) относится к заранее фиксированной формуле. После перебора переменных оно может быть оптимистичным. Для каждого набора регионов 1 999 раз переставляем Y и заново выбираем лучшую модель. Сравниваем найденный выигрыш BIC с максимумами при перестановках. Это проверка отбора внутри заданных групп при предположении обменности. Этапы определения регионов, групп и восстановления данных считаются фиксированными.
#
# Для проверки прогноза поочерёдно исключаем регион и на остальных заново выбираем факторы. Базовый прогноз равен среднему остальных регионов. Если RMSE выше базовой, модель неудовлетворительно переносится на исключённые наблюдения. При такой проверке границы кластеров остаются фиксированными.
# %%
def permutation(df,limit,nrep=1999):
    rng=np.random.default_rng(42)
    blocks=screen(df,xs,limit)
    y=df.Y.to_numpy()
    draws=np.column_stack([y]+[rng.permutation(y) for _ in range(nrep)])
    vals=scores(blocks,draws).max(axis=0)
    return (1+(vals[1:]>=vals[0]-1e-10).sum())/(nrep+1)

def nested(df):
    pred=[]
    for i in df.index:
        train=df.drop(index=i)
        cols=best(train,xs,max_q(len(train)))
        mod=fit(train,cols)
        vect=np.r_[1,df.loc[i,list(cols)].values]
        pred.append([i,df.loc[i,'Y'],vect@mod.params,train.Y.mean(),', '.join(cols)])
    out=pd.DataFrame(pred,columns=['Регион','Факт','Прогноз LOO','Среднее остальных','Факторы LOO'])
    out['Ошибка LOO']=out.Факт-out['Прогноз LOO']
    return out

rmse=lambda e:float(np.sqrt(np.mean(np.square(e))))
summary,coefs,diagnostics,outs,curves=[],[],[],[],{}
def record(title,df,cols,run_cv=False):
    model=fit(df,cols)
    coef=coefficients(model)
    coefs.append(coef.reset_index().assign(Выборка=title))
    hc=model.get_robustcov_results(cov_type='HC3')
    p_perm,err,base=np.nan,np.nan,np.nan
    inf=model.get_influence()
    cd=inf.cooks_distance[0]
    if run_cv:
        p_perm=permutation(df,max_q(len(df)))
        loo=nested(df)
        err=rmse(loo['Ошибка LOO'])
        base=rmse(loo.Факт-loo['Среднее остальных'])
        loo['Расчёт МНК']=model.fittedvalues.to_numpy()
        loo['Остаток']=model.resid.to_numpy()
        loo['D Кука']=cd
        outs.append(loo.assign(Выборка=title))
        curves[title]=model
    summary.append([title,len(df),', '.join(cols),model.rsquared,model.rsquared_adj,model.fvalue,
                    int(model.df_model),int(model.df_resid),model.f_pvalue,hc.f_pvalue,p_perm,err,base,
                    coef.VIF.max(),model.bic,equation(model)])
    diagnostics.append([title,shapiro(model.resid).pvalue,het_breuschpagan(model.resid,model.model.exog)[1],
                        df.index[cd.argmax()],cd.max(),(cd>4/len(df)).sum()])
    print(title,equation(model))
    print(f'R² = {model.rsquared:.4f}, скорр. R² = {model.rsquared_adj:.4f}, '
          f'F = {model.fvalue:.3f}, p(F) = {model.f_pvalue:.6g}, p HC3 = {hc.f_pvalue:.5g}')
    if run_cv:
        print(f'p перестановок = {p_perm:.4f}, RMSE LOO = {err:.3f}, для среднего = {base:.3f}')
        display(coef)
    return model

with threadpool_limits(limits=1):
    record('Все 13 факторов',d,xs)
    for title,df in sets.items():
        record(title,df,chosen[title],True)
    for title in ['2.0 К1','2.0 К2']:
        record(title+' по X1 X2 X7',sets[title],selected)

metrics=pd.DataFrame(summary,columns=['Выборка','n','Факторы','R²','R² скорр.','F','df1','df2','p(F)','p HC3',
    'p отбора','RMSE LOO','RMSE среднего','VIF макс.','BIC','Уравнение'])
coef_all=pd.concat(coefs,ignore_index=True)
diag=pd.DataFrame(diagnostics,columns=['Выборка','p Шапиро','p Бройша – Пагана','Макс. влияние','D Кука макс.','D > 4/n'])
oos=pd.concat(outs,ignore_index=True)
for name,df in [('Сравнение моделей',metrics),('Коэффициенты',coef_all),('Диагностика',diag),('Прогнозы',oos)]:
    save(name,df[['Выборка']+df.columns.drop('Выборка').tolist()],False)
display(metrics.iloc[:,:14])
display(diag)
# %%
fig,axs=plt.subplots(2,3,figsize=(11.8,6.6),layout='constrained')
for ax,(title,m) in zip(axs.ravel(),curves.items()):
    x,y=m.model.endog,m.fittedvalues
    lo,hi=min(x.min(),y.min()),max(x.max(),y.max())
    ax.plot([lo,hi],[lo,hi],'--',lw=1,color=red)
    ax.scatter(x,y,color=teal,alpha=.72,s=32,edgecolor='white',linewidth=.5)
    ax.set(title=f'{title}   ·   R² = {m.rsquared:.2f}',xlabel='Факт Y',ylabel='Оценка МНК')
    ax.grid(alpha=.15)
plot_done(fig,'03_fit')
# %% [markdown]
# ## 4. Устойчивость выводов
# Сохраняем те же факторы и принадлежность к группе. Проверяем три изменения в данных. Сначала используем архив вместо ИАС на пересечении с 2022 г. по апрель 2023 г. Затем заменяем частное 2025–2026 гг. на опубликованный индекс. В третьем варианте исключаем регионы, где больше четверти ряда Y пришлось оценивать.
# %%
coverage = pd.read_csv(T/'Покрытие Y.csv',index_col=0) if (T/'Покрытие Y.csv').exists() else pd.read_excel(
    ROOT/'02_Восстановленные_данные.xlsx',sheet_name='Покрытие Y',index_col=0)
sensitivity=[]
for title,df in sets.items():
    for scenario,col in [('Основной','Y основной'),('Архив с 2022','Y с заменой 2022–04.2023'),
                         ('Готовый индекс','Y с листом hh.индекс'),('Доля оценок ≤25%','Y основной')]:
        copy=df.assign(Y=coverage.loc[df.index,col])
        if scenario=='Доля оценок ≤25%':
            copy=copy.loc[coverage.loc[df.index,'Доля оценок']<=.25]
        model=fit(copy,chosen[title])
        sensitivity.append([title,scenario,len(copy),model.rsquared,model.f_pvalue,equation(model)])
robust=pd.DataFrame(sensitivity,columns=['Выборка','Вариант','n','R²','p(F)','Уравнение'])
display(robust)
save('Чувствительность',robust,False)
# %% [markdown]
# ## 5. Сравнение и содержательная интерпретация
# **Вся таблица.** Модель с 13 факторами объясняет 49,5 % вариации Y, но максимальный VIF около 125 и результат общей проверки HC3 незначим. Тесные зависимости между абсолютными величинами делают отдельные наклоны нестабильными. В компактной модели R² = 0,305. При прочих равных рост занятости на 1 п. п. связан со снижением индекса на 0,233 резюме на вакансию. Для X7 и X10 повышение индекса на один пункт связано с увеличением Y на 0,467 и 0,175. Коэффициент X10 чувствителен к способу оценки ошибок (p HC3 ≈ 0,47) и влиянию Дагестана. У 73 типичных регионов его место занимает число умерших, которое во многом отражает размер региона.
#
# **Структура 1.0.** В первом кластере при прочих равных выше Y там, где больше доля прибыльных организаций, и ниже при большем объёме вкладов и более высоком индексе промпроизводства. Во втором классе прибавка 10 тыс. руб. к зарплате связана со снижением Y на 0,464, а дополнительные 100 тыс. м² ввода жилья — с ростом на 0,366. Для 14 регионов обычное p(F) = 0,0445, но при повторении отбора на перестановках p = 0,646. Влияние Краснодарского края велико.
#
# **Структура 2.0.** В первом кластере более высокие занятость и зарплата связаны с меньшим Y, а рост платных услуг — с большим Y. Во втором кластере из восьми регионов для первоначальных X1, X2, X7 нет свидетельств совместной значимости (p = 0,758). Отбор из общего пула выбрал X3 и X13 с положительными наклонами. R² достигает 0,801 и обычное p(F) = 0,0176, однако после повторного отбора p = 0,402. Для этого класса особенно велико влияние Камчатского края.
#
# **Насколько надёжны выводы.** Все четыре компактные кластерные модели проходят обычный F-тест при 5 %. После поправки на поиск спецификации результат поддерживается в обоих крупных классах и не подтверждается в малых. Даже значимые связи не гарантируют хорошего прогноза. У всех четырёх кластерных моделей ошибка LOO выше ошибки среднего соответствующего класса. По 84 регионам компактная модель даёт небольшое улучшение (3,20 против 3,42). При замене Р/В на опубликованный индекс её R² меняется с 0,305 до 0,296. По наблюдаемым связям нельзя делать причинные выводы.
#
# Подход к представлению результатов опирается на [репозиторий с примером](https://github.com/wsrdf/data-analysis-lab), пример Суханова по теме 3 и пособие В. Б. Яковлева «Машинное обучение на платформе Loginom» (2023, с. 116–121) из [материалов курса](https://disk.yandex.ru/d/3pNh3eXysw-FpA). Ограничение VIF, подбор по BIC, проверка HC3, перестановки и проверка LOO явно заданы в коде.
