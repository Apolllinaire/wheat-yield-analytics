import pandas as pd
import plotly.express as px
import streamlit as st

from src.app import theme
from src.app.ui import LBL, guide, ru
from src.config import PROCESSED, REGIONS, REPORTS
from src.risks import classify

st.set_page_config(page_title='Урожайность озимой пшеницы', page_icon='🌾', layout='wide')
theme.apply()
st.markdown('<div class="hero"><span class="chip">ЦФО и ЮФО</span><span class="chip">Росстат · NASA POWER · ERA5</span><span class="chip">версия 9.2</span>'
            '<h1>Аналитика урожайности озимой пшеницы</h1>'
            '<p>Прогноз урожайности и климатических рисков до 2030 года и понятный план действий для компаний: что сделать, чтобы потерять меньше.</p></div>', unsafe_allow_html=True)

HINTS = {
    'Обзор': 'Какие данные загружены',
    'Урожайность': 'Факт урожайности по регионам',
    'Погода и ГТК': 'Погода сезона и увлажнённость',
    'Климатические риски': 'Засуха, заморозки, жара по прошлым годам',
    'Прогноз и качество': 'Насколько точны модели',
    'Модель и прогноз': 'Как обучена модель и прогноз до 2030 года',
    'Аналитический модуль': 'Риски регионов и что делать',
    'Покрытие данных': 'Чего не хватает',
}
page = st.sidebar.radio('Раздел', list(HINTS))
st.sidebar.caption(HINTS[page])


def read_csv(path):
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


master = read_csv(PROCESSED / 'master_dataset.csv'); weather = read_csv(PROCESSED / 'season_features.csv'); y = read_csv(PROCESSED / 'yield_normalized.csv')

if page == 'Обзор':
    st.subheader('Обзор: какие данные есть в системе')
    guide('сводка загруженных данных: сколько регионов, лет и наблюдений.',
          'понять, на каких данных строятся модель и прогноз и где их пока нет.',
          'четыре плитки сверху — объём данных; карта — регионы справочника; график — урожайность по годам; таблица внизу — сколько строк погоды и урожайности по округам и источникам.')
    st.markdown('''<div class="feat-grid">
<div class="feat"><div class="ic">1</div><b>Данные из трёх источников</b><span>Урожайность Росстата, погода NASA POWER и ERA5</span></div>
<div class="feat"><div class="ic">2</div><b>Прогноз до 2030 года</b><span>По 24 сценариям погоды, с разбросом и вероятностью засухи</span></div>
<div class="feat"><div class="ic">3</div><b>Риски по регионам</b><span>Засуха, жара, заморозки, переувлажнение, недобор — «светофор»</span></div>
<div class="feat"><div class="ic">4</div><b>План мер по срокам</b><span>Что сделать осенью, зимой, весной, летом и на уборке</span></div>
<div class="feat"><div class="ic">5</div><b>Калькулятор выручки</b><span>Переводит ц/га в рубли по вашей площади и цене</span></div>
<div class="feat"><div class="ic">6</div><b>Честная проверка</b><span>Блок «Можно ли верить цифре» с порогами тревоги</span></div>
</div>''', unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    a.metric('Регионов в справочнике', len(REGIONS), help='Все субъекты ЦФО и ЮФО, для которых система готова принимать данные')
    b.metric('Регионов с урожайностью', y.region.nunique() if not y.empty else 0, help='Регионы, где есть хотя бы одно наблюдение урожайности')
    c.metric('Наблюдений урожайности', len(y), help='Строк «регион–год» с фактической урожайностью')
    d.metric('Строк объединённой таблицы', len(master), help='Урожайность и погода вместе, по источникам погоды')
    st.caption('Показываются только фактически загруженные данные. Пустые регионы и годы не выдумываются и не интерполируются.')
    regmap = pd.DataFrame(REGIONS, columns=['region_id', 'region', 'district', 'slug', 'latitude', 'longitude'])
    st.plotly_chart(px.scatter_geo(regmap, lat='latitude', lon='longitude', color='district', hover_name='region', scope='europe', projection='mercator',
                                   labels=LBL, title='Карта: 26 регионов ЦФО и ЮФО (точка — представительная координата региона)').update_geos(
        bgcolor='rgba(0,0,0,0)', showland=True, landcolor='#f1ecff', showcountries=True, countrycolor='#b9aef0', coastlinecolor='#b9aef0',
        showocean=True, oceancolor='#faf8ff', lataxis_range=[42, 59], lonaxis_range=[28, 52]).update_layout(height=520, margin=dict(l=0, r=0, t=40, b=0)),
        use_container_width=True)
    st.caption('Цвет точки показывает округ: ЦФО или ЮФО. Полный справочник есть, но данные загружены не для всех.')
    if not y.empty:
        st.plotly_chart(px.line(y, x='year', y='yield_c_ha', color='region', markers=True, labels=LBL, title='Урожайность озимой пшеницы по регионам, ц/га'),
                        use_container_width=True)
        st.caption('Каждая линия — один регион. Чем выше линия, тем больше центнеров с гектара. Годы без точки — данных нет.')
    if not master.empty:
        st.markdown('**Сколько строк данных по округам и источникам погоды**')
        t = master.groupby(['district', 'weather_source']).agg(regions=('region_id', 'nunique'), weather_rows=('year', 'size'), yield_rows=('yield_c_ha', 'count')).reset_index()
        t.columns = ['Округ', 'Источник погоды', 'Регионов', 'Строк погоды', 'Строк урожайности']
        st.dataframe(t, use_container_width=True, hide_index=True)
        st.caption('«Строк погоды» — сколько сезонов «регион–год» посчитано, «Строк урожайности» — у скольких из них есть факт урожайности.')

elif page == 'Урожайность':
    st.subheader('Урожайность озимой пшеницы по регионам')
    guide('фактическая урожайность по регионам и годам из Росстата.', 'сравнить регионы между собой и увидеть, как менялась урожайность.',
          'выберите регионы в списке: на графике каждая линия — регион. В таблице ниже те же числа с источником.')
    if y.empty:
        st.warning('Нет загруженного ряда. Добавьте выгрузку ЕМИСС в data/raw/emiss/ и запустите сборку.'); st.stop()
    regs = st.multiselect('Регионы', sorted(y.region.unique()), default=sorted(y.region.unique())[:5]); z = y[y.region.isin(regs)]
    st.plotly_chart(px.line(z, x='year', y='yield_c_ha', color='region', markers=True, labels=LBL, title='Факт урожайности, ц/га'), use_container_width=True)
    st.markdown('**Таблица наблюдений**')
    st.dataframe(ru(z.sort_values(['region', 'year']), ['region', 'year', 'yield_c_ha', 'source', 'quality_flag']), use_container_width=True, hide_index=True)
    st.caption('Сравнивайте только одинаковые культуру, единицы и охват хозяйств (все категории хозяйств, ц/га).')

elif page == 'Погода и ГТК':
    st.subheader('Погода сезона и ГТК Селянинова')
    if weather.empty:
        st.warning('Сначала загрузите погоду и выполните python -m src.features.build_weather_features'); st.stop()
    guide('погодные показатели сезона (до 30 июня) для региона и ГТК — коэффициент увлажнённости.',
          'понять, был ли год засушливым или влажным; именно эти показатели подаются в модель.',
          'ГТК = осадки за май–июнь ÷ (0,1 × сумма температур выше 10 °C). Меньше 0,7 — засуха; 1,0–1,3 — влаги достаточно; больше 1,3 — много влаги.')
    c0, c00 = st.columns(2)
    reg = c0.selectbox('Регион', sorted(weather.region.unique())); src = c00.selectbox('Источник погоды', sorted(weather.weather_source.unique()))
    z = weather[(weather.region == reg) & (weather.weather_source == src)]
    c1, c2, c3 = st.columns(3)
    c1.metric('Средний ГТК за все годы', f"{z.gtk.mean():.2f}", help='Среднее по сезонам с полными данными')
    c2.metric('Осадки май–июнь, в среднем', f"{z.precip_may_jun.mean():.0f} мм")
    c3.metric('Покрытие сезона данными', f"{z.weather_coverage.mean()*100:.1f}%", help='Доля дней сезона с данными; ниже 95 % такой год не используется')
    f = px.line(z, x='year', y='gtk', markers=True, labels=LBL, title='ГТК за май–июнь по годам')
    f.add_hline(y=0.7, line_dash='dash', line_color='red', annotation_text='ниже — засуха (0,7)')
    st.plotly_chart(f, use_container_width=True)
    st.caption('Каждая точка — один год. Точки ниже красной линии — засушливые годы.')
    zz = z.rename(columns={'hot_days': LBL['hot_days'], 'frost_days': LBL['frost_days']})
    st.plotly_chart(px.bar(zz, x='year', y=[LBL['hot_days'], LBL['frost_days']], barmode='group', labels={'year': 'Год', 'value': 'Дней', 'variable': 'Показатель'},
                           title='Жаркие дни и дни с заморозками (апрель–июнь)'), use_container_width=True)
    st.caption('Жара выше 30 °C в цветение и налив снижает урожай; заморозки весной повреждают посевы.')
    st.markdown('**Таблица погодных показателей по годам**')
    st.dataframe(ru(z, ['year', 'precip_oct_jun', 'precip_may_jun', 'tmean_season', 'hot_days', 'frost_days', 'intense_frost_days', 'gtk', 'gtk_class', 'weather_coverage']),
                 use_container_width=True, hide_index=True)
    comp = read_csv(REPORTS / 'weather_source_comparison.csv')
    if not comp.empty:
        st.subheader('Совпадают ли два источника погоды')
        st.caption('Чем ближе корреляция к 1, тем лучше два источника согласуются; большая «средняя разница» — расхождение в единицах показателя.')
        st.dataframe(ru(comp[comp.region.eq(reg)]), use_container_width=True, hide_index=True)

elif page == 'Климатические риски':
    st.subheader('Климатические риски по прошлым годам')
    risk = read_csv(REPORTS / 'risk_flags.csv')
    if risk.empty and not weather.empty:
        risk = classify(weather)
    if risk.empty:
        st.warning('Нет погодных признаков.'); st.stop()
    guide('для каждого региона и года отмечено, были ли засуха, сильные заморозки и жара, и присвоен уровень риска.',
          'увидеть, какие годы и регионы были рискованными по погоде.',
          'график: каждая точка — «регион–год», выше = влажнее; цвет — уровень риска. Это индикаторы по порогам, а не доказанные потери урожая.')
    st.table(pd.DataFrame({'Уровень риска': ['высокий', 'повышенный', 'умеренный', 'низкий', 'нет данных'],
                           'Когда присваивается': ['сильная засуха (ГТК < 0,5) и вместе с ней заморозки или жара', 'сильная засуха (ГТК < 0,5)',
                                                   'засуха (ГТК < 0,7), или сильные заморозки, или жара (5+ дней выше 30 °C)', 'ничего из перечисленного', 'мало данных за сезон']}))
    f = px.scatter(risk, x='year', y='gtk', color='risk_level', symbol='weather_source', hover_name='region', labels=LBL, title='ГТК и уровень риска по регионам и годам')
    f.add_hline(y=0.7, line_dash='dash', line_color='red')
    st.plotly_chart(f, use_container_width=True)
    st.caption('Красная линия — порог засухи ГТК = 0,7. Форма точки — источник погоды.')
    st.markdown('**Таблица: флаги риска по регионам и годам**')
    st.dataframe(ru(risk, ['region', 'year', 'weather_source', 'gtk', 'drought_flag', 'severe_drought_flag', 'frost_flag', 'heat_flag', 'risk_level']),
                 use_container_width=True, hide_index=True)
    val = read_csv(REPORTS / 'risk_validation.csv')
    if not val.empty:
        st.subheader('Проверка по подтверждённым засушливым годам'); st.dataframe(val, use_container_width=True)
    else:
        st.info('Точность порогов не проверена: в проекте пока нет таблицы заведомо засушливых лет. Порог ГТК 0,7 используется как предварительный.')

elif page == 'Прогноз и качество':
    st.subheader('Качество моделей: насколько они точны')
    guide('сравнение простых («наивных») прогнозов и моделей машинного обучения на прошлых годах.',
          'понять, можно ли доверять модели: она полезна, только если ошибается меньше наивного прогноза.',
          'в таблице чем меньше «Ошибка MAE», тем лучше; колонка «Лучше наивного, %» показывает выигрыш. На графике точки около диагонали — точные прогнозы.')
    board = read_csv(REPORTS / 'leaderboard.csv')
    if board.empty:
        st.warning('Пока нет метрик. Запустите: python -m src.ml_pilot'); st.stop()
    if 'valid_main_split' in board and not board.valid_main_split.fillna(False).any():
        st.warning('Показаны предварительные результаты по короткому ряду 2021–2025. Это не итоговая проверка (обучение до 2018, тест с 2019): для неё нужна урожайность за более ранние годы.')
    st.dataframe(ru(board.round(2), ['model_name', 'weather_source', 'split', 'n', 'MAE', 'RMSE', 'R2', 'naive_MAE', 'MAE_improvement_vs_naive_pct']), use_container_width=True, hide_index=True)
    st.caption('MAE — средняя ошибка в ц/га. RMSE похожа, но сильнее наказывает крупные промахи. R² показывает, какую долю разброса объясняет модель (меньше 0 — хуже, чем «всегда среднее»).')
    pred = []
    for p in sorted((REPORTS / 'predictions').glob('*.csv')) if (REPORTS / 'predictions').exists() else []:
        q = read_csv(p)
        if q.empty or not {'y_true', 'y_pred'} <= set(q.columns):
            continue
        if 'model_name' not in q.columns:
            q['model_name'] = (q['model'].astype(str) if 'model' in q.columns else p.stem) + ' · ' + p.stem.split('_')[-1]
        pred.append(q)
    if pred:
        q = pd.concat(pred, ignore_index=True)
        st.plotly_chart(px.scatter(q, x='y_true', y='y_pred', color='model_name', hover_data=['region', 'year'], labels=LBL, title='Факт и прогноз на проверочных годах'), use_container_width=True)
        st.caption('Каждая точка — один регион и год. Чем ближе точка к диагонали «факт = прогноз», тем точнее прогноз.')
    shap = read_csv(REPORTS / 'shap_importance.csv')
    if not shap.empty:
        st.plotly_chart(px.bar(shap, x='mean_abs_shap', y='feature', color='model_name', orientation='h', title='Какие признаки сильнее влияют на прогноз (SHAP)'), use_container_width=True)

elif page == 'Модель и прогноз':
    from src.app.views.model_page import render as render_model
    render_model()

elif page == 'Аналитический модуль':
    from src.app.views.analytics_module import render as render_analytics
    render_analytics()

elif page == 'Покрытие данных':
    st.subheader('Покрытие данных: чего не хватает')
    guide('по каким регионам и годам есть урожайность и сколько лет данных.', 'понять границы системы: прогноз возможен только там, где есть данные.',
          'в таблице «Лет данных» — сколько лет урожайности у региона; «Группа для моделей» показывает, подходит ли регион для обучения.')
    cov = read_csv(REPORTS / 'regional_yield_coverage_2023_2025.csv')
    audit = read_csv(REPORTS / 'regional_panel_source_audit.csv')
    if not cov.empty:
        st.dataframe(ru(cov), use_container_width=True, hide_index=True)
        st.caption('Наличие трёх лет данных не означает, что их достаточно для обучения модели.')
    if not audit.empty:
        st.subheader('Контроль выгрузки данных 2025 года')
        st.dataframe(audit, use_container_width=True, hide_index=True)
    st.warning('Итоговая проверка модели (обучение до 2018 года, тест с 2019 года) пока невозможна: подтверждённая урожайность начинается с 2021 года.')
    st.markdown('**Что нужно для итогового обучения:** урожайность озимой пшеницы по тем же регионам за более ранние годы (2000–2020) и погода для остальных регионов.')

st.sidebar.markdown('---')
st.sidebar.caption('Версия 9 · дата прогноза 1 июля · случайность зафиксирована (SEED=42)')
