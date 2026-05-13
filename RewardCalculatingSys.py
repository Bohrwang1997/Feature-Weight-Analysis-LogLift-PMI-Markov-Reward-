import json
import math
import os
import sys
import threading
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import pandas as pd

try:
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    from pyspark.sql.window import Window
except Exception:
    SparkSession = None
    F = None
    Window = None

TABLE_NAME = 'abc'

def ask_text(prompt_text):
    while True:
        x = input(prompt_text).strip()
        if x != '':
            return x
        print('输入不能为空')


def build_base_df(spark, table_name, feature_col, label_col, dt_value=None):
    raw_df = spark.table(table_name)

    required_cols = ['cust_id', 'event_time', feature_col, label_col]
    if dt_value is not None:
        required_cols.append('dt')

    missing_cols = [c for c in required_cols if c not in raw_df.columns]
    if missing_cols:
        raise ValueError(f'表中缺少这些列: {missing_cols}')

    df = raw_df.select(*required_cols)

    df = (
        df.where(F.col('cust_id').isNotNull())
        .where(F.col('event_time').isNotNull())
    )

    if dt_value is not None:
        df = df.where(F.col('dt') == F.lit(dt_value))

    df = (
        df.withColumn('event_ts', F.to_timestamp('event_time'))
        .where(F.col('event_ts').isNotNull())
        .withColumn('day_date', F.to_date(F.col('event_ts')))
        .withColumn('day_id', F.date_format(F.col('day_date'), 'yyyyMMdd').cast('int'))
        .withColumn('feature_name', F.trim(F.col(feature_col).cast('string')))
        .withColumn('label_value', F.trim(F.col(label_col).cast('string')))
        .where(F.col('day_id').isNotNull())
        .where(F.col('day_date').isNotNull())
        .where(F.col('feature_name').isNotNull())
        .where(F.col('feature_name') != '')
        .where(F.col('label_value').isNotNull())
        .where(F.col('label_value') != '')
        .select('cust_id', 'event_ts', 'day_date', 'day_id', 'feature_name', 'label_value')
    )

    return df


def build_mapping_df(base_df):
    mapping_df = (
        base_df.select('label_value', 'feature_name')
        .dropDuplicates()
        .groupBy('label_value')
        .agg(
            F.sort_array(
                F.collect_set('feature_name')
            ).alias('target_feature_set')
        )
        .withColumn(
            'target_feature_count',
            F.size(F.col('target_feature_set'))
        )
        .orderBy(F.col('label_value').asc())
    )
    return mapping_df


def mapping_df_to_dict(mapping_df):
    rows = mapping_df.collect()
    mapping_dict = {}

    for row in rows:
        label_value = row['label_value']
        target_feature_set = row['target_feature_set']

        if target_feature_set is None:
            target_feature_set = []

        mapping_dict[label_value] = sorted(target_feature_set)

    return mapping_dict


def build_target_label_df(feature_df, target_features):
    all_userday_df = feature_df.select('cust_id', 'day_date', 'day_id').dropDuplicates()

    if not target_features:
        return all_userday_df.withColumn('label', F.lit(0))

    positive_df = (
        feature_df.where(F.col('feature_name').isin(target_features))
        .groupBy('cust_id', 'day_date', 'day_id')
        .agg(F.lit(1).alias('label'))
    )

    label_df = (
        all_userday_df.join(positive_df, on=['cust_id', 'day_date', 'day_id'], how='left')
        .fillna(0, subset=['label'])
        .select('cust_id', 'day_date', 'day_id', 'label')
    )

    return label_df


def calc_loglift(feature_df, label_df, mincount=1, smoothing=1e-6):
    pglobal = label_df.agg(
        F.avg('label').alias('pglobal')
    ).collect()[0]['pglobal']

    if pglobal is None:
        pglobal = 0.0

    joined = feature_df.join(label_df, on=['cust_id', 'day_date'], how='inner')

    result_df = (
        joined.groupBy('feature_name')
        .agg(
            F.count('*').alias('count'),
            F.sum('label').alias('positive')
        )
        .where(F.col('count') >= mincount)
        .withColumn('pgroup', F.col('positive') / F.col('count'))
        .withColumn('pglobal', F.lit(float(pglobal)))
        .withColumn(
            'lift',
            (F.col('pgroup') + F.lit(smoothing)) /
            (F.col('pglobal') + F.lit(smoothing))
        )
        .withColumn('loglift', F.log(F.col('lift')))
        .orderBy(F.col('loglift').desc(), F.col('count').desc())
    )

    return result_df, float(pglobal)


def build_window_label_df(feature_df, target_features, window_size):
    all_userday_df = feature_df.select('cust_id', 'day_date', 'day_id').dropDuplicates()

    if not target_features:
        return all_userday_df.withColumn('label', F.lit(0))

    pos_df = (
        feature_df.where(F.col('feature_name').isin(target_features))
        .select('cust_id', 'day_date')
        .dropDuplicates()
    )

    if window_size <= 0:
        expanded_pos_df = pos_df
    else:
        expanded_pos_df = (
            pos_df.withColumn(
                'day_date',
                F.explode(
                    F.sequence(
                        F.date_add(F.col('day_date'), -int(window_size)),
                        F.date_add(F.col('day_date'), int(window_size))
                    )
                )
            )
            .dropDuplicates()
        )

    positive_df = expanded_pos_df.withColumn('label', F.lit(1))

    label_df = (
        all_userday_df.join(positive_df, on=['cust_id', 'day_date'], how='left')
        .fillna(0, subset=['label'])
        .select('cust_id', 'day_date', 'day_id', 'label')
    )
    return label_df


def calc_pmi(feature_df, label_df, mincount=1, smoothing=1e-12):
    totals = label_df.agg(
        F.count('*').alias('total_userday'),
        F.sum('label').alias('positive_userday')
    ).collect()[0]

    total_userday = float(totals['total_userday'] or 0.0)
    positive_userday = float(totals['positive_userday'] or 0.0)

    joined = feature_df.join(label_df, on=['cust_id', 'day_date'], how='inner')

    result_df = (
        joined.groupBy('feature_name')
        .agg(
            F.count('*').alias('feature_userday'),
            F.sum('label').alias('cooccur_userday')
        )
        .where(F.col('feature_userday') >= mincount)
        .withColumn('total_userday', F.lit(total_userday))
        .withColumn('positive_userday', F.lit(positive_userday))
        .withColumn(
            'pmi',
            F.log(
                (
                    (F.col('cooccur_userday') + F.lit(smoothing)) / (F.lit(total_userday) + F.lit(smoothing))
                )
                /
                (
                    ((F.col('feature_userday') + F.lit(smoothing)) / (F.lit(total_userday) + F.lit(smoothing)))
                    *
                    ((F.lit(positive_userday) + F.lit(smoothing)) / (F.lit(total_userday) + F.lit(smoothing)))
                )
            )
        )
        .orderBy(F.col('pmi').desc(), F.col('feature_userday').desc())
    )
    return result_df


def calc_markov_reward_from_transitions(
    transitions,
    target_features,
    gamma=0.9,
    max_iter=50,
    tol=1e-8
):
    if not transitions:
        return {}

    probs = {}
    states = set()
    for s_from, s_to, c in transitions:
        states.add(s_from)
        states.add(s_to)
        probs.setdefault(s_from, {})
        probs[s_from][s_to] = probs[s_from].get(s_to, 0.0) + float(c)

    for s_from, nexts in probs.items():
        total = sum(nexts.values())
        if total <= 0:
            continue
        for s_to in list(nexts.keys()):
            nexts[s_to] = nexts[s_to] / total

    target_set = set(target_features or [])

    v = {s: (1.0 if s in target_set else 0.0) for s in states}

    for _ in range(int(max_iter)):
        delta = 0.0
        new_v = dict(v)
        for s in states:
            if s in target_set:
                new_v[s] = 1.0
                continue
            nexts = probs.get(s)
            if not nexts:
                new_v[s] = 0.0
                continue
            acc = 0.0
            for s2, p in nexts.items():
                r = 1.0 if s2 in target_set else 0.0
                acc += p * (r + float(gamma) * v.get(s2, 0.0))
            new_v[s] = acc
            delta = max(delta, abs(new_v[s] - v.get(s, 0.0)))
        v = new_v
        if delta < float(tol):
            break

    return v


def calc_markov_reward_spark(
    event_df,
    target_features,
    gamma=0.9,
    max_iter=50,
    max_states=500
):
    w = Window.partitionBy('cust_id').orderBy(F.col('event_ts').asc())
    df = (
        event_df.select('cust_id', 'event_ts', 'feature_name')
        .where(F.col('event_ts').isNotNull())
        .where(F.col('feature_name').isNotNull())
        .withColumn('prev_feature', F.lag('feature_name').over(w))
        .where(F.col('prev_feature').isNotNull())
        .where(F.col('prev_feature') != F.col('feature_name'))
    )

    freq_df = (
        event_df.groupBy('feature_name').agg(F.count('*').alias('cnt')).orderBy(F.col('cnt').desc())
    )
    top_features = [r['feature_name'] for r in freq_df.limit(int(max_states)).collect()]
    top_set = set(top_features)
    if target_features:
        top_set.update(target_features)

    filtered = df.where(F.col('prev_feature').isin(list(top_set))).where(F.col('feature_name').isin(list(top_set)))

    trans_df = (
        filtered.groupBy('prev_feature', 'feature_name')
        .agg(F.count('*').alias('cnt'))
    )

    transitions = [(r['prev_feature'], r['feature_name'], r['cnt']) for r in trans_df.collect()]
    scores = calc_markov_reward_from_transitions(
        transitions=transitions,
        target_features=target_features,
        gamma=gamma,
        max_iter=max_iter
    )
    return scores


def build_base_df_pandas(
    df,
    cust_id_col,
    event_time_col,
    feature_col,
    label_col
):
    x = df[[cust_id_col, event_time_col, feature_col, label_col]].copy()
    x = x.dropna(subset=[cust_id_col, event_time_col, feature_col, label_col])
    x[cust_id_col] = x[cust_id_col].astype(str)
    x[feature_col] = x[feature_col].astype(str).str.strip()
    x[label_col] = x[label_col].astype(str).str.strip()
    x = x[(x[feature_col] != '') & (x[label_col] != '')]

    x['event_ts'] = pd.to_datetime(x[event_time_col], errors='coerce')
    x = x.dropna(subset=['event_ts'])
    x['day_date'] = x['event_ts'].dt.date
    x['day_id'] = x['event_ts'].dt.strftime('%Y%m%d').astype(int)
    x = x.rename(columns={
        cust_id_col: 'cust_id',
        feature_col: 'feature_name',
        label_col: 'label_value'
    })
    return x[['cust_id', 'event_ts', 'day_date', 'day_id', 'feature_name', 'label_value']]


def build_mapping_dict_pandas(base_df):
    mapping = (
        base_df[['label_value', 'feature_name']]
        .drop_duplicates()
        .groupby('label_value')['feature_name']
        .apply(lambda s: sorted(set(s.tolist())))
        .to_dict()
    )
    return mapping


def build_feature_userday_pandas(base_df):
    return base_df[['cust_id', 'day_date', 'day_id', 'feature_name']].drop_duplicates()


def build_label_userday_pandas(feature_df, target_features):
    all_userday = feature_df[['cust_id', 'day_date', 'day_id']].drop_duplicates()
    if not target_features:
        all_userday['label'] = 0
        return all_userday
    pos = (
        feature_df[feature_df['feature_name'].isin(target_features)][['cust_id', 'day_date']]
        .drop_duplicates()
    )
    pos['label'] = 1
    label_df = all_userday.merge(pos, on=['cust_id', 'day_date'], how='left')
    label_df['label'] = label_df['label'].fillna(0).astype(int)
    return label_df[['cust_id', 'day_date', 'day_id', 'label']]


def build_window_label_pandas(feature_df, target_features, window_size):
    all_userday = feature_df[['cust_id', 'day_date', 'day_id']].drop_duplicates()
    if not target_features:
        all_userday['label'] = 0
        return all_userday

    pos = (
        feature_df[feature_df['feature_name'].isin(target_features)][['cust_id', 'day_date']]
        .drop_duplicates()
    )
    if window_size <= 0:
        expanded = pos
    else:
        rows = []
        w = int(window_size)
        for cust_id, g in pos.groupby('cust_id'):
            dates = pd.to_datetime(pd.Series(g['day_date'].tolist())).dt.normalize().unique()
            expanded_dates = set()
            for d in dates:
                rng = pd.date_range(d - pd.Timedelta(days=w), d + pd.Timedelta(days=w), freq='D')
                expanded_dates.update(rng.date.tolist())
            rows.extend([(cust_id, dd) for dd in expanded_dates])
        expanded = pd.DataFrame(rows, columns=['cust_id', 'day_date']).drop_duplicates()

    expanded['label'] = 1
    label_df = all_userday.merge(expanded, on=['cust_id', 'day_date'], how='left')
    label_df['label'] = label_df['label'].fillna(0).astype(int)
    return label_df[['cust_id', 'day_date', 'day_id', 'label']]


def calc_loglift_pandas(feature_df, label_df, mincount=1, smoothing=1e-6):
    pglobal = float(label_df['label'].mean()) if len(label_df) else 0.0
    joined = feature_df.merge(label_df[['cust_id', 'day_date', 'label']], on=['cust_id', 'day_date'], how='inner')
    agg = joined.groupby('feature_name').agg(
        count=('feature_name', 'size'),
        positive=('label', 'sum')
    ).reset_index()
    agg = agg[agg['count'] >= int(mincount)].copy()
    agg['pgroup'] = agg['positive'] / agg['count']
    agg['pglobal'] = pglobal
    agg['lift'] = (agg['pgroup'] + float(smoothing)) / (pglobal + float(smoothing))
    agg['loglift'] = agg['lift'].apply(lambda x: math.log(x) if x > 0 else float('-inf'))
    agg = agg.sort_values(['loglift', 'count'], ascending=[False, False])
    return agg[['feature_name', 'count', 'positive', 'pgroup', 'pglobal', 'lift', 'loglift']], pglobal


def calc_pmi_pandas(feature_df, label_df, mincount=1, smoothing=1e-12):
    total_userday = float(len(label_df))
    positive_userday = float(label_df['label'].sum()) if total_userday else 0.0
    joined = feature_df.merge(label_df[['cust_id', 'day_date', 'label']], on=['cust_id', 'day_date'], how='inner')
    agg = joined.groupby('feature_name').agg(
        feature_userday=('feature_name', 'size'),
        cooccur_userday=('label', 'sum')
    ).reset_index()
    agg = agg[agg['feature_userday'] >= int(mincount)].copy()
    num = (agg['cooccur_userday'] + float(smoothing)) / (total_userday + float(smoothing))
    den = (
        ((agg['feature_userday'] + float(smoothing)) / (total_userday + float(smoothing)))
        *
        ((positive_userday + float(smoothing)) / (total_userday + float(smoothing)))
    )
    agg['pmi'] = (num / den).apply(lambda x: math.log(x) if x > 0 else float('-inf'))
    agg = agg.sort_values(['pmi', 'feature_userday'], ascending=[False, False])
    agg['total_userday'] = total_userday
    agg['positive_userday'] = positive_userday
    return agg[['feature_name', 'feature_userday', 'cooccur_userday', 'total_userday', 'positive_userday', 'pmi']]


def calc_markov_reward_pandas(base_df, target_features, gamma=0.9, max_iter=50, max_states=500):
    x = base_df[['cust_id', 'event_ts', 'feature_name']].dropna().copy()
    x = x.sort_values(['cust_id', 'event_ts'])

    top_features = (
        x['feature_name'].value_counts().head(int(max_states)).index.tolist()
    )
    top_set = set(top_features)
    if target_features:
        top_set.update(target_features)
    x = x[x['feature_name'].isin(list(top_set))]

    transitions = []
    for cust_id, g in x.groupby('cust_id'):
        seq = g['feature_name'].tolist()
        prev = None
        for cur in seq:
            if prev is not None and prev != cur:
                transitions.append((prev, cur, 1))
            prev = cur

    counts = {}
    for a, b, c in transitions:
        counts[(a, b)] = counts.get((a, b), 0) + c
    trans_list = [(a, b, c) for (a, b), c in counts.items()]

    scores = calc_markov_reward_from_transitions(
        transitions=trans_list,
        target_features=target_features,
        gamma=gamma,
        max_iter=max_iter
    )
    out = pd.DataFrame([{'feature_name': k, 'markov_reward': v} for k, v in scores.items()])
    out = out.sort_values(['markov_reward', 'feature_name'], ascending=[False, True])
    return out


def run_dynamic_loglift(
    spark,
    table_name,
    feature_col,
    label_col,
    target_label,
    dt_value=None,
    mincount=1,
    smoothing=1e-6,
    output_dir='.'
):
    base_df = build_base_df(
        spark=spark,
        table_name=table_name,
        feature_col=feature_col,
        label_col=label_col,
        dt_value=dt_value
    ).cache()

    base_count = base_df.count()
    print(f'基础数据行数: {base_count}')
    if base_count == 0:
        raise ValueError('基础数据为空')

    mapping_df = build_mapping_df(base_df)
    mapping_dict = mapping_df_to_dict(mapping_df)

    if target_label not in mapping_dict:
        raise ValueError(f'label不存在: {target_label}')

    target_features = mapping_dict[target_label]

    print(f'\n目标label: {target_label}')
    print(f'目标集合: {target_features}')

    feature_df = (
        base_df.select('cust_id', 'day_date', 'day_id', 'feature_name')
        .dropDuplicates()
        .withColumn('feature_value', F.lit(1))
        .cache()
    )

    label_df = build_target_label_df(feature_df, target_features)

    result_df, pglobal = calc_loglift(
        feature_df=feature_df,
        label_df=label_df,
        mincount=mincount,
        smoothing=smoothing
    )

    result_df = result_df.where(~F.col('feature_name').isin(target_features))

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 输出目标信息
    pd.DataFrame([{
        'label_value': target_label,
        'target_feature_set': ','.join(target_features),
        'target_feature_count': len(target_features),
        'pglobal': pglobal
    }]).to_json(
        os.path.join(output_dir, 'target_summary.json'),
        orient='records',
        force_ascii=False,
        indent=2
    )

    # 输出loglift
    result_df.toPandas().to_csv(
        os.path.join(output_dir, 'loglift_result.csv'),
        index=False,
        encoding='utf-8-sig'
    )

    print(f'\n计算完成 ✅')
    print(f'pglobal={pglobal}')


class LogLiftGuiApp:
    def __init__(self, root):
        self.root = root
        self.root.title('特征权重分析')
        self.root.geometry('1200x780')

        self.spark = None
        self.spark_columns = []
        self.csv_df = None

        self.source_var = tk.StringVar(value='csv')

        self.csv_path_var = tk.StringVar(value='')

        self.spark_master_var = tk.StringVar(value='local[*]')
        self.spark_table_var = tk.StringVar(value=TABLE_NAME)
        self.spark_dt_var = tk.StringVar(value='')

        self.cust_col_var = tk.StringVar(value='cust_id')
        self.event_time_col_var = tk.StringVar(value='event_time')
        self.feature_col_var = tk.StringVar(value='')
        self.label_col_var = tk.StringVar(value='')

        self.target_label_var = tk.StringVar(value='')

        self.alg_loglift_var = tk.IntVar(value=1)
        self.alg_pmi_var = tk.IntVar(value=0)
        self.alg_markov_var = tk.IntVar(value=0)

        self.loglift_mincount_var = tk.IntVar(value=1)
        self.loglift_smoothing_var = tk.DoubleVar(value=1e-6)

        self.pmi_mincount_var = tk.IntVar(value=1)
        self.pmi_smoothing_var = tk.DoubleVar(value=1e-12)
        self.pmi_window_var = tk.IntVar(value=0)

        self.markov_gamma_var = tk.DoubleVar(value=0.9)
        self.markov_iter_var = tk.IntVar(value=50)
        self.markov_states_var = tk.IntVar(value=500)

        self.results = {}
        self._build_ui()

    def _build_ui(self):
        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill='both', expand=True)

        self.frame_source = ttk.Frame(self.nb)
        self.frame_algo = ttk.Frame(self.nb)
        self.frame_result = ttk.Frame(self.nb)

        self.nb.add(self.frame_source, text='数据源')
        self.nb.add(self.frame_algo, text='算法')
        self.nb.add(self.frame_result, text='结果')

        self._build_source_tab()
        self._build_algo_tab()
        self._build_result_tab()

    def _set_widget_state(self, widget, state):
        try:
            if isinstance(widget, ttk.Combobox) and state == 'normal':
                widget.configure(state='readonly')
            else:
                widget.configure(state=state)
        except Exception:
            pass
        for child in widget.winfo_children():
            self._set_widget_state(child, state)

    def _build_source_tab(self):
        top = ttk.Frame(self.frame_source)
        top.pack(fill='x', padx=12, pady=10)

        ttk.Label(top, text='数据源类型:').pack(side='left')
        ttk.Radiobutton(top, text='CSV文件', variable=self.source_var, value='csv', command=self._on_source_change).pack(side='left', padx=8)
        ttk.Radiobutton(top, text='Spark数据源', variable=self.source_var, value='spark', command=self._on_source_change).pack(side='left', padx=8)

        self.csv_box = ttk.Labelframe(self.frame_source, text='CSV')
        self.csv_box.pack(fill='x', padx=12, pady=8)

        row1 = ttk.Frame(self.csv_box)
        row1.pack(fill='x', padx=10, pady=8)
        ttk.Label(row1, text='CSV路径:').pack(side='left')
        ttk.Entry(row1, textvariable=self.csv_path_var).pack(side='left', fill='x', expand=True, padx=6)
        ttk.Button(row1, text='选择文件', command=self._choose_csv).pack(side='left')
        ttk.Button(row1, text='加载CSV', command=self._load_csv).pack(side='left', padx=6)

        self.spark_box = ttk.Labelframe(self.frame_source, text='Spark')
        self.spark_box.pack(fill='x', padx=12, pady=8)

        srow1 = ttk.Frame(self.spark_box)
        srow1.pack(fill='x', padx=10, pady=6)
        ttk.Label(srow1, text='master:').pack(side='left')
        ttk.Entry(srow1, textvariable=self.spark_master_var, width=25).pack(side='left', padx=6)
        ttk.Label(srow1, text='表名(含库):').pack(side='left', padx=(12, 0))
        ttk.Entry(srow1, textvariable=self.spark_table_var).pack(side='left', fill='x', expand=True, padx=6)
        ttk.Label(srow1, text='dt过滤(可空):').pack(side='left', padx=(12, 0))
        ttk.Entry(srow1, textvariable=self.spark_dt_var, width=14).pack(side='left', padx=6)
        ttk.Button(srow1, text='测试连接', command=self._test_spark).pack(side='left')

        self.mapping_box = ttk.Labelframe(self.frame_source, text='字段映射')
        self.mapping_box.pack(fill='both', expand=True, padx=12, pady=10)

        mrow = ttk.Frame(self.mapping_box)
        mrow.pack(fill='x', padx=10, pady=10)

        ttk.Label(mrow, text='cust_id列:').grid(row=0, column=0, sticky='w')
        self.cust_col_cb = ttk.Combobox(mrow, textvariable=self.cust_col_var, values=[], state='readonly', width=26)
        self.cust_col_cb.grid(row=0, column=1, padx=6, pady=4, sticky='w')

        ttk.Label(mrow, text='event_time列:').grid(row=0, column=2, sticky='w', padx=(18, 0))
        self.event_col_cb = ttk.Combobox(mrow, textvariable=self.event_time_col_var, values=[], state='readonly', width=26)
        self.event_col_cb.grid(row=0, column=3, padx=6, pady=4, sticky='w')

        ttk.Label(mrow, text='feature列:').grid(row=1, column=0, sticky='w')
        self.feature_col_cb = ttk.Combobox(mrow, textvariable=self.feature_col_var, values=[], state='readonly', width=26)
        self.feature_col_cb.grid(row=1, column=1, padx=6, pady=4, sticky='w')

        ttk.Label(mrow, text='label列:').grid(row=1, column=2, sticky='w', padx=(18, 0))
        self.label_col_cb = ttk.Combobox(mrow, textvariable=self.label_col_var, values=[], state='readonly', width=26)
        self.label_col_cb.grid(row=1, column=3, padx=6, pady=4, sticky='w')

        ttk.Label(mrow, text='目标label值:').grid(row=2, column=0, sticky='w', pady=(10, 0))
        ttk.Entry(mrow, textvariable=self.target_label_var, width=28).grid(row=2, column=1, padx=6, pady=(10, 0), sticky='w')

        self.preview_box = ttk.Labelframe(self.mapping_box, text='数据预览(前200行)')
        self.preview_box.pack(fill='both', expand=True, padx=10, pady=10)

        self.preview_text = tk.Text(self.preview_box, height=16, wrap='none')
        self.preview_text.pack(fill='both', expand=True)

        self._on_source_change()

    def _build_algo_tab(self):
        top = ttk.Frame(self.frame_algo)
        top.pack(fill='x', padx=12, pady=10)

        ttk.Label(top, text='算法选择:').pack(side='left')
        ttk.Checkbutton(top, text='loglift', variable=self.alg_loglift_var, command=self._sync_alg_order).pack(side='left', padx=8)
        ttk.Checkbutton(top, text='PMI', variable=self.alg_pmi_var, command=self._sync_alg_order).pack(side='left', padx=8)
        ttk.Checkbutton(top, text='马尔可夫奖励', variable=self.alg_markov_var, command=self._sync_alg_order).pack(side='left', padx=8)

        mid = ttk.Frame(self.frame_algo)
        mid.pack(fill='both', expand=True, padx=12, pady=10)

        left = ttk.Labelframe(mid, text='执行顺序')
        left.pack(side='left', fill='y', padx=(0, 10))

        self.order_list = tk.Listbox(left, height=8, exportselection=False)
        self.order_list.pack(fill='both', expand=True, padx=10, pady=10)

        btns = ttk.Frame(left)
        btns.pack(fill='x', padx=10, pady=(0, 10))
        ttk.Button(btns, text='上移', command=lambda: self._move_order(-1)).pack(side='left')
        ttk.Button(btns, text='下移', command=lambda: self._move_order(1)).pack(side='left', padx=6)

        right = ttk.Labelframe(mid, text='参数配置')
        right.pack(side='left', fill='both', expand=True)

        self.param_nb = ttk.Notebook(right)
        self.param_nb.pack(fill='both', expand=True, padx=10, pady=10)

        self.tab_loglift = ttk.Frame(self.param_nb)
        self.tab_pmi = ttk.Frame(self.param_nb)
        self.tab_markov = ttk.Frame(self.param_nb)
        self.param_nb.add(self.tab_loglift, text='loglift')
        self.param_nb.add(self.tab_pmi, text='PMI')
        self.param_nb.add(self.tab_markov, text='马尔可夫奖励')

        self._build_loglift_params()
        self._build_pmi_params()
        self._build_markov_params()

        bottom = ttk.Frame(self.frame_algo)
        bottom.pack(fill='x', padx=12, pady=(0, 12))
        self.run_btn = ttk.Button(bottom, text='开始分析', command=self._start_analysis)
        self.run_btn.pack(side='right')

        self.status_var = tk.StringVar(value='')
        ttk.Label(bottom, textvariable=self.status_var).pack(side='left')

        self._sync_alg_order()

    def _build_loglift_params(self):
        f = ttk.Frame(self.tab_loglift)
        f.pack(fill='x', padx=14, pady=14)
        ttk.Label(f, text='mincount:').grid(row=0, column=0, sticky='w')
        ttk.Spinbox(f, from_=1, to=10_000_000, textvariable=self.loglift_mincount_var, width=12).grid(row=0, column=1, padx=8, pady=6, sticky='w')
        ttk.Label(f, text='平滑系数:').grid(row=1, column=0, sticky='w')
        ttk.Entry(f, textvariable=self.loglift_smoothing_var, width=14).grid(row=1, column=1, padx=8, pady=6, sticky='w')

    def _build_pmi_params(self):
        f = ttk.Frame(self.tab_pmi)
        f.pack(fill='x', padx=14, pady=14)
        ttk.Label(f, text='窗口大小(天):').grid(row=0, column=0, sticky='w')
        ttk.Spinbox(f, from_=0, to=365, textvariable=self.pmi_window_var, width=12).grid(row=0, column=1, padx=8, pady=6, sticky='w')
        ttk.Label(f, text='mincount:').grid(row=1, column=0, sticky='w')
        ttk.Spinbox(f, from_=1, to=10_000_000, textvariable=self.pmi_mincount_var, width=12).grid(row=1, column=1, padx=8, pady=6, sticky='w')
        ttk.Label(f, text='平滑系数:').grid(row=2, column=0, sticky='w')
        ttk.Entry(f, textvariable=self.pmi_smoothing_var, width=14).grid(row=2, column=1, padx=8, pady=6, sticky='w')

    def _build_markov_params(self):
        f = ttk.Frame(self.tab_markov)
        f.pack(fill='x', padx=14, pady=14)
        ttk.Label(f, text='折扣因子(gamma):').grid(row=0, column=0, sticky='w')
        ttk.Entry(f, textvariable=self.markov_gamma_var, width=14).grid(row=0, column=1, padx=8, pady=6, sticky='w')
        ttk.Label(f, text='迭代次数:').grid(row=1, column=0, sticky='w')
        ttk.Spinbox(f, from_=1, to=1000, textvariable=self.markov_iter_var, width=12).grid(row=1, column=1, padx=8, pady=6, sticky='w')
        ttk.Label(f, text='最大状态数:').grid(row=2, column=0, sticky='w')
        ttk.Spinbox(f, from_=10, to=20000, textvariable=self.markov_states_var, width=12).grid(row=2, column=1, padx=8, pady=6, sticky='w')

    def _build_result_tab(self):
        self.result_nb = ttk.Notebook(self.frame_result)
        self.result_nb.pack(fill='both', expand=True, padx=12, pady=12)

        self.empty_tab = ttk.Frame(self.result_nb)
        self.result_nb.add(self.empty_tab, text='暂无结果')
        ttk.Label(self.empty_tab, text='点击“开始分析”后在这里查看结果。').pack(padx=20, pady=20)

    def _clear_results_ui(self, show_empty=True):
        for tab_id in self.result_nb.tabs():
            self.result_nb.forget(tab_id)
        self.results.clear()
        if show_empty:
            self.result_nb.add(self.empty_tab, text='暂无结果')

    def _add_result_tab(self, name, df, value_col):
        tab = ttk.Frame(self.result_nb)
        self.result_nb.add(tab, text=name)

        top = ttk.Frame(tab)
        top.pack(fill='both', expand=True)

        left = ttk.Frame(top)
        left.pack(side='left', fill='both', expand=True)

        right = ttk.Frame(top)
        right.pack(side='left', fill='both', expand=True)

        tree = ttk.Treeview(left, columns=list(df.columns), show='headings', height=24)
        for c in df.columns:
            tree.heading(c, text=c)
            tree.column(c, width=120, anchor='w')
        vsb = ttk.Scrollbar(left, orient='vertical', command=tree.yview)
        hsb = ttk.Scrollbar(left, orient='horizontal', command=tree.xview)
        tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        tree.grid(row=0, column=0, sticky='nsew')
        vsb.grid(row=0, column=1, sticky='ns')
        hsb.grid(row=1, column=0, sticky='ew')
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)

        for _, r in df.iterrows():
            tree.insert('', 'end', values=[r[c] for c in df.columns])

        canvas = tk.Canvas(right, height=460, background='white')
        canvas.pack(fill='both', expand=True, padx=10, pady=10)

        export_row = ttk.Frame(tab)
        export_row.pack(fill='x', padx=10, pady=(0, 10))
        ttk.Button(export_row, text='导出CSV', command=lambda: self._export_df(df, 'csv')).pack(side='right')
        ttk.Button(export_row, text='导出JSON', command=lambda: self._export_df(df, 'json')).pack(side='right', padx=6)

        self._draw_bar_chart(canvas, df, value_col=value_col)
        self.results[name] = df

    def _draw_bar_chart(self, canvas, df, value_col):
        canvas.delete('all')
        if df is None or df.empty or value_col not in df.columns:
            return
        plot_df = df[['feature_name', value_col]].head(20).copy()
        plot_df = plot_df.dropna()
        if plot_df.empty:
            return

        w = int(canvas.winfo_width() or 520)
        h = int(canvas.winfo_height() or 460)
        pad_l = 220
        pad_r = 20
        pad_t = 20
        pad_b = 30
        bar_area_w = max(10, w - pad_l - pad_r)
        bar_area_h = max(10, h - pad_t - pad_b)

        values = plot_df[value_col].astype(float).tolist()
        vmax = max([abs(v) for v in values]) if values else 1.0
        if vmax == 0:
            vmax = 1.0

        n = len(values)
        bar_h = max(10, bar_area_h // max(1, n))
        y = pad_t
        for i in range(n):
            name = str(plot_df.iloc[i]['feature_name'])
            val = float(plot_df.iloc[i][value_col])
            bw = int(bar_area_w * (abs(val) / vmax)) if vmax != 0 else 0
            y0 = y + i * bar_h
            y1 = y0 + bar_h - 2
            canvas.create_text(pad_l - 8, (y0 + y1) / 2, text=name[:28], anchor='e', fill='#333333')
            fill = '#16a34a' if val >= 0 else '#ef4444'
            canvas.create_rectangle(pad_l, y0, pad_l + bw, y1, fill=fill, outline='')
            canvas.create_text(pad_l + bw + 6, (y0 + y1) / 2, text=f'{val:.4g}', anchor='w', fill='#111111')

    def _export_df(self, df, fmt):
        if df is None or df.empty:
            messagebox.showwarning('导出失败', '当前结果为空')
            return
        if fmt == 'csv':
            path = filedialog.asksaveasfilename(defaultextension='.csv', filetypes=[('CSV', '*.csv')])
            if not path:
                return
            df.to_csv(path, index=False, encoding='utf-8-sig')
        elif fmt == 'json':
            path = filedialog.asksaveasfilename(defaultextension='.json', filetypes=[('JSON', '*.json')])
            if not path:
                return
            df.to_json(path, orient='records', force_ascii=False, indent=2)

    def _on_source_change(self):
        is_csv = self.source_var.get() == 'csv'
        self._set_widget_state(self.csv_box, 'normal' if is_csv else 'disabled')
        self._set_widget_state(self.spark_box, 'normal' if not is_csv else 'disabled')

        if is_csv and self.csv_df is not None:
            self._apply_columns(list(self.csv_df.columns))
        elif (not is_csv) and self.spark_columns:
            self._apply_columns(self.spark_columns)

    def _apply_columns(self, cols):
        cols = list(cols or [])
        self.cust_col_cb.configure(values=cols)
        self.event_col_cb.configure(values=cols)
        self.feature_col_cb.configure(values=cols)
        self.label_col_cb.configure(values=cols)

        if self.cust_col_var.get() not in cols and cols:
            self.cust_col_var.set(cols[0])
        if self.event_time_col_var.get() not in cols and cols:
            self.event_time_col_var.set(cols[0])
        if (not self.feature_col_var.get()) and cols:
            self.feature_col_var.set(cols[0])
        if (not self.label_col_var.get()) and cols:
            self.label_col_var.set(cols[0])

    def _choose_csv(self):
        path = filedialog.askopenfilename(filetypes=[('CSV', '*.csv'), ('All', '*.*')])
        if path:
            self.csv_path_var.set(path)

    def _load_csv(self):
        path = self.csv_path_var.get().strip()
        if not path:
            messagebox.showwarning('提示', '请选择CSV文件')
            return
        try:
            df = pd.read_csv(path)
        except Exception:
            try:
                df = pd.read_csv(path, encoding='utf-8-sig')
            except Exception as e:
                messagebox.showerror('加载失败', str(e))
                return

        if df is None or df.empty:
            messagebox.showwarning('提示', 'CSV为空或读取失败')
            return
        self.csv_df = df
        self._apply_columns(list(df.columns))
        self._show_preview(df)
        messagebox.showinfo('成功', f'已加载CSV，行数={len(df)}，列数={len(df.columns)}')

    def _show_preview(self, df):
        self.preview_text.delete('1.0', tk.END)
        try:
            head = df.head(200)
            self.preview_text.insert(tk.END, head.to_string(index=False))
        except Exception as e:
            self.preview_text.insert(tk.END, f'预览失败: {e}')

    def _ensure_spark(self):
        if SparkSession is None or F is None:
            raise RuntimeError('当前环境未安装pyspark，无法使用Spark数据源')
        if self.spark is not None:
            return self.spark
        master = self.spark_master_var.get().strip()
        if not master:
            master = 'local[*]'
        self.spark = (
            SparkSession.builder
            .appName('feature_weight_gui')
            .master(master)
            .enableHiveSupport()
            .getOrCreate()
        )
        return self.spark

    def _test_spark(self):
        try:
            spark = self._ensure_spark()
            table = self.spark_table_var.get().strip()
            if not table:
                messagebox.showwarning('提示', '请输入表名')
                return
            df = spark.table(table)
            self.spark_columns = list(df.columns)
            self._apply_columns(self.spark_columns)
            self.preview_text.delete('1.0', tk.END)
            self.preview_text.insert(tk.END, df.limit(200).toPandas().to_string(index=False))
            messagebox.showinfo('成功', f'连接成功，列数={len(self.spark_columns)}')
        except Exception as e:
            messagebox.showerror('连接失败', str(e))

    def _sync_alg_order(self):
        selected = []
        if self.alg_loglift_var.get():
            selected.append('loglift')
        if self.alg_pmi_var.get():
            selected.append('PMI')
        if self.alg_markov_var.get():
            selected.append('马尔可夫奖励')

        existing = list(self.order_list.get(0, tk.END))
        new_list = [x for x in existing if x in selected]
        for x in selected:
            if x not in new_list:
                new_list.append(x)

        self.order_list.delete(0, tk.END)
        for x in new_list:
            self.order_list.insert(tk.END, x)

    def _move_order(self, delta):
        idxs = self.order_list.curselection()
        if not idxs:
            return
        idx = idxs[0]
        new_idx = idx + int(delta)
        if new_idx < 0 or new_idx >= self.order_list.size():
            return
        val = self.order_list.get(idx)
        self.order_list.delete(idx)
        self.order_list.insert(new_idx, val)
        self.order_list.selection_clear(0, tk.END)
        self.order_list.selection_set(new_idx)

    def _validate_inputs(self):
        feature_col = self.feature_col_var.get().strip()
        label_col = self.label_col_var.get().strip()
        cust_col = self.cust_col_var.get().strip()
        event_col = self.event_time_col_var.get().strip()
        target_label = self.target_label_var.get().strip()

        if not cust_col or not event_col or not feature_col or not label_col:
            raise ValueError('字段映射未完整填写')
        if not target_label:
            raise ValueError('请输入目标label值')

        alg_order = list(self.order_list.get(0, tk.END))
        if not alg_order:
            raise ValueError('请至少选择一种算法')

        if '马尔可夫奖励' in alg_order and len(alg_order) > 1:
            ok = messagebox.askyesno('确认', '马尔可夫奖励建议单独运行，是否仅运行马尔可夫奖励？')
            if ok:
                alg_order = ['马尔可夫奖励']
                self.alg_loglift_var.set(0)
                self.alg_pmi_var.set(0)
                self.alg_markov_var.set(1)
                self.order_list.delete(0, tk.END)
                self.order_list.insert(tk.END, '马尔可夫奖励')
            else:
                raise ValueError('已取消执行')

        return cust_col, event_col, feature_col, label_col, target_label, alg_order

    def _start_analysis(self):
        try:
            cust_col, event_col, feature_col, label_col, target_label, alg_order = self._validate_inputs()
        except Exception as e:
            messagebox.showwarning('输入校验失败', str(e))
            return

        source_type = self.source_var.get()
        csv_df = self.csv_df
        spark_master = self.spark_master_var.get().strip()
        spark_table = self.spark_table_var.get().strip()
        spark_dt = self.spark_dt_var.get().strip()
        if spark_dt == '':
            spark_dt = None

        loglift_mincount = int(self.loglift_mincount_var.get())
        loglift_smoothing = float(self.loglift_smoothing_var.get())
        pmi_window = int(self.pmi_window_var.get())
        pmi_mincount = int(self.pmi_mincount_var.get())
        pmi_smoothing = float(self.pmi_smoothing_var.get())
        markov_gamma = float(self.markov_gamma_var.get())
        markov_iter = int(self.markov_iter_var.get())
        markov_states = int(self.markov_states_var.get())

        self.run_btn.configure(state='disabled')
        self.status_var.set('运行中...')
        self._clear_results_ui(show_empty=True)

        state = {'done': False, 'result': None}

        def worker():
            try:
                if source_type == 'csv':
                    if csv_df is None:
                        raise RuntimeError('CSV尚未加载')
                    base_pdf = build_base_df_pandas(
                        df=csv_df,
                        cust_id_col=cust_col,
                        event_time_col=event_col,
                        feature_col=feature_col,
                        label_col=label_col
                    )
                    mapping = build_mapping_dict_pandas(base_pdf)
                    if target_label not in mapping:
                        raise RuntimeError(f'label不存在: {target_label}')
                    target_features = mapping[target_label]

                    feature_pdf = build_feature_userday_pandas(base_pdf)

                    out = []
                    for alg in alg_order:
                        if alg == 'loglift':
                            label_pdf = build_label_userday_pandas(feature_pdf, target_features)
                            res, pglobal = calc_loglift_pandas(
                                feature_df=feature_pdf,
                                label_df=label_pdf,
                                mincount=loglift_mincount,
                                smoothing=loglift_smoothing
                            )
                            res = res[~res['feature_name'].isin(target_features)].copy()
                            out.append(('loglift', res, 'loglift'))
                        elif alg == 'PMI':
                            label_pdf = build_window_label_pandas(
                                feature_df=feature_pdf,
                                target_features=target_features,
                                window_size=pmi_window
                            )
                            res = calc_pmi_pandas(
                                feature_df=feature_pdf,
                                label_df=label_pdf,
                                mincount=pmi_mincount,
                                smoothing=pmi_smoothing
                            )
                            res = res[~res['feature_name'].isin(target_features)].copy()
                            out.append(('PMI', res, 'pmi'))
                        elif alg == '马尔可夫奖励':
                            res = calc_markov_reward_pandas(
                                base_df=base_pdf,
                                target_features=target_features,
                                gamma=markov_gamma,
                                max_iter=markov_iter,
                                max_states=markov_states
                            )
                            res = res[~res['feature_name'].isin(target_features)].copy()
                            out.append(('马尔可夫奖励', res, 'markov_reward'))
                    return out

                if SparkSession is None or F is None:
                    raise RuntimeError('当前环境未安装pyspark，无法使用Spark数据源')

                master = spark_master if spark_master else 'local[*]'
                if self.spark is None:
                    self.spark = (
                        SparkSession.builder
                        .appName('feature_weight_gui')
                        .master(master)
                        .enableHiveSupport()
                        .getOrCreate()
                    )
                spark = self.spark
                table = spark_table
                if not table:
                    raise RuntimeError('请输入表名')

                base_df = build_base_df(
                    spark=spark,
                    table_name=table,
                    feature_col=feature_col,
                    label_col=label_col,
                    dt_value=spark_dt
                ).cache()
                if base_df.count() == 0:
                    raise RuntimeError('基础数据为空')

                mapping_df = build_mapping_df(base_df)
                mapping_dict = mapping_df_to_dict(mapping_df)
                if target_label not in mapping_dict:
                    raise RuntimeError(f'label不存在: {target_label}')
                target_features = mapping_dict[target_label]

                feature_df = (
                    base_df.select('cust_id', 'day_date', 'day_id', 'feature_name')
                    .dropDuplicates()
                    .cache()
                )

                event_df = base_df.select('cust_id', 'event_ts', 'feature_name')

                out = []
                for alg in alg_order:
                    if alg == 'loglift':
                        label_df = build_target_label_df(feature_df, target_features)
                        res_df, pglobal = calc_loglift(
                            feature_df=feature_df,
                            label_df=label_df,
                            mincount=loglift_mincount,
                            smoothing=loglift_smoothing
                        )
                        res_df = res_df.where(~F.col('feature_name').isin(target_features))
                        out.append(('loglift', res_df.toPandas(), 'loglift'))
                    elif alg == 'PMI':
                        label_df = build_window_label_df(
                            feature_df=feature_df,
                            target_features=target_features,
                            window_size=pmi_window
                        )
                        res_df = calc_pmi(
                            feature_df=feature_df,
                            label_df=label_df,
                            mincount=pmi_mincount,
                            smoothing=pmi_smoothing
                        )
                        res_df = res_df.where(~F.col('feature_name').isin(target_features))
                        out.append(('PMI', res_df.toPandas(), 'pmi'))
                    elif alg == '马尔可夫奖励':
                        scores = calc_markov_reward_spark(
                            event_df=event_df,
                            target_features=target_features,
                            gamma=markov_gamma,
                            max_iter=markov_iter,
                            max_states=markov_states
                        )
                        res_pdf = pd.DataFrame([{'feature_name': k, 'markov_reward': v} for k, v in scores.items()])
                        res_pdf = res_pdf.sort_values(['markov_reward', 'feature_name'], ascending=[False, True])
                        res_pdf = res_pdf[~res_pdf['feature_name'].isin(target_features)].copy()
                        out.append(('马尔可夫奖励', res_pdf, 'markov_reward'))
                return out

            except Exception as e:
                return e, traceback.format_exc()

        def on_done(result):
            self.run_btn.configure(state='normal')
            if isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], Exception):
                self.status_var.set('失败')
                messagebox.showerror('运行失败', f'{result[0]}\n\n{result[1]}')
                self._clear_results_ui(show_empty=True)
                return

            self.status_var.set('完成')
            self._clear_results_ui(show_empty=False)
            for name, df, value_col in result:
                if isinstance(df, pd.DataFrame):
                    show_df = df.copy()
                else:
                    show_df = pd.DataFrame(df)
                self._add_result_tab(name, show_df.head(500), value_col=value_col)

            self.result_nb.bind('<<NotebookTabChanged>>', self._on_result_tab_changed)
            self.root.after(200, self._refresh_charts)
            self.nb.select(self.frame_result)

        def run_in_thread():
            state['result'] = worker()
            state['done'] = True

        def poll():
            if not state['done']:
                self.root.after(120, poll)
                return
            on_done(state['result'])

        threading.Thread(target=run_in_thread, daemon=True).start()
        self.root.after(120, poll)

    def _on_result_tab_changed(self, _evt):
        self._refresh_charts()

    def _refresh_charts(self):
        try:
            tab_id = self.result_nb.select()
            tab = self.root.nametowidget(tab_id)

            def find_canvases(node):
                out = []
                if isinstance(node, tk.Canvas):
                    out.append(node)
                for ch in node.winfo_children():
                    out.extend(find_canvases(ch))
                return out

            canvases = find_canvases(tab)
            name = self.result_nb.tab(tab_id, 'text')
            df = self.results.get(name)
            value_col = None
            if name == 'loglift':
                value_col = 'loglift'
            elif name == 'PMI':
                value_col = 'pmi'
            elif name == '马尔可夫奖励':
                value_col = 'markov_reward'
            if value_col and canvases:
                for c in canvases:
                    self._draw_bar_chart(c, df, value_col)
        except Exception:
            pass


def main():
    if SparkSession is None:
        raise RuntimeError('未安装pyspark，无法运行CLI模式；请使用GUI的CSV数据源或安装pyspark')
    print('=== 单目标 LogLift 计算 ===')
    print(f'表: {TABLE_NAME}')

    feature_col = ask_text('feature列名(如 小类): ')
    label_col = ask_text('label列名(如 大类): ')
    target_label = ask_text('目标label(如 理财): ')

    dt_value = input('dt过滤(回车跳过): ').strip()
    if dt_value == '':
        dt_value = None

    output_dir = ask_text('输出目录: ')

    spark = (
        SparkSession.builder
        .appName('loglift_single_target')
        .enableHiveSupport()
        .getOrCreate()
    )

    run_dynamic_loglift(
        spark=spark,
        table_name=TABLE_NAME,
        feature_col=feature_col,
        label_col=label_col,
        target_label=target_label,
        dt_value=dt_value,
        output_dir=output_dir
    )


if __name__ == '__main__':
    if '--cli' in sys.argv:
        main()
    else:
        root = tk.Tk()
        LogLiftGuiApp(root)
        root.mainloop()
