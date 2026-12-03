"""Explain unchanged experiment results with Russian labels for the main report."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from critical_processes.selected_training import sha,write_json


def render_examples(source, protocol_file, target):
    protocol = json.loads(protocol_file.read_text(encoding='utf-8'))
    ratios = protocol['ratios']
    days = np.arange(1, 121)
    with np.load(source) as samples:
        all_counts = samples['counts']
        series = [all_counts[ratios.index(ratio) * protocol['replicates'], :len(days)]
                  for ratio in (0, .97)]
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 3.65), sharex=True, sharey=True, layout='constrained')
    for axis, counts, name, color in zip(axes, series, ('Пуассон, n = 0', 'Хоукс, n = 0.97'), ('#8c969f', '#315f8a')):
        axis.bar(days, counts, color=color, width=.9)
        axis.set_title(name, loc='left')
        axis.grid(axis='y', alpha=.2)
        axis.set_xlim(0, 121)
    axes[-1].set_xlabel('Сутки наблюдения')
    fig.supylabel('Число событий за сутки', fontsize=11)
    fig.savefig(target, dpi=180)
    plt.close(fig)


def render_background(source, target):
    data = pd.read_csv(source).query('scenario == "seasonal" and target_rate == 20 and window_days == 360').set_index('method')
    values = data.loc[['constant_joint', 'oracle_fixed', 'past_shape_joint'], 'mean_n_hat_valid'].to_numpy()
    fig, ax = plt.subplots(figsize=(9.4, 2.45), layout='constrained')
    ax.barh(range(3), values, color=['#a45f3c', '#8c969f', '#315f8a'], height=.56)
    ax.set_yticks(range(3), ['Считали фон постоянным', 'Знали точный фон', 'Учитывали календарь\nпо прошлым данным'])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel('Средняя оценка n')
    ax.set_title('Сезонный пуассоновский поток, истинное n = 0')
    ax.grid(axis='x', alpha=.2)
    for index, value in enumerate(values):
        ax.text(value + .015, index, f'{value:.4f}', va='center')
    fig.savefig(target, dpi=180)
    plt.close(fig)


def render_clusters(source, target):
    data = pd.read_csv(source).sort_values('n')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    n = np.linspace(0, data['n'].max(), 200)
    axes[0].plot(n, 1 / (1 - n), color='#8c969f', linewidth=2, label='Теория')
    axes[0].scatter(data['n'], data['mean_size'], color='#315f8a', zorder=3, label='Имитация')
    axes[0].set_ylabel('Средний размер, событий')
    axes[0].set_title('Средний размер цепочки')
    axes[0].legend(loc='upper left', frameon=False)
    axes[1].plot(data['n'], 100 * data['probability_size_ge_100'], '-o', color='#315f8a')
    axes[1].set_title('Цепочки из 100 событий и больше')
    axes[1].set_ylabel('Доля цепочек, %')
    for axis in axes:
        axis.set_xlabel('Сила самовозбуждения n')
        axis.set_xlim(-.025, 1.02)
        axis.set_ylim(bottom=0)
        axis.grid(alpha=.2)
    fig.savefig(target, dpi=180)
    plt.close(fig)


def render_city_errors(source, target):
    data = pd.read_csv(source).query('split == "test2026" and information_lag_days == 7')
    cities = ['chicago', 'san_francisco']
    values = data.pivot(index='city', columns='method', values='mae').loc[cities]
    fig, ax = plt.subplots(figsize=(9.4, 2.95), layout='constrained')
    methods = [('seasonal', 'Календарный фон', '#b7c1c9'),
               ('recent_calendar', 'Фон с поправкой', '#7d8b98'),
               ('neural_ensemble', 'Нейросеть', '#315f8a')]
    for index, (method, label, color) in enumerate(methods):
        positions = np.arange(len(cities)) + (index - 1) * .22
        bars = ax.bar(positions, values[method], width=.2, color=color, label=label)
        ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=10)
    ax.set_xticks(range(len(cities)), ['Чикаго', 'Сан-Франциско'])
    ax.set_ylabel('Средняя ошибка, событий')
    ax.set_ylim(0, 3.05)
    ax.grid(axis='y', alpha=.2)
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=3, frameon=False)
    fig.savefig(target, dpi=180)
    plt.close(fig)


def render_austin_criteria(source, target):
    data = pd.read_csv(source).query('scenario == "primary" and group == "all"').set_index('role')
    rows = data.loc[['selected', 'baseline', 'weather_ablation']]
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.7), layout='constrained', sharex=True)
    metrics = [('precision', 'Верные среди тревог', 30), ('recall', 'Найденные повышения', 10),
               ('fpr', 'Ложные среди обычных', 5)]
    for index, (axis, (metric, title, cutoff)) in enumerate(zip(axes, metrics)):
        values = 100 * rows[metric].to_numpy()
        axis.barh(range(3), values, color=['#315f8a', '#8c969f', '#4b827c'], height=.55)
        axis.axvline(cutoff, color='#ad6044', linestyle='--', linewidth=1.5)
        axis.set_yticks(range(3), ['Основная сеть', 'Простой фон', 'Сеть без погоды'] if index == 0 else [''] * 3)
        axis.invert_yaxis()
        axis.set_title(title, fontsize=11)
        axis.set_xlim(0, 34)
        axis.set_xticks([0, 10, 20, 30])
        axis.set_xlabel('%')
        for row, value in enumerate(values):
            axis.text(value + .65, row, f'{value:.1f}', va='center', fontsize=10)
    fig.savefig(target, dpi=180)
    plt.close(fig)


def render_dispatch(source, target):
    data = pd.read_csv(source).query('split == "reused2026" and scenario == "primary" and group == "all"').set_index('method')
    rows = data.loc[['base_nb', 'cad_nb']]
    fig, ax = plt.subplots(figsize=(9.4, 2.3), layout='constrained')
    correct = rows['true_positives'].to_numpy()
    false = rows['false_positives'].to_numpy()
    true_bars = ax.barh([0, 1], correct, height=.5, color='#315f8a', label='Верные тревоги')
    false_bars = ax.barh([0, 1], false, left=correct, height=.5, color='#8c969f', label='Ложные тревоги')
    for bars in (true_bars, false_bars):
        ax.bar_label(bars, label_type='center', color='white', fontweight='bold')
    ax.set_yticks([0, 1], ['Без обращений', 'С обращениями'])
    ax.invert_yaxis()
    ax.set_xlabel('Число тревог')
    ax.set_xlim(0, 1310)
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.02), ncol=2, frameon=False)
    fig.savefig(target, dpi=180)
    plt.close(fig)


def render_estimation(source, target):
    data = pd.read_csv(source).query('true_n == 0.95 and target_rate == 20').sort_values('window_days')
    days = data['window_days']
    errors = data['mae_valid']
    fig, ax = plt.subplots(figsize=(8.6, 2.65), layout='constrained')
    ax.plot(days, errors, color='#315f8a', marker='o', linewidth=2)
    for day, error in zip(days, errors):
        ax.annotate(f'{error:.4f}', (day, error), xytext=(6, 6),
                    textcoords='offset points', ha='left')
    ax.set_xticks(days)
    ax.set_xlim(0, 420)
    ax.set_ylim(0, 0.19)
    ax.set_yticks([0, .05, .10, .15])
    ax.set_xlabel('Длина наблюдения, суток')
    ax.set_ylabel('Средняя ошибка оценки n')
    ax.set_title('Задано n = 0.95, в среднем 20 событий в сутки')
    ax.grid(axis='y', alpha=.24)
    fig.savefig(target, dpi=180)
    plt.close(fig)


def render_warning(source, target):
    metrics = json.loads(source.read_text(encoding='utf-8'))
    rules = [metrics['warning__ensemble__family_confident'],
             metrics['warning__ensemble__family_nominal_sensitivity']]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.25), layout='constrained', sharex=True)
    columns = [
        ('clean_event_detection_probability', 'Обнаруженные заранее\nпереходы, %'),
        ('maximum_family_false_alarm_probability', 'Потоки с ложной тревогой, %\nМаксимум среди групп'),
    ]
    for index, (axis, (key, title)) in enumerate(zip(axes, columns)):
        values = [100 * rule[key] for rule in rules]
        axis.barh([0, 1], values, color=['#315f8a', '#8c969f'], height=.52)
        axis.invert_yaxis()
        axis.set_yticks([0, 1], ['Строгое правило', 'Менее строгое'] if index == 0 else ['', ''])
        axis.set_xlim(0, 6.15)
        axis.set_xticks(range(6))
        axis.set_title(title)
        axis.grid(axis='x', alpha=.2)
        for row, value in enumerate(values):
            axis.text(value + .12, row, f'{value:.2f}%', va='center')
    fig.savefig(target, dpi=180)
    plt.close(fig)


def main():
    root=Path(__file__).resolve().parents[1];assets=root/'report/assets'
    process_file=root/'results/indicators_final/summary.csv';alarms_file=root/'results/selective_austin_detector/metrics.csv'
    data=pd.read_csv(process_file).set_index('true_n');plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
    fig,axes=plt.subplots(1,2,figsize=(10,4.1),layout='constrained')
    names=['Без самовозбуждения\nn = 0','Сильное самовозбуждение\nn = 0.97']
    for ax,column,title in zip(axes,['variance','lag1_autocorrelation'],['Разброс дневного количества','Похожесть соседних дней']):
        values=data.loc[[0.,.97],column].to_numpy();ax.bar([0,1],values,color=['#8c969f','#315f8a']);ax.set_xticks([0,1],names,fontsize=9)
        ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.axhline(0,color='#777777',linewidth=.6)
        for i,value in enumerate(values):ax.text(i,value+.025*max(values),f'{value:.3f}',ha='center',va='bottom')
        ax.set_ylim(min(-.08*max(values),values.min()*1.5),max(values)*1.2)
    fig.suptitle('4 000 искусственных потоков; ожидается по 2 события в сутки',fontsize=12)
    first=assets/'defense_process.png';fig.savefig(first,dpi=180);plt.close(fig)
    data=pd.read_csv(alarms_file);selected=data.query("scenario=='primary' and group=='all'")
    rows=[selected[selected.role==role].iloc[0] for role in ['monthly_neural','selected']]
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    for ax,column,title in zip(axes,['precision','recall','fpr'],['Верные среди всех\nтревог, %','Найдено среди всех\nповышений, %','Ложные среди обычных\nинтервалов, %']):
        values=[float(row[column])*100 for row in rows];ax.barh([0,1],values,color=['#8c969f','#315f8a']);ax.set_ylim(1.6,-.6)
        ax.set_yticks([0,1],['Прежнее\nмесячное правило','Более строгое\nнедельное правило'] if column=='precision' else ['',''],fontsize=10)
        ax.set_title(title,fontsize=11);ax.grid(axis='x',alpha=.2);ax.set_xlim(0,max(values)*1.2)
        for i,value in enumerate(values):ax.text(value*.45,i,f'{value:.1f}',ha='center',va='center',color='white',fontweight='bold')
    fig.suptitle('Одна сеть и одни данные: Остин, январь–август 2026',fontsize=12)
    second=assets/'defense_alarm.png';fig.savefig(second,dpi=180);plt.close(fig)
    estimation_file = root/'results/n_estimation_accuracy/summary.csv'
    warning_file = root/'results/extended_neural/metrics.json'
    estimation_plot = assets/'defense_estimation.png'
    warning_plot = assets/'defense_warning.png'
    render_estimation(estimation_file, estimation_plot)
    render_warning(warning_file, warning_plot)
    indicators_protocol = root/'results/indicators_final/protocol.json'
    examples_file = root/'results/indicators_final/counts.npz'
    background_file = root/'results/background_comparison/summary.csv'
    clusters_file = root/'results/genealogical_clusters/summary.csv'
    city_file = root/'results/spatiotemporal_forecast/test_metrics.csv'
    criteria_file = root/'results/delay_forecast_detector/metrics.csv'
    dispatch_file = root/'results/cad_context_detector/metrics.csv'
    examples_plot = assets/'defense_examples.png'
    background_plot = assets/'defense_background.png'
    clusters_plot = assets/'defense_clusters.png'
    city_plot = assets/'defense_city_errors.png'
    criteria_plot = assets/'defense_austin_criteria.png'
    dispatch_plot = assets/'defense_dispatch.png'
    render_examples(examples_file, indicators_protocol, examples_plot)
    render_background(background_file, background_plot)
    render_clusters(clusters_file, clusters_plot)
    render_city_errors(city_file, city_plot)
    render_austin_criteria(criteria_file, criteria_plot)
    render_dispatch(dispatch_file, dispatch_plot)
    sources = [examples_file, indicators_protocol, process_file, estimation_file, background_file,
               clusters_file, warning_file, city_file, criteria_file, alarms_file, dispatch_file]
    figures = [examples_plot, first, estimation_plot, background_plot, clusters_plot,
               warning_plot, city_plot, criteria_plot, second, dispatch_plot]
    write_json(assets/'defense_manifest.json',dict(renderer_sha256=sha(Path(__file__)),
        source_sha256={p.relative_to(root).as_posix():sha(p) for p in sources},
        assets=[dict(file=p.relative_to(root).as_posix(),sha256=sha(p)) for p in figures]))
    print(f'Rendered {len(figures)} figures with Russian labels from saved experiment results.')


if __name__=='__main__':main()
