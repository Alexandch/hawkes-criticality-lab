"""Explain unchanged experiment results with Russian labels for the main report."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from critical_processes.selected_training import sha,write_json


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
    write_json(assets/'defense_manifest.json',dict(renderer_sha256=sha(Path(__file__)),
        source_sha256={p.relative_to(root).as_posix():sha(p) for p in [process_file, alarms_file, estimation_file, warning_file]},
        assets=[dict(file=p.relative_to(root).as_posix(),sha256=sha(p)) for p in [first, estimation_plot, warning_plot, second]]))
    print('Rendered four figures with Russian labels from saved experiment results.')


if __name__=='__main__':main()
