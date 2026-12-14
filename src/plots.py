"""Графики по сохранённым метрикам и выбранному K."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from .data import ROOT


def main():
    r=ROOT/'reports'
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    metrics=json.loads((r/'sentiment_metrics.json').read_text())
    fig,ax=plt.subplots(figsize=(6,5))
    import numpy as np
    ConfusionMatrixDisplay(np.array(metrics['confusion_matrix']),display_labels=['Негативный','Нейтральный','Позитивный']).plot(ax=ax,cmap='Blues',colorbar=False)
    ax.set(title='Тональность: тест на новых товарах',xlabel='Предсказанная метка',ylabel='Оценка покупателя')
    fig.tight_layout();fig.savefig(r/'confusion_matrix.png',dpi=160);plt.close(fig)
    split=pd.read_csv(r/'split_ids.csv')
    counts=pd.crosstab(split.true if 'true' in split else split.label,split.split).reindex(['negative','neutral','positive'])
    counts.index=['Негативный','Нейтральный','Позитивный']
    fig,ax=plt.subplots(figsize=(8,4))
    counts[['train','test']].plot.bar(ax=ax,color=['#36688d','#c77538'],rot=0)
    ax.set(title='Распределение классов после очистки',ylabel='Число отзывов',xlabel='')
    ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(r/'class_distribution.png',dpi=160);plt.close(fig)
    interpretation=json.loads((r/'topic_interpretation.json').read_text())
    selected=interpretation['selected_k']
    words=pd.read_csv(r/'topic_words.csv')
    fig,axes=plt.subplots((selected+1)//2,2,figsize=(12,3.2*((selected+1)//2)))
    for topic,ax in enumerate(axes.flat):
        if topic>=selected:ax.axis('off');continue
        part=words[(words.k==selected)&(words.topic==topic)].sort_values('rank',ascending=False)
        ax.barh(part.term,part.probability,color='#36688d')
        ax.set(title=f"{topic+1}. {interpretation['labels'][str(selected)][str(topic)]}",xlabel='Вес слова / сумма весов темы')
        ax.grid(axis='x',alpha=.15)
    fig.suptitle(f'LDA (K={selected}): рабочие названия по словам и примерам',fontsize=14)
    fig.tight_layout(rect=(0,0,1,.97));fig.savefig(r/'topic_words.png',dpi=160);plt.close(fig)
    comparison=pd.read_csv(r/'lda_comparison.csv')
    fig,ax=plt.subplots(figsize=(7,4))
    ax.plot(comparison.k,comparison.train_perplexity,'o-',label='Обучающие документы')
    ax.plot(comparison.k,comparison.validation_perplexity,'o-',label='Новые товары: validation')
    ax.set(xlabel='Число тем K',ylabel='Перплексия',xticks=[4,6,8],title='LDA: численная оценка кандидатов')
    ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(r/'lda_comparison.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    main()
