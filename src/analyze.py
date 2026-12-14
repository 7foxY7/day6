"""TF–IDF sentiment baseline и LDA; запуск: python -m src.analyze."""
import json
import platform
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .data import LABELS, ROOT, grouped_split, prepare, save_json, sha

# Только для тематической модели. Отрицания не/ни в список не входят.
TOPIC_STOPWORDS = sorted(set('и в во на с со к ко у о об по из за от до для а но или что чтобы как так это этой этот эти того то он она они его ее их мы вы я ты мне мне мне меня нас вам вас мой моя свои свой себя бы был была были быть есть еще уже же ли вот очень просто также тут там при после перед через'.split()))


def sentiment_model():
    return Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=.98,
                                 max_features=50000, sublinear_tf=True)),
        ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced',
                                          random_state=42, C=1.0)),
    ])


def class_report(y, prediction):
    return classification_report(y, prediction, labels=LABELS, output_dict=True, zero_division=0)


def main():
    for folder in ['reports', 'models', 'data']:
        (ROOT / folder).mkdir(exist_ok=True)
    frame = prepare()
    train, test = grouped_split(frame)
    topic_fit, topic_validation = grouped_split(train, folds=5)
    config = {'seed': 42, 'splitter': 'StratifiedGroupKFold first fold, shuffle=True, n_splits=4',
              'sentiment': {'ngram_range': [1,2], 'min_df': 2, 'max_df': .98,
                            'max_features': 50000, 'sublinear_tf': True, 'C': 1.0,
                            'class_weight': 'balanced', 'max_iter': 1000, 'tuned': False},
              'label_mapping': {'1-2': 'negative', '3': 'neutral', '4-5': 'positive'},
              'input_fields': ['text', 'pros', 'cons'],
              'excluded_features': ['rating', 'review_id', 'product_id', 'category', 'date'],
              'topic_candidates': [4,6,8], 'topic_iterations': 15,
              'topic_fit_protocol': 'First 5-fold grouped split within sentiment train; no sentiment test texts used.',
              'topic_stopwords': TOPIC_STOPWORDS,
              'groups_overlap': 0, 'normalized_text_overlap': 0,
              'source_hashes': {f: sha(ROOT / f'data/{f}') for f in ['filtered.csv','reviews.csv']},
              'splits': {name: {'rows': len(part), 'products': part.product_id.nunique(),
                                'classes': part.label.value_counts().astype(int).to_dict()}
                         for name,part in [('train',train),('test',test),('topic_fit',topic_fit),('topic_validation',topic_validation)]}}
    save_json(ROOT / 'reports/protocol.json', config)
    splits = pd.concat([train.assign(split='train'), test.assign(split='test')])
    splits[['review_id','product_id','label','split']].to_csv(ROOT / 'reports/split_ids.csv', index=False)
    pd.concat([topic_fit.assign(split='topic_fit'),topic_validation.assign(split='topic_validation')])[['review_id','product_id','split']].to_csv(ROOT / 'reports/topic_split_ids.csv', index=False)
    print('Split:', config['splits'], flush=True)
    model = sentiment_model()
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(train.text_normalized, train.label)
    convergence = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    if convergence:
        raise RuntimeError('Model has not converged; inspect training before evaluating test')
    training_seconds = time.perf_counter() - start
    baseline = DummyClassifier(strategy='most_frequent').fit(train.text_normalized, train.label)
    # Конфигурация зафиксирована до этого единственного финального предсказания.
    probabilities = model.predict_proba(test.text_normalized)
    classes = model.named_steps['classifier'].classes_
    prediction = classes[probabilities.argmax(axis=1)]
    dummy_pred = baseline.predict(test.text_normalized)
    metrics = {'baseline': class_report(test.label, dummy_pred), 'logistic_regression': class_report(test.label, prediction),
               'confusion_matrix': confusion_matrix(test.label, prediction, labels=LABELS).tolist(),
               'class_order': LABELS, 'train_seconds': training_seconds,
               'vocabulary_size': len(model.named_steps['tfidf'].vocabulary_),
               'iterations': model.named_steps['classifier'].n_iter_.tolist(),
               'convergence_warnings': convergence, 'test_prediction_passes': 1}
    save_json(ROOT / 'reports/sentiment_metrics.json', metrics)
    result = test[['review_id','product_id','label']].rename(columns={'label':'true'}).copy()
    result['pred'] = prediction
    result['baseline_pred'] = dummy_pred
    for i,c in enumerate(classes):
        result[f'prob_{c}'] = probabilities[:,i]
    result.to_csv(ROOT / 'reports/test_predictions.csv', index=False)
    errors = result[result.true != result.pred].merge(test[['review_id','rating','text']], on='review_id')
    errors.to_csv(ROOT / 'data/errors_private.csv', index=False)
    coefficients=[]
    terms=model.named_steps['tfidf'].get_feature_names_out()
    for label, weights in zip(classes,model.named_steps['classifier'].coef_):
        for idx in weights.argsort()[-15:][::-1]:
            coefficients.append({'label':label,'term':terms[idx],'coefficient':float(weights[idx])})
    pd.DataFrame(coefficients).to_csv(ROOT / 'reports/class_words.csv',index=False)
    joblib.dump(model, ROOT / 'models/sentiment.joblib', compress=3)
    print('Sentiment macro-F1:', metrics['logistic_regression']['macro avg']['f1-score'],
          'baseline:',metrics['baseline']['macro avg']['f1-score'],flush=True)
    vectorizer=CountVectorizer(max_df=.9,min_df=2,max_features=30000,
                              ngram_range=(1,1),stop_words=TOPIC_STOPWORDS)
    bow=vectorizer.fit_transform(topic_fit.text_normalized)
    heldout=vectorizer.transform(topic_validation.text_normalized)
    terms=vectorizer.get_feature_names_out()
    joblib.dump(vectorizer,ROOT/'models/topic_vectorizer.joblib',compress=3)
    candidates=[]; topic_words=[]; examples=[]
    for k in [4,6,8]:
        start=time.perf_counter()
        lda=LatentDirichletAllocation(n_components=k,max_iter=15,learning_method='batch',random_state=42,n_jobs=4)
        doc_topics=lda.fit_transform(bow)
        record={'k':k,'train_perplexity':float(lda.perplexity(bow)),
                'validation_perplexity':float(lda.perplexity(heldout)),
                'seconds':time.perf_counter()-start,'iterations':int(lda.n_iter_),
                'vocabulary_size':len(terms),'train_documents':bow.shape[0],
                'validation_documents':heldout.shape[0]}
        candidates.append(record)
        for topic,weights in enumerate(lda.components_):
            top=weights.argsort()[-10:][::-1]
            for rank,idx in enumerate(top,1):
                topic_words.append({'k':k,'topic':topic,'rank':rank,'term':terms[idx],
                                    'weight':float(weights[idx]),'probability':float(weights[idx]/weights.sum())})
            best_docs=doc_topics[:,topic].argsort()[-3:][::-1]
            for doc_idx in best_docs:
                doc=topic_fit.iloc[doc_idx]
                examples.append({'k':k,'topic':topic,'review_id':int(doc.review_id),
                                 'topic_probability':float(doc_topics[doc_idx,topic]),'text':doc.text})
        joblib.dump(lda,ROOT/f'models/lda_k{k}.joblib',compress=3)
        pd.DataFrame(doc_topics,index=topic_fit.review_id,columns=[f'topic_{i}' for i in range(k)]).to_csv(ROOT/f'data/topic_membership_k{k}.csv',index_label='review_id')
        pd.DataFrame(candidates).to_csv(ROOT/'reports/lda_comparison.csv',index=False)
        pd.DataFrame(topic_words).to_csv(ROOT/'reports/topic_words.csv',index=False)
        pd.DataFrame(examples).to_csv(ROOT/'data/topic_examples_private.csv',index=False)
        print('LDA:', record,flush=True)
    save_json(ROOT/'reports/environment.json',{'python':platform.python_version(),'sklearn':sklearn.__version__,
         'pandas':pd.__version__,'numpy':np.__version__,'machine':platform.machine(),'blas_threads':4,'lda_jobs':4})
    assert sha(ROOT/'data/filtered.csv')==config['source_hashes']['filtered.csv']
    assert sha(ROOT/'data/reviews.csv')==config['source_hashes']['reviews.csv']


if __name__=='__main__':
    with threadpool_limits(limits=4):
        main()
