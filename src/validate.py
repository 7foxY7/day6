"""Независимая сверка артефактов без повторного предсказания sentiment test."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import classification_report, confusion_matrix

from .data import LABELS, ROOT, RAW_SHA256, normalize, sha


def main():
    r=ROOT/'reports'
    protocol=json.loads((r/'protocol.json').read_text())
    metrics=json.loads((r/'sentiment_metrics.json').read_text())
    frame=pd.read_csv(ROOT/'data/normalized.csv')
    assert sha(ROOT/'data/filtered.csv')==RAW_SHA256
    assert sha(ROOT/'data/reviews.csv')==protocol['source_hashes']['reviews.csv']
    splits=pd.read_csv(r/'split_ids.csv')
    train=splits[splits.split=='train']; test=splits[splits.split=='test']
    assert set(train.product_id).isdisjoint(test.product_id)
    assert splits.review_id.nunique()==len(frame)==27247
    indexed=frame.set_index('review_id')
    tr_text=indexed.loc[train.review_id].text_normalized
    te_text=indexed.loc[test.review_id].text_normalized
    assert set(tr_text).isdisjoint(te_text)
    predictions=pd.read_csv(r/'test_predictions.csv')
    assert predictions.review_id.tolist()==test.review_id.tolist()
    assert predictions.true.tolist()==test.label.tolist()
    prob=predictions[[f'prob_{c}' for c in LABELS]].to_numpy()
    np.testing.assert_allclose(prob.sum(axis=1),1,atol=1e-10)
    assert (prob>=0).all() and (prob<=1).all()
    np.testing.assert_array_equal(np.array(LABELS)[prob.argmax(axis=1)],predictions.pred)
    np.testing.assert_array_equal(confusion_matrix(predictions.true,predictions.pred,labels=LABELS),metrics['confusion_matrix'])
    for key,column in [('baseline','baseline_pred'),('logistic_regression','pred')]:
        report=classification_report(predictions.true,predictions[column],labels=LABELS,output_dict=True,zero_division=0)
        for label in LABELS+['macro avg','weighted avg']:
            for field,value in report[label].items():
                np.testing.assert_allclose(value,metrics[key][label][field],rtol=1e-10)
        np.testing.assert_allclose(report['accuracy'],metrics[key]['accuracy'])
    model=joblib.load(ROOT/'models/sentiment.joblib')
    rebuilt=clone(model.named_steps['tfidf']).fit(tr_text)
    assert rebuilt.vocabulary_==model.named_steps['tfidf'].vocabulary_
    np.testing.assert_allclose(rebuilt.idf_,model.named_steps['tfidf'].idf_,atol=1e-12)
    topic_split=pd.read_csv(r/'topic_split_ids.csv')
    a=topic_split[topic_split.split=='topic_fit'];b=topic_split[topic_split.split=='topic_validation']
    assert set(a.product_id).isdisjoint(b.product_id)
    assert set(topic_split.review_id)==set(train.review_id)
    vectorizer=joblib.load(ROOT/'models/topic_vectorizer.joblib')
    assert clone(vectorizer).fit(indexed.loc[a.review_id].text_normalized).vocabulary_==vectorizer.vocabulary_
    examples=pd.read_csv(r/'topic_examples.csv')
    words=pd.read_csv(r/'topic_words.csv')
    terms=vectorizer.get_feature_names_out()
    for k in [4,6,8]:
        lda=joblib.load(ROOT/f'models/lda_k{k}.joblib')
        assert lda.n_iter_==15 and lda.components_.shape==(k,len(terms))
        for topic in range(k):
            expected=terms[lda.components_[topic].argsort()[-10:][::-1]].tolist()
            assert expected==words[(words.k==k)&(words.topic==topic)].term.tolist()
            assert len(examples[(examples.k==k)&(examples.topic==topic)])==3
    for row in examples.to_dict('records'):
        assert row['excerpt'] in indexed.loc[row['review_id'],'text']
    errors=pd.read_csv(r/'error_analysis.csv')
    assert len(errors)==12 and (errors.true!=errors.pred).all()
    for row in errors.to_dict('records'):
        assert row['excerpt'] in indexed.loc[row['review_id'],'text']
    assert metrics['test_prediction_passes']==1
    message=('PASS: unchanged original files; disjoint products and normalized texts; fixed split;\n'
             'train-only TF-IDF vocabulary and IDF; saved test probabilities and all classification metrics;\n'
             'train-only LDA vocabulary; 3 fitted LDA candidates; topic words; 54 topic excerpts; 12 errors.\n'
             'No new sentiment test predictions were computed by validation.\n')
    (r/'checks.txt').write_text(message)
    print(message)


if __name__=='__main__':
    main()
