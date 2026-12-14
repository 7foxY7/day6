import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import CountVectorizer

from src.analyze import TOPIC_STOPWORDS, sentiment_model
from src.data import grouped_split, join_fields, normalize, rating_label, remove_duplicates


def test_normalization_keeps_negations_and_symbols():
    raw='  НЕ понравилось! Ёмкость 2.5 л, чёрно-белый 🙂\nни разу. '
    assert normalize(raw)=='не понравилось! емкость 2.5 л, черно-белый 🙂 ни разу.'


def test_url_and_whitespace_normalization_is_idempotent():
    raw='Ссылка HTTPS://example.org/a?b=1\t и www.example.org  '
    assert normalize(raw)=='ссылка url и url'
    assert normalize(normalize(raw))==normalize(raw)


def test_empty_text_does_not_discard_pros_and_cons():
    row={'text':np.nan,'pros':' Хорошая упаковка ','cons':'Не работает'}
    assert join_fields(row)=='Хорошая упаковка\nНе работает'
    assert 'nan' not in join_fields(row)
    assert join_fields({'text':None,'pros':'','cons':np.nan})==''


@pytest.mark.parametrize('rating,label',[(1,'negative'),(2,'negative'),(3,'neutral'),(4,'positive'),(5,'positive')])
def test_rating_mapping(rating,label):
    assert rating_label(rating)==label


def test_invalid_rating_rejected():
    for value in [np.nan,0,6,2.5,'5']:
        with pytest.raises(ValueError):
            rating_label(value)


def test_conflicting_duplicates_are_audited_before_removal():
    frame=pd.DataFrame({'text_normalized':['same','same','duplicate','duplicate','unique'],
                        'label':['positive','negative','positive','positive','neutral']})
    clean,audit=remove_duplicates(frame)
    assert clean.text_normalized.tolist()==['duplicate','unique']
    assert audit=={'conflicting_normalized_texts':1,'conflicting_rows_excluded':2,
                   'same_label_normalized_duplicates_excluded':1}


def test_split_keeps_product_groups_separate_and_reproducible():
    frame=pd.DataFrame([{'product_id':product,'text_normalized':f'текст {product} {j}',
                         'label':['negative','neutral','positive'][j%3]} for product in range(24) for j in range(6)])
    tr,te=grouped_split(frame)
    assert set(tr.product_id).isdisjoint(te.product_id)
    assert len(tr)+len(te)==len(frame)
    tr2,te2=grouped_split(frame)
    assert tr.index.equals(tr2.index) and te.index.equals(te2.index)


def test_pipeline_vocabulary_never_fits_on_test_and_keeps_ne_bigram():
    train=['не работает сломан прибор','не работает сломан товар','обычный средний прибор',
           'обычный средний товар','отлично работает хороший прибор','отлично работает хороший товар']
    y=['negative','negative','neutral','neutral','positive','positive']
    model=sentiment_model().fit(train,y)
    vocab=model.named_steps['tfidf'].vocabulary_.copy()
    model.predict(['секретноетестовоеслово не работает'])
    assert model.named_steps['tfidf'].vocabulary_==vocab
    assert 'секретноетестовоеслово' not in vocab
    assert 'не работает' in vocab
    assert 'не' not in TOPIC_STOPWORDS and 'ни' not in TOPIC_STOPWORDS


def test_lda_receives_counts_not_tfidf():
    vectorizer=CountVectorizer(stop_words=TOPIC_STOPWORDS)
    counts=vectorizer.fit_transform(['не работает работает','работает отлично'])
    assert counts[0,vectorizer.vocabulary_['работает']]==2
    assert np.issubdtype(counts.dtype,np.integer)
