"""Загрузка исходника, осторожная нормализация и разбиение по товарам."""
import hashlib
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
SOURCE = 'https://www.kaggle.com/datasets/vladkapitsa/wb-review-dataset-russian-e-commerce-sentiment'
DOWNLOAD = 'https://www.kaggle.com/api/v1/datasets/download/vladkapitsa/wb-review-dataset-russian-e-commerce-sentiment?datasetVersionNumber=1'
RAW_SHA256 = 'eca8620637127841f3f8cc108ffbee839e18d0584de79ed5eef74c8e020b9cf6'
LABELS = ['negative', 'neutral', 'positive']


def save_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize(text):
    text = str(text).lower().replace('ё', 'е')
    text = re.sub(r'https?://\S+|www\.\S+', ' url ', text)
    return re.sub(r'\s+', ' ', text).strip()


def join_fields(row):
    return '\n'.join(str(row[k]).strip() for k in ['text', 'pros', 'cons']
                     if pd.notna(row[k]) and str(row[k]).strip())


def rating_label(rating):
    if pd.isna(rating) or rating not in [1, 2, 3, 4, 5]:
        raise ValueError('Rating must be an integer from 1 to 5')
    return 'negative' if rating <= 2 else 'neutral' if rating == 3 else 'positive'


def get_raw():
    path = ROOT / 'data/filtered.csv'
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        archive = path.parent / 'source-v1.zip'
        urllib.request.urlretrieve(DOWNLOAD, archive)
        with zipfile.ZipFile(archive) as z:
            path.write_bytes(z.read('filtered.csv'))
    if sha(path) != RAW_SHA256:
        raise ValueError('Source file differs from pinned dataset version 1')
    return path


def remove_duplicates(frame):
    """Сначала аудит конфликтов, затем исключение; исходный CSV не изменяется."""
    counts = frame.groupby('text_normalized').label.nunique()
    conflicts = set(counts[counts > 1].index)
    conflict_mask = frame.text_normalized.isin(conflicts)
    clean = frame.loc[~conflict_mask].copy()
    repeated = int(clean.text_normalized.duplicated().sum())
    clean = clean.drop_duplicates('text_normalized', keep='first').reset_index(drop=True)
    return clean, {'conflicting_normalized_texts': len(conflicts),
                   'conflicting_rows_excluded': int(conflict_mask.sum()),
                   'same_label_normalized_duplicates_excluded': repeated}


def prepare():
    raw_path = get_raw()
    raw = pd.read_csv(raw_path, encoding='utf-8-sig')
    if raw.review_id.duplicated().any() or raw.product_id.isna().any():
        raise ValueError('Invalid review or product identifiers')
    combined = raw.apply(join_fields, axis=1)
    quality = {'raw_rows': len(raw), 'raw_columns': raw.columns.tolist(),
               'missing_fields': raw.isna().sum().astype(int).to_dict(),
               'empty_main_text': int(raw.text.fillna('').str.strip().eq('').sum()),
               'empty_combined_text': int(combined.str.strip().eq('').sum()),
               'raw_combined_duplicates': int(combined.duplicated().sum()),
               'rating_counts': raw.rating.value_counts().sort_index().astype(int).to_dict(),
               'products': int(raw.product_id.nunique()),
               'categories': raw.category_label.value_counts().astype(int).to_dict()}
    frame = raw[['review_id', 'product_id', 'category', 'category_label', 'rating', 'date']].copy()
    frame['text'] = combined
    frame['label'] = raw.rating.map(rating_label)
    # Учебный исходник с ожидаемыми text/label; не перезаписывается при повторном запуске.
    reviews = ROOT / 'data/reviews.csv'
    expected = frame.to_csv(index=False).encode('utf-8')
    if reviews.exists() and reviews.read_bytes() != expected:
        raise ValueError('Existing reviews.csv differs; preserve it and investigate')
    if not reviews.exists():
        reviews.write_bytes(expected)
    frame = frame[frame.text.str.strip().ne('')].copy()
    frame['text_normalized'] = frame.text.map(normalize)
    quality['normalized_duplicates_before_policy'] = int(frame.text_normalized.duplicated().sum())
    quality['no_cyrillic_rows'] = int((~frame.text.str.contains(r'[А-Яа-яЁё]', regex=True)).sum())
    frame, duplicate_audit = remove_duplicates(frame)
    quality.update(duplicate_audit)
    quality['clean_rows'] = len(frame)
    quality['class_counts'] = frame.label.value_counts().astype(int).to_dict()
    quality['raw_sha256'] = sha(raw_path)
    quality['reviews_sha256'] = sha(reviews)
    frame.to_csv(ROOT / 'data/normalized.csv', index=False)
    frame.sample(10, random_state=42)[['review_id','text','text_normalized']].to_csv(ROOT / 'data/normalization_audit.csv', index=False)
    save_json(ROOT / 'reports/data_quality.json', quality)
    return frame


def grouped_split(frame, folds=4):
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=42)
    train_idx, test_idx = next(cv.split(frame.text_normalized, frame.label, frame.product_id))
    train, test = frame.iloc[train_idx].copy(), frame.iloc[test_idx].copy()
    assert set(train.product_id).isdisjoint(test.product_id)
    assert set(train.text_normalized).isdisjoint(test.text_normalized)
    assert set(train.label) == set(test.label) == set(LABELS)
    return train, test
