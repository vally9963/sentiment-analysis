# ==================================================
# 다중 클래스(긍정/부정/중립) 감성 분석 모델 학습
# ==================================================

# --- 1. 라이브러리 임포트 ---
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report
import joblib
from pathlib import Path
import os

# 전처리 모듈 임포트
from modules.preprocessing import preprocess_df


# --- 2. 다중 클래스 라벨링 함수 정의 (핵심 변경 사항) ---

def create_multiclass_labels(df):
    """
    평점(score)을 기준으로 긍정(1)/부정(0)/중립(2) 라벨을 생성하는 함수
    """
    def get_label(score):
        if score >= 8:
            return 1 # 긍정 (Positive)
        elif score <= 4:
            return 0 # 부정 (Negative)
        else: # 5, 6, 7점
            return 2 # 중립 (Neutral)

    df['label'] = df['score'].apply(get_label)
    print("평점 기준으로 긍정/부정/중립 라벨 생성 완료.")
    return df


# --- 3. 모델 학습 함수 정의 ---

def run_multiclass_training_pipeline(data_path):
    """
    주어진 데이터 경로의 파일로 다중 클래스 모델을 학습시키는 함수
    """
    if not data_path or not os.path.exists(data_path):
        print(f"오류: '{data_path}' 학습 데이터를 찾을 수 없습니다.")
        return

    print("\n--- 다중 클래스 모델 학습 파이프라인 시작 ---")
    df = pd.read_csv(data_path)
    
    # 컬럼 이름 변경 및 라벨 생성
    df.rename(columns={'review': 'document'}, inplace=True)
    df = create_multiclass_labels(df)
    
    # 라벨 분포 확인
    print("\n[라벨 분포 확인]")
    print(df['label'].value_counts())

    # 데이터에 최소 2개 이상의 클래스가 있는지 확인
    if df['label'].nunique() < 2:
        print("\n🚨 학습 오류: 데이터에 클래스가 하나뿐입니다. 모델을 학습할 수 없습니다.")
        return
        
    # 텍스트 전처리
    df = preprocess_df(df)

    X = df['document']
    y = df['label']

    # 벡터라이저와 모델을 묶어, 각 fold의 학습 데이터로만 벡터라이저를 학습
    pipeline = make_pipeline(
        TfidfVectorizer(min_df=3, ngram_range=(1, 2)),
        LogisticRegression(C=3.5, random_state=42, max_iter=1000),
    )

    # 모델 평가: 5-fold 교차 검증
    print("\n5-fold 교차 검증을 시작합니다...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_pred = cross_val_predict(pipeline, X, y, cv=cv)
    accuracy = accuracy_score(y, cv_pred)
    print(f"\n5-fold 교차 검증 정확도: {accuracy:.4f}")
    print(f"(전부 다수 클래스로 답할 때: {y.value_counts(normalize=True).max():.4f})")
    print("\n[상세 평가 리포트]")
    print(classification_report(y, cv_pred, target_names=['부정(0)', '긍정(1)', '중립(2)']))

    # 평가가 끝난 뒤 전체 데이터로 최종 모델 학습
    print("\n로지스틱 회귀 (다중 클래스) 최종 모델 학습을 시작합니다...")
    pipeline.fit(X, y)
    tfidf_vectorizer, model = pipeline[0], pipeline[1]

    # 모델 저장
    output_dir = Path("outputs/multiclass_model")
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "multiclass_sentiment_model.pkl")
    joblib.dump(tfidf_vectorizer, output_dir / "multiclass_tfidf_vectorizer.pkl")
    print(f"\n다중 클래스 모델과 벡터라이저가 '{output_dir}' 폴더에 저장되었습니다.")


# --- 4. 메인 실행 블록 ---

if __name__ == '__main__':
    # 크롤링된 통합 리뷰 파일을 사용합니다.
    CRAWLED_DATA_PATH = "crawled_data/all_movie_reviews.csv"
    
    run_multiclass_training_pipeline(CRAWLED_DATA_PATH)
    
    print("\n🎉 모든 파이프라인이 완료되었습니다.")
