import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib # 모델 저장을 위해 사용
from pathlib import Path

# 모듈 임포트
from modules.data_loader import load_data
from modules.preprocessing import preprocess_df

def main():
    """메인 학습 파이프라인 함수"""
    # 1. 데이터 로드
    train_df = load_data(file_type="train")
    
    # 결측치 및 중복 데이터 처리
    train_df.dropna(subset=['document'], inplace=True)
    train_df.drop_duplicates(subset=['document'], inplace=True)

    # 2. 텍스트 전처리
    train_df = preprocess_df(train_df)

    # 3. 텍스트 벡터화 (TF-IDF)
    print("TF-IDF 벡터화를 시작합니다...")
    tfidf_vectorizer = TfidfVectorizer(min_df=3, ngram_range=(1, 2))
    X_tfidf = tfidf_vectorizer.fit_transform(train_df['document'])
    y = train_df['label']
    print("TF-IDF 벡터화 완료")

    # 4. 데이터 분리 (학습용 / 검증용)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tfidf, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"학습 데이터: {X_train.shape}, 검증 데이터: {X_val.shape}")

    # 5. 모델 학습
    print("로지스틱 회귀 모델 학습을 시작합니다...")
    model = LogisticRegression(C=3.5, random_state=42, max_iter=1000)
    model.fit(X_train, y_train)
    print("모델 학습 완료")

    # 6. 모델 평가
    val_pred = model.predict(X_val)
    accuracy = accuracy_score(y_val, val_pred)
    print(f"모델 검증 정확도: {accuracy:.4f}")

    # NSMC 테스트셋(ratings_test) 평가
    test_df = load_data(file_type="test")
    if test_df is not None:
        # 학습에 쓰지 않은 데이터이므로 결측치만 제거 (중복 리뷰는 유지)
        test_df.dropna(subset=['document'], inplace=True)
        test_df = preprocess_df(test_df)
        X_test = tfidf_vectorizer.transform(test_df['document'])
        test_accuracy = accuracy_score(test_df['label'], model.predict(X_test))
        print(f"NSMC 테스트 정확도: {test_accuracy:.4f} ({len(test_df):,}건)")

    # 7.학습된 모델 및 벡터라이저 저장
    output_dir = Path("outputs/models")
    output_dir.mkdir(parents=True, exist_ok=True) # 폴더가 없으면 생성

    joblib.dump(model, output_dir / "sentiment_model.pkl")
    joblib.dump(tfidf_vectorizer, output_dir / "tfidf_vectorizer.pkl")
    print(f"모델과 벡터라이저가 '{output_dir}' 폴더에 저장되었습니다.")

if __name__ == '__main__':
    main()
