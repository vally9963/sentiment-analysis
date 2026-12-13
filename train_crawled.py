# ==================================================
# 최종 자동화 파이프라인 (데이터 클래스 불균형 문제 해결)
# ==================================================

# --- 1. 라이브러리 임포트 ---
import pandas as pd
import time
import os
import re
import urllib.parse
from pathlib import Path
from bs4 import BeautifulSoup

# Selenium
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager

# Scikit-learn (Machine Learning)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

# KoNLPy (Korean NLP)
from modules.preprocessing import preprocess_df


# --- 2. 크롤링 함수 정의 ---

def get_movie_reviews(driver, movie_title):
    """
    '영화제목+관람평'으로 직접 검색하고, 리뷰 영역 내부를 스크롤하여 모든 리뷰를 가져오는 함수
    """
    print(f"\n▶ '{movie_title}' 리뷰 크롤링 시작 (내부 스크롤 방식)")
    reviews = []
    
    try:
        query = f"{movie_title} 관람평"
        encoded_query = urllib.parse.quote(query)
        review_page_url = f"https://search.naver.com/search.naver?query={encoded_query}"
        
        driver.get(review_page_url)
        wait = WebDriverWait(driver, 10)
        
        scrollable_div_selector = "div.lego_review_list._scroller"
        scrollable_div = wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, scrollable_div_selector)))
        
        last_height = driver.execute_script("return arguments[0].scrollHeight", scrollable_div)
        print("리뷰를 모두 로드하기 위해 리뷰 영역을 스크롤합니다...")
        
        while True:
            driver.execute_script("arguments[0].scrollTop = arguments[0].scrollHeight", scrollable_div)
            time.sleep(1.5)
            
            new_height = driver.execute_script("return arguments[0].scrollHeight", scrollable_div)
            if new_height == last_height:
                print("...리뷰 영역 스크롤을 끝까지 내렸습니다.")
                break
            last_height = new_height

        html = driver.page_source
        soup = BeautifulSoup(html, 'html.parser')
        review_list_items = soup.select('div.lego_review_list ul.area_card_outer > li.area_card')
        
        for item in review_list_items:
            try:
                score_text = item.select_one('div.area_title_box .area_text_box').get_text(strip=True)
                score = re.findall(r'\d+', score_text)[-1]
                content = item.select_one('div.area_review_content span.desc._text').get_text(strip=True)
                if content:
                    reviews.append({'score': int(score), 'review': content})
            except (AttributeError, ValueError):
                continue

    except Exception as e:
        print(f"'{movie_title}' 리뷰 수집 중 오류 발생: {e}")

    df = pd.DataFrame(reviews)
    print(f"'{movie_title}' 리뷰 총 {len(df)}개 수집 완료.")
    return df


def get_latest_movie_titles(driver, limit=3):
    """네이버 검색 결과에서 영화 제목 목록을 가져오는 함수"""
    print("현재 상영중인 영화 목록을 가져옵니다...")
    url = "https://search.naver.com/search.naver?where=nexearch&query=현재상영영화"
    
    driver.get(url)
    time.sleep(2)
    html = driver.page_source
    soup = BeautifulSoup(html, 'html.parser')
    
    movie_list_items = soup.select('div.card_item')
    
    titles = []
    for item in movie_list_items[:limit]:
        try:
            title_tag = item.select_one('div.data_area div.title a.this_text')
            title = title_tag.get_text(strip=True)
            titles.append({'title': title})
        except (AttributeError, TypeError, KeyError):
            continue
            
    print(f"총 {len(titles)}개의 영화 제목을 가져왔습니다.")
    return titles


# --- 3. 모델 학습 함수 정의 ---

def create_labels(df, score_threshold=5):
    """평점(score)을 기준으로 긍정(1)/부정(0) 라벨을 생성하는 함수"""
    df['label'] = df['score'].apply(lambda x: 1 if x > score_threshold else 0)
    return df

def run_training_pipeline(data_path):
    """주어진 데이터 경로의 파일로 모델을 학습시키는 함수"""
    if not data_path or not os.path.exists(data_path):
        print(f"오류: '{data_path}' 학습 데이터를 찾을 수 없습니다.")
        return

    print("\n--- 모델 학습 파이프라인 시작 ---")
    df = pd.read_csv(data_path)
    
    df.rename(columns={'review': 'document'}, inplace=True)
    df = create_labels(df)
    
    # --- 여기가 수정된 부분 ---
    # 1. 라벨 분포를 확인하여 데이터 불균형 문제 파악
    print("\n[라벨 분포 확인]")
    print(df['label'].value_counts())

    # 2. 데이터에 긍정/부정이 모두 있는지 확인
    if df['label'].nunique() < 2:
        print("\n🚨 학습 오류: 데이터에 긍정 또는 부정 리뷰 중 하나만 존재합니다.")
        print("모델을 학습시키려면 두 종류의 리뷰가 모두 필요합니다.")
        print("다른 영화의 리뷰를 수집하거나, create_labels 함수의 평점 기준(score_threshold)을 조절해보세요.")
        return
    # -------------------------

    df = preprocess_df(df)

    tfidf_vectorizer = TfidfVectorizer(min_df=3, ngram_range=(1, 2))
    X_tfidf = tfidf_vectorizer.fit_transform(df['document'])
    y = df['label']

    X_train, X_val, y_train, y_val = train_test_split(X_tfidf, y, test_size=0.2, random_state=42, stratify=y)
    
    model = LogisticRegression(C=3.5, random_state=42, max_iter=1000)
    model.fit(X_train, y_train)
    
    val_pred = model.predict(X_val)
    accuracy = accuracy_score(y_val, val_pred)
    print(f"\n모델 검증 정확도: {accuracy:.4f}")
    print("\n[상세 평가 리포트]")
    print(classification_report(y_val, val_pred))

    output_dir = Path("outputs/final_model")
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "final_sentiment_model.pkl")
    joblib.dump(tfidf_vectorizer, output_dir / "final_tfidf_vectorizer.pkl")
    print(f"최종 모델과 벡터라이저가 '{output_dir}' 폴더에 저장되었습니다.")


# --- 4. 메인 실행 블록 ---

if __name__ == '__main__':
    NUM_MOVIES_TO_CRAWL = 3

    service = Service(ChromeDriverManager().install())
    options = webdriver.ChromeOptions()
    # options.add_argument('--headless')
    driver = webdriver.Chrome(service=service, options=options)
    
    crawled_data_file = None
    try:
        latest_movies = get_latest_movie_titles(driver, limit=NUM_MOVIES_TO_CRAWL)
        if latest_movies:
            all_reviews_list = []
            for movie in latest_movies:
                crawled_df = get_movie_reviews(driver, movie['title'])
                if not crawled_df.empty:
                    all_reviews_list.append(crawled_df)
            
            if all_reviews_list:
                final_df = pd.concat(all_reviews_list, ignore_index=True)
                if not final_df.empty:
                    output_dir = "crawled_data"
                    os.makedirs(output_dir, exist_ok=True)
                    crawled_data_file = os.path.join(output_dir, "all_movie_reviews.csv")
                    final_df.to_csv(crawled_data_file, index=False, encoding='utf-8-sig')
                    print(f"\n모든 리뷰가 '{crawled_data_file}' 파일로 통합 저장되었습니다.")
    finally:
        driver.quit()
        print("브라우저를 종료했습니다.")

    if crawled_data_file:
        run_training_pipeline(crawled_data_file)
    else:
        print("\n크롤링된 데이터가 없어 모델 학습을 진행하지 않습니다.")
        
    print("\n🎉 모든 파이프라인이 완료되었습니다.")
