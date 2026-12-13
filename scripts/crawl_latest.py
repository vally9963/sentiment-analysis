from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
from bs4 import BeautifulSoup
import pandas as pd
import time
import os
import re

# 같은 폴더에 있는 crawler.py의 함수를 임포트합니다.
from crawler import scrape_reviews_from_current_page

def get_latest_movie_info(driver, limit=5):
    """
    네이버 검색 결과에서 영화 제목과 상세 페이지 URL을 가져오는 함수
    """
    print(f"현재 상영중인 영화 목록을 가져옵니다... (상위 {limit}개)")
    url = "https://search.naver.com/search.naver?where=nexearch&sm=top_hty&fbm=0&ie=utf8&query=현재상영영화"
    
    driver.get(url)
    time.sleep(2)
    html = driver.page_source
    soup = BeautifulSoup(html, 'html.parser')
    
    movie_list_items = soup.select('div.card_item')
    
    if not movie_list_items:
        print("영화 목록을 찾지 못했습니다.")
        return []

    movies = []
    for item in movie_list_items[:limit]:
        try:
            title_tag = item.select_one('div.data_area div.title a.this_text')
            
            # --- 여기부터 수정 ---
            # 1. 상대 경로의 href 값을 가져옵니다.
            relative_url = title_tag['href']
            
            # 2. 완전한 URL로 만듭니다.
            detail_url = "https://search.naver.com" + relative_url
            
            title = title_tag.get_text(strip=True)
            
            movies.append({'title': title, 'detail_url': detail_url})
            # --- 여기까지 수정 ---

        except (AttributeError, TypeError, KeyError):
            continue
            
    print(f" 총 {len(movies)}개의 영화 정보를 가져왔습니다.")
    return movies

if __name__ == '__main__':
    # (이하 코드는 이전과 동일)
    NUM_MOVIES_TO_CRAWL = 3
    PAGES_PER_MOVIE = 5

    service = Service(ChromeDriverManager().install())
    options = webdriver.ChromeOptions()
    options.add_argument('--headless')
    options.add_argument('--disable-gpu')
    options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/107.0.0.0 Safari/537.36")
    
    driver = webdriver.Chrome(service=service, options=options)
    
    try:
        latest_movies = get_latest_movie_info(driver, limit=NUM_MOVIES_TO_CRAWL)

        if latest_movies:
            print("\n--- 최신 영화 리뷰 자동 크롤링 시작 ---")
            for movie in latest_movies:
                print(f"\n▶ '{movie['title']}' 리뷰 크롤링 시작")
                driver.get(movie['detail_url'])
                crawled_df = scrape_reviews_from_current_page(driver, num_pages=PAGES_PER_MOVIE)

                if not crawled_df.empty:
                    output_dir = "crawled_data"
                    os.makedirs(output_dir, exist_ok=True)
                    safe_title = re.sub(r'[\\/*?:"<>|]', "", movie['title'])
                    output_path = os.path.join(output_dir, f"reviews_{safe_title}.csv")
                    crawled_df.to_csv(output_path, index=False, encoding='utf-8-sig')
                    print(f"'{movie['title']}' 리뷰가 '{output_path}' 파일로 저장되었습니다.")
            
            print("\n 모든 작업이 완료되었습니다.")
        else:
            print("크롤링할 영화가 없습니다. 스크립트를 종료합니다.")
    finally:
        driver.quit()
        print("브라우저를 종료했습니다.")
