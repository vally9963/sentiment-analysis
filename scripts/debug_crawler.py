from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager
from bs4 import BeautifulSoup
import time
import urllib.parse

def debug_crawling():
    """
    크롤링 전체 과정을 눈으로 직접 확인하며 디버깅하는 함수
    """
    # --- Selenium 드라이버 설정 ---
    try:
        service = Service(ChromeDriverManager().install())
        options = webdriver.ChromeOptions()
        
        # --- 브라우저 창을 직접 띄웁니다 ---
        # options.add_argument('--headless') # 이 줄을 주석 처리하여 브라우저 창을 확인
        
        options.add_argument('--start-maximized') # 창 최대화
        options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/107.0.0.0 Safari/537.36")
        
        driver = webdriver.Chrome(service=service, options=options)
        print("✅ [0단계] 브라우저가 시작되었습니다.")
        
    except Exception as e:
        print(f"🚨 드라이버 시작 중 오류 발생: {e}")
        return

    try:
        # 1. '현재 상영 영화' 검색 페이지로 이동
        print("\n[1단계] '현재 상영 영화' 검색 페이지로 이동합니다...")
        url = "https://search.naver.com/search.naver?where=nexearch&query=현재상영영화"
        driver.get(url)
        time.sleep(3)
        print("[1단계] 페이지 이동 완료.")

        # 2. 첫 번째 영화 제목 가져오기
        print("\n[2단계] 첫 번째 영화 제목을 가져옵니다...")
        wait = WebDriverWait(driver, 10)
        first_movie_title_tag = wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "div.card_item a.this_text")))
        movie_title = first_movie_title_tag.text
        print(f"[2단계] 첫 번째 영화 제목 '{movie_title}' 가져오기 성공.")

        # 3. '영화제목+관람평' 페이지로 직접 이동
        print(f"\n[3단계] '{movie_title} 관람평' 페이지로 직접 이동합니다...")
        query = f"{movie_title} 관람평"
        encoded_query = urllib.parse.quote(query)
        review_page_url = f"https://search.naver.com/search.naver?query={encoded_query}"
        driver.get(review_page_url)
        time.sleep(3)
        print("[3단계] 관람평 페이지로 이동 완료.")

        # 4. 리뷰 컨테이너가 나타날 때까지 대기
        print("\n[4단계] 리뷰 목록 컨테이너를 찾습니다...")
        wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "div.lego_review_list")))
        print("[4단계] 리뷰 컨테이너 찾기 성공.")
        
        # 5. 첫 번째 리뷰 텍스트 가져오기
        print("\n[5단계] 첫 번째 리뷰 텍스트를 가져옵니다...")
        first_review = wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "span.desc._text")))
        print("[5단계] 첫 번째 리뷰 찾기 성공!")
        print(f"▶ 첫 번째 리뷰 내용: '{first_review.text}'")
        
        print("\n 디버깅 테스트 성공! 모든 단계가 정상적으로 작동했습니다.")

    except Exception as e:
        print(f"\n 디버깅 중 오류 발생: {e}")
        print("오류가 발생한 시점의 브라우저 화면 상태를 확인해주세요.")

    finally:
        print("\n10초 후에 브라우저를 종료합니다...")
        time.sleep(10)
        driver.quit()
        print("브라우저를 종료했습니다.")


if __name__ == '__main__':
    debug_crawling()
