from bs4 import BeautifulSoup
import pandas as pd
import time
import random

def scrape_reviews_from_current_page(driver, num_pages=10):
    """
    현재 접속된 영화 상세 페이지에서 리뷰를 크롤링하는 함수
    """
    reviews = []
    
    try:
        # 1. '평점' 탭을 클릭하여 리뷰 iframe을 활성화
        # '평점' 탭은 ul.tab_menu 안에 있는 a 태그 중 하나
        rating_tab = driver.find_element("css selector", "ul.tab_menu a[href*='#tab_point_after']")
        rating_tab.click()
        time.sleep(1) # 탭 전환 대기

        # 2. 리뷰 목록이 담긴 iframe으로 전환
        iframe = driver.find_element("css selector", "iframe#pointAfterListIframe")
        driver.switch_to.frame(iframe)

    except Exception as e:
        print(f"리뷰 탭 또는 iframe을 찾는 데 실패했습니다: {e}")
        # iframe에서 원래 페이지로 돌아옴
        driver.switch_to.default_content()
        return pd.DataFrame()

    # 3. iframe 내부에서 페이지를 넘기며 리뷰 수집
    for page in range(1, num_pages + 1):
        try:
            html = driver.page_source
            soup = BeautifulSoup(html, 'html.parser')

            review_list_items = soup.select('div.score_result ul li')
            if not review_list_items:
                print(f"페이지 {page}에서 더 이상 리뷰를 찾을 수 없습니다.")
                break

            for item in review_list_items:
                try:
                    score = item.select_one('div.star_score em').get_text()
                    reple_p = item.select_one('div.score_reple p')
                    
                    if reple_p.select_one('span.ico_viewer'):
                        reple_p.select_one('span.ico_viewer').decompose()
                    
                    content = reple_p.get_text(strip=True)
                    if content:
                        reviews.append({'score': int(score), 'review': content})
                except (AttributeError, ValueError):
                    continue
            
            print(f"페이지 {page} 크롤링 완료... (현재까지 {len(reviews)}개 수집)")
            
            # 다음 페이지 버튼 클릭
            next_page_btn = driver.find_element("css selector", f"a.pg_next")
            next_page_btn.click()
            time.sleep(random.uniform(1, 2))

        except Exception as e:
            # print(f"페이지 {page} 처리 중 오류 또는 마지막 페이지: {e}")
            break
            
    # 4. 작업이 끝나면 원래 페이지로 돌아옴
    driver.switch_to.default_content()

    df = pd.DataFrame(reviews)
    print(f" 총 {len(df)}개의 리뷰를 수집했습니다.")
    return df
