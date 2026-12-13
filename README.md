# 🎬 영화 리뷰 감성 분석

한국어 영화 리뷰를 TF-IDF와 로지스틱 회귀로 분류하고, 두 모델의 판단을 Streamlit 화면에서 비교하는 프로젝트입니다.

| 모델 | 분류 | 라벨 기준 (평점) |
|---|---|---|
| 이진 분류 | 긍정 / 부정 | 긍정 6~10, 부정 1~5 |
| 다중 클래스 | 긍정 / 부정 / 중립 | 긍정 8~10, 중립 5~7, 부정 1~4 |

학습 데이터는 네이버에서 수집한 리뷰 799건(`crawled_data/all_movie_reviews.csv`)입니다. 다중 클래스 기준으로 긍정 429건, 중립 219건, 부정 151건이라 긍정에 치우쳐 있습니다.

## 실행 방법

Python 3.11과 Java(JDK 8 이상)가 필요합니다. Java는 형태소 분석기(KoNLPy Okt)에서 사용합니다.

```powershell
git clone https://github.com/vally9963/sentiment-analysis.git
cd sentiment-analysis
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

학습된 모델이 저장소에 포함되어 있어 바로 실행할 수 있습니다.

## 다시 학습하기

```powershell
python train_multiclass.py   # 저장된 CSV로 다중 클래스 모델 학습
python train_crawled.py      # 리뷰를 새로 수집한 뒤 이진 모델 학습 (Chrome 필요)
python train.py              # NSMC 데이터셋으로 이진 모델 학습 (앱에서는 사용하지 않음)
```

`train_crawled.py`는 `crawled_data/all_movie_reviews.csv`를 덮어씁니다.

## 폴더 구조

```
├── app.py                 # Streamlit 앱
├── modules/               # 데이터 로드, 텍스트 전처리
├── train.py               # NSMC 이진 모델
├── train_crawled.py       # 크롤링 + 이진 모델
├── train_multiclass.py    # 다중 클래스 모델
├── scripts/               # 크롤러 실험 코드
├── crawled_data/          # 수집한 리뷰
└── outputs/               # 학습된 모델 (.pkl)
```

## 한계

- TF-IDF는 단어 출현에 의존하므로 반어법이나 "~지만" 같은 문맥을 잘 잡지 못합니다.
- 크롤러는 네이버 페이지 구조에 의존하므로, 구조가 바뀌면 동작하지 않을 수 있습니다.
