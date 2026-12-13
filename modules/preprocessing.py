import re
from konlpy.tag import Okt

# 형태소 분석기는 생성 비용이 크므로 한 번만 만들어 재사용
okt = Okt()

def text_preprocess(text):
    """
    텍스트 전처리 함수: 한글 클리닝, 토큰화, 불용어 제거

    Parameters:
        text (str): 전처리할 원본 텍스트

    Returns:
        str: 전처리가 완료된 텍스트 (토큰들이 공백으로 구분됨)
    """
    # 1. 한글 및 공백을 제외한 모든 문자 제거
    cleaned_text = re.sub('[^가-힣ㄱ-ㅎㅏ-ㅣ ]', '', str(text))
    
    # 2. 형태소 분석기(Okt)를 사용한 토큰화
    tokens = okt.morphs(cleaned_text, stem=True) # 어간 추출(stemming)
    
    # 3. 불용어(Stopwords) 정의 및 제거
    stopwords = ['의','가','이','은','들','는','좀','잘','걍','과','도','를','으로','자','에','와','한','하다']
    tokens = [word for word in tokens if not word in stopwords]
    
    return ' '.join(tokens)

def preprocess_df(df):
    """
    데이터프레임의 'document' 컬럼에 전처리를 일괄 적용하는 함수
    """
    print("텍스트 전처리를 시작합니다...")
    # 'document' 컬럼의 각 리뷰에 대해 text_preprocess 함수 적용
    df['document'] = df['document'].fillna('').astype(str).apply(text_preprocess)
    print("✅ 텍스트 전처리 완료")
    return df
