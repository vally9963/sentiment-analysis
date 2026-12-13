import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import matplotlib.pyplot as plt

# --- 1. 모델 및 전처리 함수 로딩 ---

@st.cache_resource
def load_all_models():
    """
    저장된 모든 모델(.pkl)과 벡터라이저(.pkl)를 불러오는 함수
    """
    try:
        from modules.preprocessing import text_preprocess
    except ImportError:
        st.error("`modules` 폴더에서 `preprocessing.py`를 찾을 수 없습니다.")
        return None, None, None, None, None

    # 이진 분류 모델 경로
    binary_model_path = Path("outputs/final_model/final_sentiment_model.pkl")
    binary_vectorizer_path = Path("outputs/final_model/final_tfidf_vectorizer.pkl")

    # 다중 클래스 분류 모델 경로
    multi_model_path = Path("outputs/multiclass_model/multiclass_sentiment_model.pkl")
    multi_vectorizer_path = Path("outputs/multiclass_model/multiclass_tfidf_vectorizer.pkl")

    # 파일 존재 여부 확인
    if not binary_model_path.exists() or not multi_model_path.exists():
        st.error("학습된 모델 파일(.pkl)을 모두 찾을 수 없습니다. `train_crawled.py`와 `train_multiclass.py`를 먼저 실행해주세요.")
        return None, None, None, None, None
    
    # 모델 로딩
    binary_model = joblib.load(binary_model_path)
    binary_vectorizer = joblib.load(binary_vectorizer_path)
    multi_model = joblib.load(multi_model_path)
    multi_vectorizer = joblib.load(multi_vectorizer_path)
    
    return binary_model, binary_vectorizer, multi_model, multi_vectorizer, text_preprocess

# 모든 모델 로드
binary_model, binary_vectorizer, multi_model, multi_vectorizer, preprocess_func = load_all_models()


# --- 2. Streamlit UI 구성 ---

st.set_page_config(page_title="감성 분석 모델 비교", layout="wide")
st.title("🎬 감성 분석 모델 비교 대시보드")
st.write("동일한 리뷰에 대해 두 가지 다른 모델이 어떻게 판단하는지 비교해보세요.")

st.markdown("---")
st.subheader("테스트용 리뷰 예시")
col1, col2 = st.columns(2)

with col1:
    st.markdown("##### 애매한 리뷰 (모델이 헷갈릴수있음)")
    st.markdown("""
    - **기술은 훌륭하지만, 메시지는 모호한 리뷰**
      > "배우들의 연기는 말할 것도 없고, 영상미는 정말 압도적이었습니다. 두 시간 내내 눈은 즐거웠네요. 다만, 영화가 끝나고 나서 '그래서 무슨 이야기를 하고 싶었던 거지?'라는 질문만 머릿속에 맴돌았습니다."
    - **칭찬인 듯 비꼬는 듯한 리뷰**
      > "이런 영화를 좋아하실 분들이 분명 있을 겁니다. 정말 대단해요. 저는 아니었지만요."
    - **객관적인 사실만 나열하는 리뷰**
      > "영화는 주인공이 아침에 일어나서 출근하고, 퇴근해서 잠들기까지의 하루를 아주 사실적으로 담아냈습니다. 특별한 사건 없이, 딱 우리의 일상 그대로였습니다."
    """)

with col2:
    st.markdown("##### 명확하게 부정적인 리뷰")
    st.markdown("""
    - **시간 낭비를 강조하는 리뷰**
      > "정말 오랜만에 시간과 돈이 아깝다는 생각이 들었습니다. 초반 30분은 지루해서 잠이 올 뻔했고, 후반부는 어이가 없어서 헛웃음만 나오더군요."
    - **짧고 강렬한 혹평**
      > "내 인생 최악의 영화. 이걸 보라고 만든 건가?"
    """)
st.markdown("---")

# 탭 생성
tab1, tab2 = st.tabs(["**1. 이진 분류 모델 (긍정/부정)**", "**2. 다중 클래스 모델 (긍정/부정/중립)**"])

# 로딩 실패 시 앱 중단
if not all([binary_model, binary_vectorizer, multi_model, multi_vectorizer, preprocess_func]):
    st.stop()

# --- 탭 1: 이진 분류 모델 ---
with tab1:
    st.header("긍정과 부정, 두 가지만으로 판단하는 모델")
    binary_input = st.text_area(
        "리뷰를 입력하세요:", 
        "배우들 연기는 훌륭했지만, 스토리는 솔직히 좀 지루했어요.", 
        key="binary_input",
        height=150
    )

    if st.button("이진 분류 모델로 분석하기", key="binary_button"):
        if binary_input:
            preprocessed_text = preprocess_func(binary_input)
            vectorized_text = binary_vectorizer.transform([preprocessed_text])
            
            prediction = binary_model.predict(vectorized_text)
            prediction_proba = binary_model.predict_proba(vectorized_text)
            
            st.subheader("분석 결과")
            if prediction[0] == 1:
                st.success(f"긍정적인 리뷰입니다! (긍정 확률: {prediction_proba[0][1]:.2%}) 😄")
            else:
                st.error(f"부정적인 리뷰입니다. (부정 확률: {prediction_proba[0][0]:.2%}) 😠")
        else:
            st.warning("리뷰를 입력해주세요.")

# --- 탭 2: 다중 클래스 분류 모델 ---
with tab2:
    st.header("긍정, 부정, 그리고 '중립'까지 판단하는 모델")
    multi_input = st.text_area(
        "리뷰를 입력하세요:", 
        "배우들 연기는 훌륭했지만, 스토리는 솔직히 좀 지루했어요.", 
        key="multi_input",
        height=150
    )

    if st.button("다중 클래스 모델로 분석하기", key="multi_button"):
        if multi_input:
            preprocessed_text = preprocess_func(multi_input)
            vectorized_text = multi_vectorizer.transform([preprocessed_text])
            
            prediction = multi_model.predict(vectorized_text)
            prediction_proba = multi_model.predict_proba(vectorized_text)[0]
            
            # 라벨 정의 (0: 부정, 1: 긍정, 2: 중립)
            labels = {0: '부정', 1: '긍정', 2: '중립'}
            result_label = labels[prediction[0]]
            
            st.subheader("분석 결과")
            if result_label == '긍정':
                st.success(f"긍정적인 리뷰로 판단됩니다. 😄")
            elif result_label == '부정':
                st.error(f"부정적인 리뷰로 판단됩니다. 😠")
            else:
                st.info(f"중립적인 리뷰로 판단됩니다. 🤔")

            # 각 클래스별 확률을 데이터프레임으로 시각화
            st.write("모델의 판단 확률:")
            proba_df = pd.DataFrame({
                '감성': ['부정', '긍정', '중립'],
                '확률': [prediction_proba[0], prediction_proba[1], prediction_proba[2]]
            })
            st.bar_chart(proba_df.set_index('감성'))
        else:
            st.warning("리뷰를 입력해주세요.")

# --- 3. 모델 비교 설명 ---
st.write("---")
with st.expander("분석 결과"):
    st.markdown("""
    현재 사용한 모델(로지스틱 회귀 + TF-IDF)은 기본적으로 **단어의 등장 빈도**에 기반하여 문장을 평가 > 이 방식은 빠르고 효율적이지만, 인간의 언어처럼 복잡한 문장를 파악하는 데에는 명확한 한계가 있다.

    #### 1. 긍정 단어에 집중
    > "배우들의 연기는 말할 것도 없고, 영상미는 정말 **압도적**이었습니다. 두 시간 내내 눈은 **즐거웠네요**. *다만...*"

    모델은 '압도적', '즐거웠다'와 같은 강력한 긍정 단어들을 보고 전체를 '긍정'으로 판단하고 문장 뒷부분의 '다만'과 같은 부정적 맥락의 중요도를 긍정 단어보다 낮게 평가함.

    #### 2. 맥락과 반어법 이해의 부재
    > "이런 영화를 좋아하실 분들이 분명 있을 겁니다. 정말 **대단해요**. *저는 아니었지만요.*"

    모델은 "저는 아니었지만요"라는 문장으로인해 부정적인 평가가된다는 **문맥적 관계**를 이해하지 못함.

    ---

    ### 개선점

    #### 1 : 더 좋은 데이터와 정교한 라벨링
    가장 근본적인 해결책은 모델에게 애매한 문장을 학습시키는것.
    - **중립(Neutral) 라벨 추가:** 현재는 긍정(1)/부정(0) 두 가지만 있지만 여기에 **중립(2)** 이라는 세 번째 클래스를 추가하여, 평점 5~7점대의 애매한 리뷰들을 '중립'으로 학습시키면 모델의 변별력이 향상시킬수있다.

    #### 2단계: 더 발전된 모델 사용 (Deep Learning)
    현재 모델은 단어의 빈도만 본다는 한계점. **문장의 '문맥'을 이해하는 딥러닝 모델**을 사용.
    - **KoBERT / BERT:** 현재 한국어 자연어 처리에서 가장 널리 쓰이는 강력한 딥러닝 모델. BERT는 단순히 단어의 개수를 세는 것이 아니라, 문장 전체를 읽고 단어 간의 관계와 문맥을 학습하여 훨씬 더 정교한 판단을 내릴 수 있음.
    """)