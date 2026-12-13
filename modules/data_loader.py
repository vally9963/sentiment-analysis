import pandas as pd

def load_data(file_type="train"):
    """
    네이버 영화 리뷰 데이터셋(NSMC)을 불러오는 함수

    Parameters:
        file_type (str): 'train' 또는 'test'

    Returns:
        pd.DataFrame: 불러온 데이터프레임
    """
    try:
        # 웹에서 바로 데이터를 불러옵니다.
        df = pd.read_csv(
            f"https://raw.githubusercontent.com/e9t/nsmc/master/ratings_{file_type}.txt", 
            sep='\t'
        )
        print(f"✅ NSMC {file_type} 데이터 로드 성공 (from web)")
        return df
    except Exception as e:
        print(f"웹에서 데이터 로딩 실패: {e}")
        print("로컬 파일 시스템에서 데이터를 찾아보세요.")
        # 로컬 경로에 파일이 있을 경우를 대비한 예외 처리
        # 예: return pd.read_csv(f"datasets/ratings_{file_type}.txt", sep='\t')
        return None
