
import numpy as np
import hdbscan

from sentence_transformers import SentenceTransformer

words = [
    "BE'O",
    "BE'O (비오)",
    "ASH ISLAND",
    "Good night",
    "잘자",
    "Good night (Feat. ASH ISLAND)",
    "잘자 (Feat. ASH ISLAND)",
    "무비띵크",
    "마블",
    "마블영화",
    "마블유튜브",
    "마블유튜버",
    "마블띵크",
    "MCU",
    "디즈니 마블",
    "어벤져스 둠스데이",
    "어벤져스5 둠스데이",
    "어벤져스5",
    "어벤져스 시크릿 워즈",
    "어벤져스 둠스데이 닥터둠",
    "어벤져스 둠스데이 스포",
    "어벤져스 둠스데이 루머",
    "닥터둠 둠스데이",
    "어벤져스 둠스데이 후기",
    "어벤져스 둠스데이 공식 예고편",
    "어벤져스 둠스데이 스토리",
    "어벤져스 둠스데이 유출",
    "어벤져스 둠스데이 전체 스토리",
    "어벤져스 둠스데이 공식예고편",
    "어벤져스 티저",
    "둠스데이 티저",
    "둠스데이 공식예고편",
    "어벤져스 둠스데이 보기전",
    "둠스데이 보기전",
    "둠스데이 총정리",
    "둠스데이 보기전 총정리",
    "어벤져스 둠스데이 보기전총정리",
    "어벤져스 둠스데이 총정리",
    "엔드게임 이후 총정리",
    "둠스데이 보기전 15분",
    "둠스데이 보기전 압축",
    "둠스데이 노스포",
    "둠스데이 스포일러",
    "둠스데이 노스포일러",
    "어벤져스 둠스데이 노스포일러",
    "둠스데이 스포",
    "김민교",
    "민교",
    "교튜브",
    "튜브 김민교",
    "이윤희",
    "참을 수 없는 건 이별뿐이라서",
    "Only Goodbye Is Unbearable",
    "#리그오브레전드",
    "#롤",
    "#괴물쥐",
    "#원딜",
    "#장지환",
    "전략적팀전투",
    "tft",
    "Yountoven",
    "윤토벤",
    "사랑은 무기가 아니잖아",
    "마블",
    "marvel",
    "marvelkorea",
    "마블 영화",
    "마블 예고편",
    "예고편",
    "trailer",
    "마블 ost",
    "마블 히어로",
    "마블 명장면",
    "마블 만화",
    "마블총정리",
    "아이언맨",
    "캡틴아메리카",
    "엔드게임",
    "닥터스트레인지",
    "앤트맨",
    "블랙위도우",
    "어벤져스",
    "marvel studio",
    "천상계",
    "챌린저",
    "정글러",
    "저라뎃",
    "Justlikethat",
    "정글",
    "동선",
    "강의",
    "교육방송",
    "롤토체스",
    "E.ul",
    "이을 (E.ul)",
    "Yiya",
    "이야",
    "Blin",
    "Blin (블린)",
    "Sunjin",
    "선진",
    "hayawn day (Prod. hayawn)"
]


# =====================================
# 1. 임베딩 모델 로드
# =====================================

model = SentenceTransformer(
    "BM-K/KoSimCSE-roberta-multitask"
)


# =====================================
# 2. 단어 벡터화
# =====================================

vectors = model.encode(
    words,
    normalize_embeddings=True
)

print("Vector shape:", vectors.shape)


# =====================================
# 3. HDBSCAN 군집화
# =====================================

clusterer = hdbscan.HDBSCAN(
    min_cluster_size=2,
    min_samples=1,
    metric="euclidean"
)

labels = clusterer.fit_predict(vectors)


# =====================================
# 4. 군집별 단어 정리
# =====================================

clusters = {}

for i, label in enumerate(labels):
    if label == -1:
        continue

    clusters.setdefault(label, []).append(i)


# =====================================
# 5. 군집별 대표 단어 추출
# =====================================

representative_words = []

for label, indices in clusters.items():

    # 군집에 속한 벡터
    cluster_vectors = vectors[indices]

    # 군집 중심 벡터
    center = np.mean(cluster_vectors, axis=0)

    # 중심 벡터와 각 단어 벡터의 코사인 유사도
    similarities = cluster_vectors @ center / (
        np.linalg.norm(cluster_vectors, axis=1) *
        np.linalg.norm(center)
    )

    # 중심에 가장 가까운 단어의 인덱스
    best_index = np.argmax(similarities)

    # 원본 words 배열의 인덱스
    representative_index = indices[best_index]

    representative_word = words[representative_index]

    representative_words.append(representative_word)


# =====================================
# 6. 결과 출력
# =====================================

print("\n========== 군집 결과 ==========")

for label, indices in clusters.items():

    print(f"\n[Cluster {label}]")

    for index in indices:
        print(words[index])


print("\n========== 대표 단어 목록 ==========")

print(representative_words)


# =====================================
# 7. 노이즈 단어 출력
# =====================================

noise_words = [
    words[i]
    for i, label in enumerate(labels)
    if label == -1
]

print("\n========== 노이즈 단어 ==========")
print(noise_words)
