# PAIR-3D

*Partner-Conditioned Multimodal Representation Learning for Nanobody–Antigen Interfaces*

PAIR-3D는 나노바디와 항원의 3차원 구조와 서열을 바탕으로 **두 단백질이 서로 결합할 때 어느 잔기가 결합에 참여하는지** 예측하는 연구입니다. 같은 단백질이라도 결합 상대에 따라 결합 부위가 달라질 수 있다는 점에 주목합니다.

> **현재까지 진행한 단계는 데이터 큐레이션입니다.** 사전학습과 파인튜닝에 사용할 후보 목록과 데이터 분할을 확정했습니다. 모델 입력과 라벨 마스크를 검증한 뒤 PPIRef로 사전학습하고, 이어서 나노바디–항원 인터페이스(NAI) 데이터셋으로 파인튜닝할 예정입니다.

## 다운스트림 과제

나노바디와 항원을 한 쌍으로 입력받아 양쪽의 결합 부위를 잔기 단위로 예측하는 것이 목표입니다.

| 예측 대상 | 예측할 내용 |
| --- | --- |
| 나노바디의 파라토프(Paratope) | 주어진 항원과 결합하는 나노바디 잔기 |
| 항원의 에피토프(Epitope) | 주어진 나노바디가 인식해 결합하는 항원 잔기 |

## 데이터 큐레이션 현황

사전학습용 데이터는 PPIRef50K에서, 파인튜닝용 NAI 데이터는 DeepNano와 SAbDab2에서 수집했습니다. 데이터 출처와 서열–구조 간 대응 관계를 확인하고, 결합에 참여하는 단백질 사슬과 원자 좌표를 검토했습니다. 서열과 결합 부위의 구조적 유사성을 함께 조사해 학습 데이터와 평가 데이터 간 중복을 점검했습니다.

### 최종 후보 목록 및 라벨 파일

| 데이터셋 | 용도 | 최종 파일명 | 후보 수 |
| --- | --- | --- | ---: |
| PPIRef | 사전학습 | [`ppiref_pretrain_candidates.csv`](data_curation/outputs/ppiref/ppiref_pretrain_candidates.csv) | 44,165 |
| NAI | 파인튜닝용 학습 | [`nai_train_candidates.csv`](data_curation/outputs/nai/nai_train_candidates.csv) | 2,273 |
| NAI | 검증 | [`nai_validation_candidates.csv`](data_curation/outputs/nai/nai_validation_candidates.csv) | 284 |
| NAI | 테스트 | [`nai_test_candidates.csv`](data_curation/outputs/nai/nai_test_candidates.csv) | 284 |

NAI의 5 Å 기준 잔기 라벨은 [`nai_5A_labels.csv.gz`](data_curation/outputs/nai/nai_5A_labels.csv.gz)에 저장했습니다. [`ppiref_all_interfaces.csv`](data_curation/outputs/ppiref/ppiref_all_interfaces.csv)와 [`nai_all_pairs.csv`](data_curation/outputs/nai/nai_all_pairs.csv)는 최종 후보 외의 항목도 포함하는 전체 검토 목록입니다.

최종 목록과 라벨은 [V3 데이터 폴더](data_curation/outputs/)에 있습니다. [summary.json](data_curation/outputs/summary.json)에 분할 통계와 파일별 SHA-256 해시를 기록했습니다.

공개본의 파일 경로는 저장소 루트 기준으로 바꾸고 출력 파일 해시를 다시 계산했습니다. 입력 해시는 원본 기준입니다. 원본 구조 파일과 중간 산출물은 별도로 준비해야 합니다.

NAI 후보는 총 **2,841쌍**입니다. PPIRef 후보 51,529건 중 서열이나 구조 정보를 충분히 확인할 수 없거나 평가 데이터와 유사한 사례 등 7,364건을 제외했습니다.

일부 평가 쌍은 구조 유사도 정보가 불완전해 데이터 간 중복 가능성이 남아 있습니다. 자세한 수치와 검증 범위는 [V3 데이터 큐레이션 기록](experiments/04_nai_qc_v3/README.md)에 정리했습니다.

## 모델 및 학습 계획

제안한 모델은 단백질을 잔기와 분자 표면의 두 관점에서 표현합니다. 잔기 그래프는 서열 정보와 잔기 사이의 공간적 관계를, 분자 표면은 결합 부위의 형상과 화학적 특성을 담습니다. 두 표현이 각 층에서 정보를 교환하도록 설계할 예정입니다.

### 1단계 · PPIRef 사전학습

다양한 단백질 쌍에서 결합 부위에 공통으로 나타나는 특성을 학습할 계획입니다. 두 단백질의 표면이 형태와 화학적 특성 측면에서 어떻게 맞물리는지, 잔기와 해당 표면 영역이 결합 부위를 일관되게 나타내는지에 초점을 둡니다.

### 2단계 · NAI 파인튜닝

사전학습한 모델을 나노바디–항원 결합에 맞게 조정할 계획입니다. 나노바디의 상보성 결정 영역(CDR)과 골격 영역(FR)의 구조적 특성을 반영하고, 상대 단백질의 정보를 활용해 파라토프와 에피토프를 예측하는 것이 목표입니다.

## 연구 환경 이전

다른 컴퓨터에서 연구를 이어가려면 [백업 및 복원 안내](docs/RESTORE.md)를 참고하세요. 원본 구조 파일과 중간 산출물은 별도 백업이 필요합니다.

## 저장소 구성

| 경로 | 내용 |
| --- | --- |
| [data_curation/](data_curation/) | 원천 데이터 정제, 서열·구조 매핑, 품질 검증 |
| [01_nai_interface_pilot](experiments/01_nai_interface_pilot/README.md) | 소규모 표본을 이용한 인터페이스 추출 검토 |
| [02_nai_qc_revalidation](experiments/02_nai_qc_revalidation/README.md) | 사슬 매핑과 결합 상대 재검증 |
| [03_nai_interface_extraction](experiments/03_nai_interface_extraction/README.md) | 인터페이스 추출과 잔기 라벨 신뢰도 검토 |
| [04_nai_qc_v3](experiments/04_nai_qc_v3/README.md) | 후보 선정, 유사도 점검, 데이터 분할 및 후보 목록 확정 |
| [configs/](configs/) | 데이터셋 경로 설정 예시 |
| [environments/](environments/README.md) | 큐레이션에 사용한 실행 환경과 의존성 |
