# Curation environments

These are partial profiles observed on the development machine. Do not combine the two NumPy versions in one environment.

| Environment | Observed components |
| --- | --- |
| pair3d-pymol | Python 3.11, PyMOL open-source 3.1.0, Biopython 1.88, Gemmi 0.7.5, NumPy 2.4.6, SciPy 1.17.1 |
| pair3d-anarcii | Python 3.11, ANARCII 2.0.8, Biopython 1.85, Gemmi 0.7.5, NumPy 2.4.6 |
| pair3d-idist | Python 3.11, Biopython 1.81, Gemmi 0.7.5, NumPy 1.23.5, SciPy 1.10.1 |
| pair3d-mmseqs | MMseqs2 18.8cc5c |

Use Python 3.11 for the scripts, including stages using hashlib.file_digest.
The QC step 37 Parquet inspection needs pyarrow. Its version was not verified.
The PPIRef source checkout alone does not provide the full interface dataset.

The YAML file is a starting point for the PyMOL profile only. Installation and end-to-end execution have not been tested. The script inventory in each experiment lists direct environment variable reads. Conditional branches may only use some variables. CLI arguments, external tools and dynamically loaded modules need separate review.

## 실행 환경 참고 사항

V3 최종 목록과 라벨은 포함했으며 원본 구조 파일과 중간 산출물은 제외했습니다. [환경변수 예시 파일](../configs/dataset_v3.env.example)을 configs/dataset_v3.env로 복사하고 기본 경로 `data_curation/outputs`를 사용하거나 DATASET_V3를 같은 구조의 디렉토리로 설정한 뒤 저장소 루트에서 `source configs/dataset_v3.env`를 실행합니다.

기존 작업 환경에서는 external/PPIRef에 PPIRef 커밋 `a9a93170fd2209528355a264e5237a2beb0c232f`를 사용했습니다. 의존성은 biopandas 0.5.1과 mutils 커밋 `6d433193373c1a7eea60e2b4828edc9022a9d248`로 조정했습니다.
