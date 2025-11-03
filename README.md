# BUS Weakly-Supervised Segmentation (CAM ➜ SAM)

약지도(이미지 라벨만)로 유방 초음파(BUS) 병변을 분할하는 최소 구현 파이프라인입니다.  
분류기(예: EfficientNet)에서 Grad-CAM을 추출하고, 이진화/형태학 후처리 뒤에 **SAM**(Segment Anything)으로 경계를 1회 정제합니다.  
본 저장소는 2주/42시간 트랙을 가정한 실험 스크립트와 재현 코드를 제공합니다.

- 참고 🎞️ [발표 슬라이드 (PPTX)](./docs/bus_weakly_seg_cam_sam.pptx)

---

## 🚩 목표

- 픽셀 마스크 없이 BUS 병변 자동 탐지·세분화 파이프라인 구현
- **Baseline:** Classification -> CAM 세분할 -> SAM 정제

## 🗂 데이터셋 & 전처리

### 데이터셋

대상: BUS-UCLM (38명/683장, 정상/양성/악성 + GT) + BUSI (780장, 약 600명 환자)
환자 기준 split: Train/Val/Test = 70/15/15
입력: 512×512 리사이즈 및 정규화 (프로젝트 계획서의 실험 가정과 일치)

## 모델 성능

![alt text](./docs/image-1.png)
![alt text](./docs/image-2.png)
![alt text](./docs/image-3.png)
![alt text](./docs/image-4.png)

---
