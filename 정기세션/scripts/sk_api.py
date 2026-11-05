"""
SK Open API PUZZLE "진입 역 기준 칸 혼잡도" (통계성) 클라이언트.

2026-10-04 확인된 실제 엔드포인트 (openapi.sk.com 공식 문서 + 실제 호출로 검증):
  GET https://apis.openapi.sk.com/puzzle/subway/congestion/stat/car/stations/{stationCode}
  쿼리: dow, hh

예전에 쓰던 /transit/puzzle/subway/congestion/stat/car?routeNm=...&stationNm=... 는
Free→Basic 전환 후 재발급받은 새 키로는 더 이상 인증되지 않습니다 (INVALID_API_KEY).
반드시 이 새 경로(stationCode 경로 파라미터 방식)를 쓰세요.

실시간(rltm) 계열은 2025년 11월 서비스 종료 확정 — 쓸 수 없습니다.

실제 응답 구조 (2026-10-04, 936/SAT/22 호출로 확인):
{
  "status": {"code": "00", "message": "success", "totalCount": 1},
  "contents": {
    "subwayLine": "9호선", "stationName": "올림픽공원역", "stationCode": "936",
    "stat": [
      {
        "startStationName": "마곡나루역", "endStationName": "중앙보훈병원역",
        "prevStationName": "한성백제역", "updnLine": 1, "directAt": 0,
        "data": [
          {"dow": "SAT", "hh": "22", "mm": "00", "congestionCar": [5,7,10,8,9,8]},
          ...  # mm 00~50, 10분 간격
        ]
      },
      ...  # 역을 지나는 시작역-종착역-이전역 조합마다 하나씩, 한 번 호출에 여러 개 옴
    ]
  }
}
"""
import os
import sys

import requests

APP_KEY = os.environ.get("SK_APP_KEY", "").strip()  # 키는 코드에 두지 않음 (.env 또는 환경변수)
BASE = "https://apis.openapi.sk.com/puzzle/subway/congestion/stat/car/stations"


def get_stat_car(station_code, dow, hh):
    """진입 역 기준 칸 혼잡도. station_code는 경로 파라미터 (예: 936, P550)."""
    if not APP_KEY:
        print("SK_APP_KEY 환경변수가 없습니다. SK Open API appKey를 설정한 뒤 다시 실행하세요.\n"
              "  예) export SK_APP_KEY=발급받은_키   (또는 프로젝트 루트 .env의 SK_APP_KEY를 로드)")
        sys.exit(1)
    url = f"{BASE}/{station_code}"
    headers = {"accept": "application/json", "appKey": APP_KEY}
    params = {"dow": dow, "hh": f"{int(hh):02d}"}
    return requests.get(url, headers=headers, params=params, timeout=10)


if __name__ == "__main__":
    r = get_stat_car("936", "SAT", "22")
    print(r.status_code)
    print(r.json())
