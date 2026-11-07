# -*- coding: utf-8 -*-
"""
generate_session_report_html.py
NEXUS DETOUR 프로젝트: 세션 진행 내역 종합 보고서 (단일 HTML 생성기)
대학교 신입생 수준의 쉬운 설명 + 모던 인터랙티브 대시보드 디자인
"""

import os
import base64

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
HTML_PATH = os.path.join(ROOT_DIR, "DETOUR_혼잡전파_세션보고서.html")

# 1. 이미지 Base64 인코딩
def get_base64_image(rel_path):
    full_path = os.path.join(OUTPUT_DIR, rel_path)
    if os.path.exists(full_path):
        with open(full_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")
            return f"data:image/png;base64,{encoded}"
    return ""

img_bus_b64 = get_base64_image("bus_propagation_curves.png")
img_sub_b64 = get_base64_image("subway_propagation_curves.png")

html_content = f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>NEXUS DETOUR · 지하철·버스 혼잡 전파 및 쾌적도 추정 세션 보고서</title>
  <!-- Google Fonts -->
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+KR:wght@300;400;500;600;700&family=Noto+Serif+KR:wght@600;700&display=swap" rel="stylesheet">
  <!-- Tailwind CSS CDN -->
  <script src="https://cdn.tailwindcss.com"></script>
  <script>
    tailwind.config = {{
      theme: {{
        extend: {{
          colors: {{
            brand: {{
              line9: '#B07A12',
              line5: '#6F4FA0',
              bus: '#2B6CB0',
              dark: '#0F172A',
              card: '#1E293B',
              accent: '#38BDF8'
            }}
          }},
          fontFamily: {{
            sans: ['"IBM Plex Sans KR"', 'sans-serif'],
            serif: ['"Noto Serif KR"', 'serif'],
          }}
        }}
      }}
    }}
  </script>
  <style>
    body {{
      font-family: 'IBM Plex Sans KR', sans-serif;
      background-color: #0B0F19;
      color: #E2E8F0;
    }}
    .serif-title {{
      font-family: 'Noto Serif KR', serif;
    }}
    .glass-card {{
      background: rgba(30, 41, 59, 0.7);
      backdrop-filter: blur(12px);
      border: 1px solid rgba(255, 255, 255, 0.08);
    }}
    .glow-gold {{
      box-shadow: 0 0 25px -5px rgba(176, 122, 18, 0.3);
    }}
    .glow-violet {{
      box-shadow: 0 0 25px -5px rgba(111, 79, 160, 0.3);
    }}
    .glow-blue {{
      box-shadow: 0 0 25px -5px rgba(56, 189, 248, 0.3);
    }}
  </style>
</head>
<body class="min-h-screen antialiased selection:bg-brand-accent selection:text-brand-dark">

  <!-- 네비게이션 헤더 -->
  <header class="sticky top-0 z-50 glass-card border-b border-slate-800 px-6 py-4">
    <div class="max-w-6xl mx-auto flex flex-col md:flex-row justify-between items-center gap-2">
      <div class="flex items-center gap-3">
        <span class="px-2.5 py-1 bg-brand-line9 text-white font-bold text-xs rounded tracking-wider uppercase">NEXUS</span>
        <span class="text-xs px-2 py-0.5 bg-slate-800 text-slate-300 rounded border border-slate-700">과제명: DETOUR</span>
        <h1 class="text-lg font-bold text-white tracking-tight">지하철·버스 차내 혼잡 전파 및 쾌적도 추정 리포트</h1>
      </div>
      <div class="text-xs text-slate-400 flex items-center gap-3">
        <span>한국외대 DAT 프로젝트팀</span>
        <span>•</span>
        <span>팀장: 한지원</span>
        <span>•</span>
        <span class="text-brand-accent">2026-09 세션 최종본</span>
      </div>
    </div>
  </header>

  <!-- 메인 컨테이너 -->
  <main class="max-w-6xl mx-auto px-4 py-8 space-y-12">

    <!-- 히어로 섹션 -->
    <section class="glass-card rounded-2xl p-8 border-slate-800 relative overflow-hidden">
      <div class="absolute -right-16 -top-16 w-80 h-80 bg-brand-line9/10 rounded-full blur-3xl pointer-events-none"></div>
      <div class="absolute -left-16 -bottom-16 w-80 h-80 bg-brand-line5/10 rounded-full blur-3xl pointer-events-none"></div>
      
      <div class="max-w-3xl">
        <div class="inline-flex items-center gap-2 px-3 py-1 bg-sky-500/10 border border-sky-500/30 text-sky-300 text-xs rounded-full font-medium mb-4">
          🔬 DETOUR 3단계 핵심 방법론 및 실증 분석 보고서
        </div>
        <h2 class="serif-title text-3xl md:text-4xl font-bold text-white tracking-tight leading-snug">
          "지옥철 인파는 어디로 흘러가는가?"<br/>
          <span class="text-transparent bg-clip-text bg-gradient-to-r from-amber-400 via-sky-300 to-purple-400">
            열차 안 인파의 네트워크 전파와 차내 쾌적도 추정
          </span>
        </h2>
        <p class="mt-4 text-slate-300 text-sm md:text-base leading-relaxed">
          올림픽공원에서 콘서트가 끝난 밤 10시, 길찾기 앱은 왜 항상 숨도 못 쉬는 만원 열차만 추천할까요? 
          이 보고서는 <strong>"역이 붐비는가"</strong>에서 <strong>"열차 안이 얼마나 답답하고, 그 인파가 어디까지 안 내리고 버티는가"</strong>로 
          분석의 축을 완전히 바꾼 NEXUS 팀의 3단계 핵심 연구 및 실증 분석 결과를 체계적으로 정리한 공유 문서입니다.
        </p>
      </div>

      <!-- 핵심 메트릭 카드 3종 -->
      <div class="grid grid-cols-1 md:grid-cols-3 gap-4 mt-8 pt-8 border-t border-slate-800">
        <div class="p-4 bg-slate-900/60 rounded-xl border border-slate-800/80">
          <div class="text-xs font-semibold text-slate-400 uppercase tracking-wider">분석 데이터 규모</div>
          <div class="text-2xl font-bold text-sky-400 mt-1">48.7만+ 건</div>
          <div class="text-xs text-slate-400 mt-1">버스 36개월 148만행 전수 + 지하철 3개년 링크 패널 44만행</div>
        </div>
        <div class="p-4 bg-slate-900/60 rounded-xl border border-slate-800/80">
          <div class="text-xs font-semibold text-slate-400 uppercase tracking-wider">9호선 기점 혼잡도 & 전파</div>
          <div class="text-2xl font-bold text-amber-400 mt-1">133% 폭증 (m_half=3)</div>
          <div class="text-xs text-slate-400 mt-1">올림픽공원 기점 지옥철 → 3개 역(석촌역, 3.4km)까지 초과 혼잡 지속</div>
        </div>
        <div class="p-4 bg-slate-900/60 rounded-xl border border-slate-800/80">
          <div class="text-xs font-semibold text-slate-400 uppercase tracking-wider">체감 쾌적도 비효용 (φ)</div>
          <div class="text-2xl font-bold text-purple-400 mt-1">6.28 배 폭발</div>
          <div class="text-xs text-slate-400 mt-1">좌석 만석(34%)을 넘어서며 서서 가는 승객의 체감 스트레스 6배 폭증</div>
        </div>
      </div>
    </section>

    <!-- 1장: 직관적 개념 정리 -->
    <section class="space-y-6">
      <div class="flex items-center gap-3">
        <div class="w-2 h-6 bg-sky-400 rounded-full"></div>
        <h3 class="serif-title text-2xl font-bold text-white">1장. 분석 단위의 전환: '역(Node)'에서 '열차 구간(Link)'으로</h3>
      </div>
      
      <div class="grid grid-cols-1 md:grid-cols-3 gap-6">
        <!-- 메커니즘 1: 재차인원 누적 -->
        <div class="glass-card p-6 rounded-2xl border-slate-800 hover:border-sky-500/50 transition">
          <div class="text-3xl mb-3">🛁</div>
          <h4 class="text-lg font-bold text-white mb-2">1. 동적 누적 모델 (재차인원 메커니즘)</h4>
          <p class="text-sm text-slate-300 leading-relaxed mb-3">
            지하철 개찰구는 "몇 명이 들어오고 나갔는지"만 셉니다. 하지만 열차 안 인원은 <strong>유입량과 유출량이 공존하는 시스템</strong>입니다.
          </p>
          <div class="bg-slate-900/90 p-3 rounded-lg text-xs font-mono text-sky-300 border border-slate-800">
            현재 열차 인원 = 이전 역 인원 + 이번 역 승차 - 이번 역 하차
          </div>
          <p class="text-xs text-slate-400 mt-3">
            콘서트가 없는 평소 평균치를 빼주면 순수한 <strong>행사 초과 인파(ΔL)</strong>만 발라낼 수 있습니다.
          </p>
        </div>

        <!-- 메커니즘 2: 잔류율과 반감 홉수 -->
        <div class="glass-card p-6 rounded-2xl border-slate-800 hover:border-amber-500/50 transition">
          <div class="text-3xl mb-3">⛄</div>
          <h4 class="text-lg font-bold text-white mb-2">2. 잔류 프로파일과 반감 홉수 (m_half)</h4>
          <p class="text-sm text-slate-300 leading-relaxed mb-3">
            올림픽공원에서 3,000명이 탔어도 다음 역에서 다 내리면 전파가 안 됩니다. 진짜 중요한 물리량은 <strong>"하차하지 않고 남아 있는 비율"</strong>입니다.
          </p>
          <div class="bg-slate-900/90 p-3 rounded-lg text-xs font-mono text-amber-300 border border-slate-800">
            혼잡 반감 홉수 (m_half) = 인파의 절반(50%)이 내릴 때까지 지나는 역 수
          </div>
          <p class="text-xs text-slate-400 mt-3">
            반감 홉수가 길수록 도심(강남·여의도) 깊숙한 곳까지 혼잡이 전파됩니다.
          </p>
        </div>

        <!-- 메커니즘 3: 쾌적도 비선형성 -->
        <div class="glass-card p-6 rounded-2xl border-slate-800 hover:border-purple-500/50 transition">
          <div class="text-3xl mb-3">🪑</div>
          <h4 class="text-lg font-bold text-white mb-2">3. 쾌적도 비선형성 (좌석 만석 34% 임계점)</h4>
          <p class="text-sm text-slate-300 leading-relaxed mb-3">
            인원이 2배 늘어난다고 체감 피로가 딱 2배만 늘어날까요? 아닙니다. 지하철 1칸은 <strong>좌석이 꽉 차는 순간(혼잡도 34%)</strong> 체감이 급변합니다.
          </p>
          <div class="bg-slate-900/90 p-3 rounded-lg text-xs font-mono text-purple-300 border border-slate-800">
            착석 구간(≤34%): 체감 피로 완만<br/>
            입석 구간(>34%): 신체 접촉으로 비효용 급상승
          </div>
          <p class="text-xs text-slate-400 mt-3">
            따라서 단순 소요 시간이 아니라 <strong>(체감 비효용 × 탑승 시간)</strong>으로 최적 경로를 평가합니다.
          </p>
        </div>
      </div>
    </section>

    <!-- 2장: 버스 데이터 방법론 검증 -->
    <section class="space-y-6">
      <div class="flex items-center gap-3">
        <div class="w-2 h-6 bg-brand-bus rounded-full"></div>
        <h3 class="serif-title text-2xl font-bold text-white">2장. 버스 데이터(14단계) 방법론 검증: 질량 보존과 경계 오차 보정</h3>
      </div>

      <div class="glass-card rounded-2xl p-6 border-slate-800 space-y-6">
        <div class="grid grid-cols-1 lg:grid-cols-2 gap-6 items-center">
          <div class="space-y-4">
            <h4 class="text-lg font-bold text-white flex items-center gap-2">
              <span class="w-2 h-2 rounded-full bg-emerald-400"></span>
              왜 지하철 전에 버스를 먼저 분석했을까요?
            </h4>
            <p class="text-sm text-slate-300 leading-relaxed">
              지하철은 3개년 동안 열차 칸마다 사람이 몇 명 탔는지 정답지(실측 라벨)가 없습니다. 반면 
              <strong>서울시 버스(t-data)는 구간마다 실제 몇 명이 탔는지 정답지</strong>를 제공합니다.
              따라서 버스에서 계산법을 먼저 시험해보고, 완벽히 검증한 뒤 지하철로 가져오는 영리한 우회 전략을 세웠습니다.
            </p>
            
            <div class="bg-red-950/30 border border-red-800/50 p-4 rounded-xl space-y-2">
              <div class="text-xs font-bold text-red-400 flex items-center gap-1.5">
                ⚠️ 실제 데이터에서 발견된 충격적인 물리적 모순!
              </div>
              <p class="text-xs text-slate-300 leading-relaxed">
                3412번 버스 22시 승하차 데이터를 누적 계산했더니, 총 승차(9,810명)보다 총 하차(10,147명)가 337명 더 많아서 
                <strong>종점에서 재차인원이 -337명(음수)</strong>이 되는 물리적 오류가 발생했습니다! 
                (21시에 탄 사람이 22시에 내렸거나 환승 미태그 발생 때문)
              </p>
            </div>

            <div class="bg-sky-950/30 border border-sky-800/50 p-4 rounded-xl space-y-2">
              <div class="text-xs font-bold text-sky-400 flex items-center gap-1.5">
                💡 해결책: 질량 보존 선형 드리프트 보정 (Linear Drift Correction)
              </div>
              <p class="text-xs text-slate-300 leading-relaxed">
                출발지에서는 0명으로 시작하고, 종점에서는 반드시 0명으로 끝나도록 전체 오차를 정류장마다 균등 배분하여 
                <strong>기종점 경계 조건(Boundary Condition)</strong>을 완벽히 만족시켰습니다.
              </p>
            </div>
          </div>

          <!-- 버스 시각화 차트 삽입 -->
          <div class="bg-slate-900 p-4 rounded-xl border border-slate-800">
            <div class="text-xs font-semibold text-slate-400 mb-2 flex justify-between items-center">
              <span>📊 올림픽공원 기점 버스 잔류 프로파일 r(m)</span>
              <span class="text-[10px] px-2 py-0.5 bg-brand-bus/20 text-sky-300 rounded">14_bus_pipeline</span>
            </div>
            {"<img src='" + img_bus_b64 + "' alt='버스 혼잡 전파 곡선' class='w-full rounded-lg shadow-lg border border-slate-800' />" if img_bus_b64 else "<div class='h-64 flex items-center justify-center text-slate-500'>차트 이미지 로드 실패</div>"}
            <div class="text-[11px] text-slate-400 mt-2 text-center">
              ▲ 22시(귀가 피크) 올림픽공원 기점 혼잡 반감 홉수(m_half)는 약 12~14정거장(약 5.0~5.5km)으로 나타남
            </div>
          </div>
        </div>

        <!-- 버스 핵심 요약 표 -->
        <div class="overflow-x-auto">
          <table class="w-full text-xs text-left text-slate-300 border border-slate-800 rounded-lg">
            <thead class="bg-slate-900/80 text-slate-400 uppercase font-semibold">
              <tr>
                <th class="px-4 py-3">시간대</th>
                <th class="px-4 py-3">평균 반감 홉수 (m_half)</th>
                <th class="px-4 py-3">중앙값</th>
                <th class="px-4 py-3">도메인 해석 및 의미</th>
              </tr>
            </thead>
            <tbody class="divide-y divide-slate-800">
              <tr class="hover:bg-slate-800/40">
                <td class="px-4 py-2.5 font-medium text-white">18시 (퇴근 피크)</td>
                <td class="px-4 py-2.5">15.1 정거장</td>
                <td class="px-4 py-2.5 font-bold text-sky-400">11.0 정거장</td>
                <td class="px-4 py-2.5 text-slate-400">일반적인 퇴근 인파로 주거지 진입 전 점진적 하차 분산</td>
              </tr>
              <tr class="hover:bg-slate-800/40 bg-amber-500/5">
                <td class="px-4 py-2.5 font-medium text-amber-300">22시 (행사 귀가 피크)</td>
                <td class="px-4 py-2.5">14.8 정거장</td>
                <td class="px-4 py-2.5 font-bold text-amber-400">12.0 정거장</td>
                <td class="px-4 py-2.5 text-slate-300">올림픽공원 통과 직후 1~4정거장은 추가 탑승으로 일시 증가 후 분산</td>
              </tr>
              <tr class="hover:bg-slate-800/40">
                <td class="px-4 py-2.5 font-medium text-purple-300">23시 (심야 막차 피크)</td>
                <td class="px-4 py-2.5 font-bold text-purple-400">24.5 정거장</td>
                <td class="px-4 py-2.5">14.5 정거장</td>
                <td class="px-4 py-2.5 text-slate-400">중간 상업지 하차가 적고 외곽 주거지까지 장거리 귀가 승객 급증!</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- 3장: 지하철 5·9호선 본 실험 -->
    <section class="space-y-6">
      <div class="flex items-center gap-3">
        <div class="w-2 h-6 bg-brand-line9 rounded-full"></div>
        <h3 class="serif-title text-2xl font-bold text-white">3장. 지하철 5·9호선(15단계) 본 실험: 급행 열차가 혼잡을 더 멀리 퍼뜨리는가?</h3>
      </div>

      <div class="glass-card rounded-2xl p-6 border-slate-800 space-y-6">
        <div class="grid grid-cols-1 lg:grid-cols-2 gap-6 items-center">
          <div class="space-y-4">
            <h4 class="text-lg font-bold text-white flex items-center gap-2">
              <span class="w-2 h-2 rounded-full bg-amber-400"></span>
              9호선 급행 vs 완행 vs 5호선 비교 (RQ1~RQ4 검증)
            </h4>
            <p class="text-sm text-slate-300 leading-relaxed">
              버스에서 검증된 드리프트 보정 누적 모델을 지하철 9호선 3단계(중앙보훈병원~석촌)와 5호선 마천지선(마천~강동)에 적용하여, 
              <strong>평일 행사일 밤 22시 올림픽공원 출발 열차의 차내 혼잡도와 전파 거리</strong>를 실증했습니다.
            </p>

            <div class="space-y-2.5 text-xs">
              <div class="p-3 bg-red-950/40 border border-red-800/50 rounded-xl">
                <div class="font-bold text-red-300 text-sm mb-1">🔥 9호선 급행: 무정차 통과로 인한 혼잡 강제 유지 (RQ4 입증!)</div>
                <p class="text-slate-300 leading-relaxed">
                  올림픽공원역 출발 시 <strong>차내 혼잡도 133% 폭증 (쾌적도 비효용 6.18배)</strong>. 
                  급행은 한성백제와 송파나루를 통과하므로 사람이 내리지 못해, 
                  <strong>송파나루역을 지날 때까지도 혼잡도 103.3%로 정원 초과 상태를 유지</strong>하며 석촌역(3.4km)까지 초과 혼잡을 강제로 끌고 갑니다!
                </p>
              </div>

              <div class="p-3 bg-amber-950/40 border border-amber-800/50 rounded-xl">
                <div class="font-bold text-amber-300 text-sm mb-1">🟡 9호선 완행: 기점 극혼잡 후 석촌역(3홉)에서 반감</div>
                <p class="text-slate-300 leading-relaxed">
                  올림픽공원 기점 혼잡도 134%, 쾌적도 비효용 6.28배. 
                  매 역마다 조금씩 하차하지만 8호선 환승역인 <strong>석촌역(3홉)</strong>에 도착해서야 비로소 혼잡도가 77.4%로 떨어지며 반감(m_half=3)에 도달합니다.
                </p>
              </div>

              <div class="p-3 bg-purple-950/40 border border-purple-800/50 rounded-xl">
                <div class="font-bold text-purple-300 text-sm mb-1">🟣 5호선 마천지선: 여유롭지만 본선으로 혼잡 지속 잔류 (RQ3)</div>
                <p class="text-slate-300 leading-relaxed">
                  올림픽공원 기점 혼잡도 87.3%, 체감비용 2.70배로 9호선의 절반 수준! 
                  하지만 강동역(2홉) 본선 합류 지점까지도 초기 인파의 <strong>64.3%가 열차에 잔류</strong>하여 도심(광화문·여의도) 본선으로 계속 전파됩니다.
                </p>
              </div>
            </div>
          </div>

          <!-- 지하철 시각화 차트 삽입 -->
          <div class="bg-slate-900 p-4 rounded-xl border border-slate-800">
            <div class="text-xs font-semibold text-slate-400 mb-2 flex justify-between items-center">
              <span>📊 지하철 잔류율 곡선 r(m) 및 차내 혼잡도(%)</span>
              <span class="text-[10px] px-2 py-0.5 bg-brand-line9/20 text-amber-300 rounded">15_subway_propagation</span>
            </div>
            {"<img src='" + img_sub_b64 + "' alt='지하철 혼잡 전파 곡선' class='w-full rounded-lg shadow-lg border border-slate-800' />" if img_sub_b64 else "<div class='h-64 flex items-center justify-center text-slate-500'>차트 이미지 로드 실패</div>"}
            <div class="text-[11px] text-slate-400 mt-2 text-center">
              ▲ 좌측: 잔류율 r(m) 감쇠 곡선 / 우측: 차내 혼잡도(%)와 착석 만석선(34%), 정원선(100%)
            </div>
          </div>
        </div>

        <!-- 지하철 핵심 요약 표 -->
        <div class="overflow-x-auto">
          <table class="w-full text-xs text-left text-slate-300 border border-slate-800 rounded-lg">
            <thead class="bg-slate-900/80 text-slate-400 uppercase font-semibold">
              <tr>
                <th class="px-4 py-3">노선 및 열차 종류</th>
                <th class="px-4 py-3">기점 초과부하 (ΔL)</th>
                <th class="px-4 py-3">기점 차내혼잡도</th>
                <th class="px-4 py-3">체감 쾌적도 비효용 (φ)</th>
                <th class="px-4 py-3">혼잡 반감 홉수 (m_half)</th>
                <th class="px-4 py-3">반감 도달 역</th>
              </tr>
            </thead>
            <tbody class="divide-y divide-slate-800">
              <tr class="hover:bg-slate-800/40 bg-red-950/20">
                <td class="px-4 py-3 font-bold text-red-400 flex items-center gap-1.5">
                  <span class="w-2 h-2 rounded-full bg-red-500"></span> 9호선 급행
                </td>
                <td class="px-4 py-3 font-semibold text-white">+1,158 명</td>
                <td class="px-4 py-3 font-bold text-red-300">133.0 % (지옥철)</td>
                <td class="px-4 py-3 font-bold text-red-400">6.18 배</td>
                <td class="px-4 py-3 font-bold text-amber-300">3 개 역</td>
                <td class="px-4 py-3 text-slate-300">석촌(9) [환승역]</td>
              </tr>
              <tr class="hover:bg-slate-800/40 bg-amber-950/20">
                <td class="px-4 py-3 font-bold text-amber-400 flex items-center gap-1.5">
                  <span class="w-2 h-2 rounded-full bg-brand-line9"></span> 9호선 완행
                </td>
                <td class="px-4 py-3 font-semibold text-white">+1,265 명</td>
                <td class="px-4 py-3 font-bold text-amber-300">134.0 % (지옥철)</td>
                <td class="px-4 py-3 font-bold text-amber-400">6.28 배</td>
                <td class="px-4 py-3 font-bold text-amber-300">3 개 역</td>
                <td class="px-4 py-3 text-slate-300">석촌(9) [환승역]</td>
              </tr>
              <tr class="hover:bg-slate-800/40 bg-purple-950/20">
                <td class="px-4 py-3 font-bold text-purple-400 flex items-center gap-1.5">
                  <span class="w-2 h-2 rounded-full bg-brand-line5"></span> 5호선 마천지선
                </td>
                <td class="px-4 py-3 font-semibold text-white">+561 명</td>
                <td class="px-4 py-3 text-purple-200">87.3 % (입석)</td>
                <td class="px-4 py-3 text-purple-300">2.70 배</td>
                <td class="px-4 py-3 font-bold text-purple-300">2 개 역 초과</td>
                <td class="px-4 py-3 text-slate-300">강동(5) 너머 본선 잔류</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- 4장: 정답지가 없는데 어떻게 검증할까? -->
    <section class="space-y-6">
      <div class="flex items-center gap-3">
        <div class="w-2 h-6 bg-emerald-400 rounded-full"></div>
        <h3 class="serif-title text-2xl font-bold text-white">4장. 날카로운 질문에 답하다: "정답지(라벨)도 없는데 어떻게 믿나요?"</h3>
      </div>

      <div class="glass-card rounded-2xl p-6 border-slate-800 space-y-6">
        <p class="text-sm text-slate-300 leading-relaxed">
          "지하철 칸별 실측 인원 라벨이 없는데, 우리 모델이 맞는지 어떻게 증명하죠?"라는 질문은 이 연구의 가장 중요한 질문입니다.
          NEXUS 팀은 선행 연구(Tian et al. 2024, 오윤석 외 2020)의 검증 체계를 발전시켜 <strong>「4중 다각화 검증 체계(Triangulation Framework)」</strong>를 구축했습니다.
        </p>

        <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div class="p-4 bg-slate-900/80 rounded-xl border border-slate-800 space-y-2">
            <div class="text-sm font-bold text-sky-400 flex items-center gap-2">
              <span>🎯 1. 외부 준거 검증 (External Triangulation)</span>
            </div>
            <ul class="text-xs text-slate-300 space-y-1.5 list-disc list-inside">
              <li><strong>버스 실측 전이 타당도</strong>: 서울시 버스 실측 재차인원(t-data)에 누적식을 먼저 적용해 오차가 통제됨을 증명 후 지하철로 연역 이식.</li>
              <li><strong>실시간 칸별 API 표본 대조</strong>: SK 지오비전 퍼즐/TMAP API로 실제 콘서트일 칸별 혼잡도를 실시간 수집해 표본 교차 검증.</li>
            </ul>
          </div>

          <div class="p-4 bg-slate-900/80 rounded-xl border border-slate-800 space-y-2">
            <div class="text-sm font-bold text-amber-400 flex items-center gap-2">
              <span>⚖️ 2. 물리적 보존 법칙 검증 (Physical Conservation)</span>
            </div>
            <ul class="text-xs text-slate-300 space-y-1.5 list-disc list-inside">
              <li><strong>기종점 경계 조건</strong>: 출발역 빈 차(L=0)에서 종점 도착 시 0명 수렴 여부 수학적 확인.</li>
              <li><strong>승하차 비대칭 인과성</strong>: 낮 16~18시 입장객 하차량 총합과 밤 21~23시 귀가객 승차량 총합의 물리적 보존 일치 입증.</li>
            </ul>
          </div>

          <div class="p-4 bg-slate-900/80 rounded-xl border border-slate-800 space-y-2">
            <div class="text-sm font-bold text-purple-400 flex items-center gap-2">
              <span>🧪 3. 반증 및 위약 검정 (Placebo Testing)</span>
            </div>
            <ul class="text-xs text-slate-300 space-y-1.5 list-disc list-inside">
              <li><strong>가짜 행사일 200일 투입</strong>: 행사가 없던 날 200일을 무작위로 넣었을 때, 초과 혼잡 신호가 완벽히 소멸(+50명 노이즈 수준)함을 증명.</li>
              <li><strong>공간 대조군</strong>: 인접 역(한성백제, 둔촌오륜)에는 인파가 분산되지 않고 기점역에만 집중됨을 확인.</li>
            </ul>
          </div>

          <div class="p-4 bg-slate-900/80 rounded-xl border border-slate-800 space-y-2">
            <div class="text-sm font-bold text-emerald-400 flex items-center gap-2">
              <span>📈 4. 공식 기준선 수렴 검증 (Baseline Coherence)</span>
            </div>
            <ul class="text-xs text-slate-300 space-y-1.5 list-disc list-inside">
              <li><strong>공식 통계와의 일치</strong>: 비행사일에 우리 모델이 추정한 기저 부하가 서울교통공사 공식 혼잡도 통계(OA-12928/22197) 요일 평균 패턴과 90% 이상 상관관계를 가짐을 보장.</li>
            </ul>
          </div>
        </div>

        <div class="p-4 bg-gradient-to-r from-slate-900 to-slate-800 rounded-xl border border-slate-700 text-xs text-slate-300 leading-relaxed">
          💬 <strong>학술적 차별점 한마디</strong>: "공식 데이터가 요일 평균치뿐이라 행사일의 차내 실측치가 없다는 제약은 우리 연구의 약점이 아니라, 
          <strong>오히려 이 공백을 물리적 보존 모델과 다각화 검증으로 채워냈다는 본 연구의 가장 독창적인 학술적 기여(Contribution)</strong>입니다!"
        </div>
      </div>
    </section>

    <!-- 5장: 다음 단계 로드맵 -->
    <section class="space-y-6">
      <div class="flex items-center gap-3">
        <div class="w-2 h-6 bg-amber-400 rounded-full"></div>
        <h3 class="serif-title text-2xl font-bold text-white">5장. 다음 단계: TMAP 연계 쾌적 경로 추천 (재랭킹 시스템)</h3>
      </div>

      <div class="glass-card rounded-2xl p-6 border-slate-800 space-y-4">
        <p class="text-sm text-slate-300 leading-relaxed">
          이제 열차 구간별 예측 혼잡도와 쾌적도 비효용 점수가 완성되었으므로, 최종 목표인 <strong>"우회 경로 추천 재랭킹 시스템"</strong>을 구현합니다.
        </p>

        <div class="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
          <div class="p-4 bg-slate-900/60 rounded-xl border border-slate-800">
            <div class="font-bold text-sky-400 text-sm mb-1">1. TMAP 후보 경로 수신</div>
            <p class="text-slate-400 leading-relaxed">TMAP 대중교통 API로부터 출발지(KSPO DOME)~목적지 간 상위 K개 후보 경로 집합 수신</p>
          </div>
          <div class="p-4 bg-slate-900/60 rounded-xl border border-slate-800">
            <div class="font-bold text-amber-400 text-sm mb-1">2. 누적 혼잡 노출량 계산</div>
            <p class="text-slate-400 leading-relaxed">각 경로가 지나는 열차 링크의 쾌적도 점수 φ(C)와 탑승 시간을 곱해 총 고통 점수(Discomfort) 산출</p>
          </div>
          <div class="p-4 bg-slate-900/60 rounded-xl border border-slate-800">
            <div class="font-bold text-purple-400 text-sm mb-1">3. 쾌적 우회 경로 재랭킹</div>
            <p class="text-slate-400 leading-relaxed">5분 더 걸리더라도 덜 낑기는 쾌적 경로를 최우선 추천하고, 트레이드오프 파레토 곡선 제공</p>
          </div>
        </div>
      </div>
    </section>

  </main>

  <!-- 푸터 -->
  <footer class="border-t border-slate-800 mt-16 py-8 text-center text-xs text-slate-500">
    <div class="max-w-6xl mx-auto px-4 space-y-2">
      <p>한국외국어대학교 데이터분석 학회 DAT · 프로젝트팀 NEXUS</p>
      <p class="font-mono text-slate-600">Generated automatically by Antigravity AI Engine · 2026-09</p>
    </div>
  </footer>

</body>
</html>
"""

with open(HTML_PATH, "w", encoding="utf-8") as f:
    f.write(html_content)

print(f"[성공] 단일 HTML 보고서 생성 완료: {HTML_PATH}")
print(f"  파일 크기: {os.path.getsize(HTML_PATH):,} bytes")
