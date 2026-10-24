import os
import pptx
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

# 1. 프레젠테이션 초기화 및 와이드스크린 (16:9) 설정
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank_slide_layout = prs.slide_layouts[6]

# 2. 디자인 컬러 팔레트 (어반 컴퓨팅 & MAXIMUS 프로젝트 테마)
NAVY_DARK    = RGBColor(15, 23, 42)     # #0F172A (배경 / 메인 다크)
BLUE_TECH    = RGBColor(37, 99, 235)    # #2563EB (포인트 블루)
ORANGE_MAX   = RGBColor(234, 88, 12)    # #EA580C (막시무스 액센트 오렌지)
EMERALD_ACC  = RGBColor(16, 185, 129)   # #10B981 (소비 전환 / 에메랄드)
BG_LIGHT     = RGBColor(248, 250, 252)  # #F8FAFC (슬라이드 밝은 배경)
CARD_BG      = RGBColor(255, 255, 255)  # #FFFFFF (카드 컨테이너)
CARD_BORDER  = RGBColor(226, 232, 240)  # #E2E8F0 (카드 경계선)
TEXT_MAIN    = RGBColor(30, 41, 59)     # #1E293B (본문 텍스트)
TEXT_MUTED   = RGBColor(100, 116, 139)  # #64748B (보조 텍스트)
TEXT_WHITE   = RGBColor(255, 255, 255)
CARD_LIGHT_BLUE = RGBColor(239, 246, 255) # #EFF6FF

FONT_HEADING = "Malgun Gothic"
FONT_BODY    = "Malgun Gothic"

FIGURES_DIR = r"c:\Users\User\Desktop\NEXUS\정기세션\outputs\paper_figures"

def set_slide_background(slide, color):
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = color
    bg.line.fill.background()
    return bg

def add_header(slide, tag_text, title_text, subtitle_text, dark_mode=False):
    tag_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.45), Inches(10), Inches(0.35))
    tf_tag = tag_box.text_frame
    tf_tag.word_wrap = True
    tf_tag.margin_left = tf_tag.margin_top = tf_tag.margin_right = tf_tag.margin_bottom = 0
    p_tag = tf_tag.paragraphs[0]
    p_tag.text = tag_text.upper()
    p_tag.font.name = FONT_HEADING
    p_tag.font.size = Pt(10)
    p_tag.font.bold = True
    p_tag.font.color.rgb = ORANGE_MAX if dark_mode else BLUE_TECH

    title_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.75), Inches(11.5), Inches(0.55))
    tf_title = title_box.text_frame
    tf_title.word_wrap = True
    tf_title.margin_left = tf_title.margin_top = tf_title.margin_right = tf_title.margin_bottom = 0
    p_title = tf_title.paragraphs[0]
    p_title.text = title_text
    p_title.font.name = FONT_HEADING
    p_title.font.size = Pt(22)
    p_title.font.bold = True
    p_title.font.color.rgb = TEXT_WHITE if dark_mode else NAVY_DARK

    if subtitle_text:
        sub_box = slide.shapes.add_textbox(Inches(0.8), Inches(1.35), Inches(11.5), Inches(0.35))
        tf_sub = sub_box.text_frame
        tf_sub.word_wrap = True
        tf_sub.margin_left = tf_sub.margin_top = tf_sub.margin_right = tf_sub.margin_bottom = 0
        p_sub = tf_sub.paragraphs[0]
        p_sub.text = subtitle_text
        p_sub.font.name = FONT_BODY
        p_sub.font.size = Pt(11)
        p_sub.font.color.rgb = RGBColor(148, 163, 184) if dark_mode else TEXT_MUTED

def add_footer(slide, current_idx, total_slides=12, dark_mode=False):
    footer_box = slide.shapes.add_textbox(Inches(0.8), Inches(7.05), Inches(11.733), Inches(0.3))
    tf = footer_box.text_frame
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = f"MAXIMUS Seminar | KDD '12 DRoF Review & MAX-DCR Integration                                              {current_idx} / {total_slides}"
    p.font.name = FONT_BODY
    p.font.size = Pt(9)
    p.font.color.rgb = RGBColor(100, 116, 139) if dark_mode else RGBColor(148, 163, 184)

def add_card(slide, left, top, width, height, bg_color=CARD_BG, border_color=CARD_BORDER):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    if border_color:
        card.line.color.rgb = border_color
        card.line.width = Pt(1)
    else:
        card.line.fill.background()
    return card

# ==========================================
# SLIDE 1: Title Slide (Dark Theme)
# ==========================================
slide1 = prs.slides.add_slide(blank_slide_layout)
set_slide_background(slide1, NAVY_DARK)

badge = slide1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.5), Inches(3.4), Inches(0.4))
badge.fill.solid()
badge.fill.fore_color.rgb = RGBColor(30, 41, 59)
badge.line.color.rgb = ORANGE_MAX
badge.line.width = Pt(1.5)
tf_b = badge.text_frame
p_b = tf_b.paragraphs[0]
p_b.text = "ACM KDD 2012 HIGHLIGHT"
p_b.font.size = Pt(11)
p_b.font.bold = True
p_b.font.color.rgb = ORANGE_MAX
p_b.alignment = PP_ALIGN.CENTER

title_box = slide1.shapes.add_textbox(Inches(0.8), Inches(2.2), Inches(11.5), Inches(2.2))
tf = title_box.text_frame
tf.word_wrap = True
p1 = tf.paragraphs[0]
p1.text = "Discovering Regions of Different Functions\nin a City Using Human Mobility and POIs"
p1.font.name = FONT_HEADING
p1.font.size = Pt(32)
p1.font.bold = True
p1.font.color.rgb = TEXT_WHITE

p2 = tf.add_paragraph()
p2.text = "인간 이동 데이터와 POI를 융합한 어반 컴퓨팅 도시 기능 지역 발굴 프레임워크 (DRoF)"
p2.font.name = FONT_BODY
p2.font.size = Pt(16)
p2.font.color.rgb = RGBColor(148, 163, 184)
p2.space_before = Pt(16)

add_card(slide1, Inches(0.8), Inches(5.0), Inches(11.733), Inches(1.5), bg_color=RGBColor(30, 41, 59), border_color=RGBColor(51, 65, 85))
info_box = slide1.shapes.add_textbox(Inches(1.1), Inches(5.2), Inches(11.1), Inches(1.1))
tf_info = info_box.text_frame
tf_info.word_wrap = True

p_i1 = tf_info.paragraphs[0]
p_i1.text = "• 원저자: Jing Yuan, Yu Zheng, Xing Xie (Microsoft Research Asia - 어반 컴퓨팅 연구팀)"
p_i1.font.size = Pt(13); p_i1.font.color.rgb = TEXT_WHITE

p_i2 = tf_info.add_paragraph()
p_i2.text = "• 핵심 의의: 정적 장소(POI)와 동적 이동(Mobility)을 결합하여 지역의 복합 기능을 밝힌 기념비적 연구"
p_i2.font.size = Pt(12); p_i2.font.color.rgb = RGBColor(203, 213, 225); p_i2.space_before = Pt(6)

p_i3 = tf_info.add_paragraph()
p_i3.text = "• 리뷰 기준: 팀 막시무스 (MAXIMUS) · 동대문구 출발 50분 생활권 목적별 상권/목적지 추천 (MAX-DCR)"
p_i3.font.size = Pt(12); p_i3.font.color.rgb = ORANGE_MAX; p_i3.space_before = Pt(6)

add_footer(slide1, 1, 12, dark_mode=True)


# ==========================================
# SLIDE 2: Background & Problem Formulation
# ==========================================
slide2 = prs.slides.add_slide(blank_slide_layout)
set_slide_background(slide2, BG_LIGHT)
add_header(slide2, "1. Background & Motivation", "도시 기능 지역(Functional Regions)과 기존 기법의 한계", "도시는 주거, 상업, 교육 등 다양한 복합 기능을 수행하며, 단일 데이터 소스로는 이를 완벽히 포착할 수 없음")

add_card(slide2, Inches(0.8), Inches(1.8), Inches(6.0), Inches(4.9))
box_l = slide2.shapes.add_textbox(Inches(1.1), Inches(2.0), Inches(5.4), Inches(4.5))
tf_l = box_l.text_frame; tf_l.word_wrap = True

p = tf_l.paragraphs[0]
p.text = "🔍 도시 기능 지역 발굴의 의의"
p.font.size = Pt(15); p.font.bold = True; p.font.color.rgb = NAVY_DARK

p = tf_l.add_paragraph()
p.text = "• 시민의 라이프스타일과 도시 계획에 의해 형성되는 기초 사회·경제 단위\n• 여행 추천, 상권 분석 및 입지 선정, 도시계획 사후 평가의 핵심 기준"
p.font.size = Pt(12); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(6)

p = tf_l.add_paragraph()
p.text = "❌ 기존 단일 데이터의 치명적 한계"
p.font.size = Pt(15); p.font.bold = True; p.font.color.rgb = RGBColor(220, 38, 38); p.space_before = Pt(16)

p = tf_l.add_paragraph()
p.text = "1. POI(정적 장소 속성)만 사용할 경우:\n   - 장소의 '질적 가치(실제 방문 빈도)'와 '도시 간 상호작용' 부재\n   - 동네 백반집과 성수동 핫플 맛집이 동일하게 '식당 1개'로 취급됨\n   - 한 구역이 갖는 복합 기능(주거+상업)을 제대로 반영 못 함"
p.font.size = Pt(11); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(6)

p = tf_l.add_paragraph()
p.text = "2. Mobility(동적 이동 데이터)만 사용할 경우:\n   - 유출입 시간대와 통행량은 알 수 있으나 장소의 '의미론적 성격' 불명\n   - 경복궁(유적지)과 대형 쇼핑몰(상업)의 주말 유입 곡선이 동일해 같은 곳으로 오분류됨"
p.font.size = Pt(11); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(8)

add_card(slide2, Inches(7.1), Inches(1.8), Inches(5.433), Inches(4.9))
fig1_path = os.path.join(FIGURES_DIR, "fig1_objectives.png")
if os.path.exists(fig1_path):
    slide2.shapes.add_picture(fig1_path, Inches(7.4), Inches(2.0), width=Inches(4.833))

box_r_caption = slide2.shapes.add_textbox(Inches(7.3), Inches(5.3), Inches(5.0), Inches(1.2))
tf_rc = box_r_caption.text_frame; tf_rc.word_wrap = True
p = tf_rc.paragraphs[0]
p.text = "[Figure 1] 본 연구의 핵심 목표:\n(a) 주요 도로망 기반 기능 지역 군집화\n(b) KDE 기반 기능별 공간적 발현 강도(Intensity) 도출\n💡 'POI(정적 맥락) + 이동 패턴(동적 흐름)'의 완벽한 융합 필요!"
p.font.size = Pt(11); p.font.color.rgb = TEXT_MUTED

add_footer(slide2, 2, 12)


# ==========================================
# SLIDE 3: Overall Architecture (DRoF)
# ==========================================
slide3 = prs.slides.add_slide(blank_slide_layout)
set_slide_background(slide3, BG_LIGHT)
add_header(slide3, "2. Architecture", "DRoF (Discovers Regions of different Functions) 프레임워크 개요", "도로망 지도 분할부터 자연어 처리 토픽 모델 전이, 영역 식별까지 체계적인 3단계 파이프라인")

fig2_path = os.path.join(FIGURES_DIR, "fig2_framework.png")
if os.path.exists(fig2_path):
    add_card(slide3, Inches(5.8), Inches(1.8), Inches(6.733), Inches(4.9))
    slide3.shapes.add_picture(fig2_path, Inches(6.1), Inches(2.0), width=Inches(6.133))

add_card(slide3, Inches(0.8), Inches(1.8), Inches(4.7), Inches(4.9))
box_phases = slide3.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(4.3), Inches(4.5))
tf_p = box_phases.text_frame; tf_p.word_wrap = True

p = tf_p.paragraphs[0]
p.text = "📍 Step 1. 지도 분할 (Map Segmentation)"
p.font.size = Pt(13); p.font.bold = True; p.font.color.rgb = BLUE_TECH

p = tf_p.add_paragraph()
p.text = "• 고속도로/간선도로(Level 0~2) 기준 이진 래스터화\n• 컴퓨터 비전 모폴로지(팽창→세선화→CCL)를 통한 500여 개 '기본 구역(Formal Region)' 분할"
p.font.size = Pt(11); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(4)

p = tf_p.add_paragraph()
p.text = "📍 Step 2. 토픽 모델링 (DMR Topic Discovery)"
p.font.size = Pt(13); p.font.bold = True; p.font.color.rgb = ORANGE_MAX; p.space_before = Pt(14)

p = tf_p.add_paragraph()
p.text = "• 문서(구역) - 토픽(기능) - 단어(이동) - 메타(POI) 비유\n• DMR(Dirichlet Multinomial Regression)을 통해 각 구역의 복합 기능 확률 분포(θ_r) 추론"
p.font.size = Pt(11); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(4)

p = tf_p.add_paragraph()
p.text = "📍 Step 3. 영역 식별 및 강도 추정 (Territory)"
p.font.size = Pt(13); p.font.bold = True; p.font.color.rgb = EMERALD_ACC; p.space_before = Pt(14)

p = tf_p.add_paragraph()
p.text = "• K-Means 클러스터링으로 기능 지역 집계 (k=9)\n• 가우시안 커널 밀도 추정(KDE)으로 핵심 코어 도출\n• POI 랭킹 & 이동 패턴 결합 시맨틱 명명"
p.font.size = Pt(11); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(4)

add_footer(slide3, 3, 12)


# ==========================================
# SLIDE 4: Step 1. Map Segmentation
# ==========================================
slide4 = prs.slides.add_slide(blank_slide_layout)
set_slide_background(slide4, BG_LIGHT)
add_header(slide4, "Step 1. Map Segmentation", "도로망 기반 기본 구역(Formal Region) 분할", "인위적 바둑판식 격자가 아닌 주요 간선도로망을 울타리로 삼는 현실적 공간 단위 분할")

add_card(slide4, Inches(0.8), Inches(1.8), Inches(5.3), Inches(4.9))
box_seg = slide4.shapes.add_textbox(Inches(1.1), Inches(2.0), Inches(4.7), Inches(4.5))
tf_s = box_seg.text_frame; tf_s.word_wrap = True

p = tf_s.paragraphs[0]
p.text = "🛣️ 왜 도로망 기반 '기본 구역'인가?"
p.font.size = Pt(14); p.font.bold = True; p.font.color.rgb = NAVY_DARK

p = tf_s.add_paragraph()
p.text = "• 사람들은 도로로 둘러싸인 구역 내 거주하며 POI도 그 안에 위치함\n• 모든 도시 통행의 출발지(Origin)와 목적지(Destination)가 됨\n• 베이징 레벨 0(고속도로), 1(도시고속), 2(간선도로) 채택"
p.font.size = Pt(11); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(4)

p = tf_s.add_paragraph()
p.text = "⚙️ 래스터 모폴로지 3단계 파이프라인"
p.font.size = Pt(14); p.font.bold = True; p.font.color.rgb = BLUE_TECH; p.space_before = Pt(14)

p = tf_s.add_paragraph()
p.text = "1. 팽창 (Dilation):\n   도로를 두껍게 부풀려 유턴 차선, 고가도로 등 불필요한 세부 잡음 메움\n2. 세선화 (Thinning):\n   도로의 뼈대만 남기고 1픽셀로 가늘게 깎아 원래 구역 면적 회복\n3. 연결 요소 라벨링 (CCL):\n   분리된 빈 땅 블록마다 번호표를 붙여 독립된 Formal Region 확정"
p.font.size = Pt(11); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(4)

p = tf_s.add_paragraph()
p.text = "📊 결과: 2010년 565개, 2011년 554개 기본 구역 생성"
p.font.size = Pt(12); p.font.bold = True; p.font.color.rgb = ORANGE_MAX; p.space_before = Pt(10)

add_card(slide4, Inches(6.4), Inches(1.8), Inches(6.133), Inches(4.9))
fig4_path = os.path.join(FIGURES_DIR, "fig4_road_network.png")
fig3_path = os.path.join(FIGURES_DIR, "fig3_map_segmentation.png")
if os.path.exists(fig4_path):
    slide4.shapes.add_picture(fig4_path, Inches(7.4), Inches(1.9), width=Inches(4.1))
if os.path.exists(fig3_path):
    slide4.shapes.add_picture(fig3_path, Inches(6.6), Inches(4.7), width=Inches(5.733))

add_footer(slide4, 4, 12)


# ==========================================
# SLIDE 5: Step 2-1. Topic Modeling Analogy
# ==========================================
slide5 = prs.slides.add_slide(blank_slide_layout)
set_slide_background(slide5, BG_LIGHT)
add_header(slide5, "Step 2. Topic Modeling (1)", "자연어 처리(NLP)와 도시 공간 동역학의 창의적 메타포", "통행 큐보이드를 구축하고 신문기사 분석 모델(Topic Model)의 비유 체계를 도시에 완벽히 대응")

add_card(slide5, Inches(0.8), Inches(1.8), Inches(5.8), Inches(4.9))
box_ana = slide5.shapes.add_textbox(Inches(1.1), Inches(2.0), Inches(5.2), Inches(4.5))
tf_a = box_ana.text_frame; tf_a.word_wrap = True

p = tf_a.paragraphs[0]
p.text = "📊 통행 정의 및 통행 큐보이드 (Transition Cuboid)"
p.font.size = Pt(14); p.font.bold = True; p.font.color.rgb = NAVY_DARK

p = tf_a.add_paragraph()
p.text = "• 통행: Tr = (출발지 r_O, 출발시각 t_L, 도착지 r_D, 도착시각 t_A)\n• 이동 패턴: M_L = (r_O, r_D, t_L), M_A = (r_O, r_D, t_A)\n• 3차원 큐보이드 C (R × R × T): 시간대는 평일/주말 2시간씩 총 24개 빈"
p.font.size = Pt(11); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(4)

p = tf_a.add_paragraph()
p.text = "💡 텍스트 토픽 모델 ↔ 도시 공간 대응 관계"
p.font.size = Pt(14); p.font.bold = True; p.font.color.rgb = ORANGE_MAX; p.space_before = Pt(14)

p = tf_a.add_paragraph()
p.text = "• 문서 (Document)  ↔  도시 기본 구역 (Formal Region)\n• 토픽 (Topic)     ↔  도시 기능 (Function: 교육, 상업, 주거 등)\n• 단어 (Word)      ↔  이동 패턴 (Mobility Pattern)\n• 어휘집 (Vocab)   ↔  통행 큐보이드 전체 이동 패턴 슬라이스\n• 메타데이터 (Meta) ↔  구역별 POI 밀도 특성 벡터 (v_1, ..., v_F, 1)"
p.font.size = Pt(11); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(6)

add_card(slide5, Inches(6.9), Inches(1.8), Inches(5.633), Inches(4.9))
fig6_path = os.path.join(FIGURES_DIR, "fig6_analogy.png")
if os.path.exists(fig6_path):
    slide5.shapes.add_picture(fig6_path, Inches(7.2), Inches(1.95), width=Inches(5.033))

box_f6_cap = slide5.shapes.add_textbox(Inches(7.1), Inches(5.9), Inches(5.2), Inches(0.7))
tf_f6 = box_f6_cap.text_frame; tf_f6.word_wrap = True
p = tf_f6.paragraphs[0]
p.text = "[Figure 6] 구역 r1을 하나의 '문서'로 구성:\n출발/도착 행렬의 빈도를 단어로, POI 구성을 메타데이터로 매핑"
p.font.size = Pt(10); p.font.color.rgb = TEXT_MUTED

add_footer(slide5, 5, 12)


# ==========================================
# SLIDE 6: Step 2-2. DMR Topic Model
# ==========================================
slide6 = prs.slides.add_slide(blank_slide_layout)
set_slide_background(slide6, BG_LIGHT)
add_header(slide6, "Step 2. Topic Modeling (2)", "DMR (Dirichlet Multinomial Regression) 생성 모델", "POI 메타데이터가 디리클레 사전분포를 조건부 결정하여, 복합 기능 확률 분포를 수학적으로 추론")

add_card(slide6, Inches(0.8), Inches(1.8), Inches(6.0), Inches(4.9))
box_dmr = slide6.shapes.add_textbox(Inches(1.1), Inches(2.0), Inches(5.4), Inches(4.5))
tf_d = box_dmr.text_frame; tf_d.word_wrap = True

p = tf_d.paragraphs[0]
p.text = "❓ 왜 기본 LDA가 아닌 DMR인가?"
p.font.size = Pt(14); p.font.bold = True; p.font.color.rgb = NAVY_DARK

p = tf_d.add_paragraph()
p.text = "• 기본 LDA는 단어(이동)만 볼 뿐 구역의 장소 속성(POI)을 통합하지 못함\n• DMR은 임의의 메타데이터 피처를 선형 결합하여 디리클레 파라미터로 직접 투영함"
p.font.size = Pt(11); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(4)

p = tf_d.add_paragraph()
p.text = "📐 DMR 생성 과정 (Generative Process)"
p.font.size = Pt(14); p.font.bold = True; p.font.color.rgb = BLUE_TECH; p.space_before = Pt(12)

p = tf_d.add_paragraph()
p.text = "1. 토픽 k마다: 회귀 계수 λ_k ~ N(0, σ²I), 단어 분포 β_k ~ Dir(η)\n2. 구역 r마다:\n   • 사전분포 모수 계산:  α_{r, k} = exp(x_r^T · λ_k)   ← POI 벡터 x_r 반영!\n   • 토픽 확률 분포 추출:  θ_r ~ Dir(α_r)\n   • 구역 r의 n번째 이동 패턴마다: z_{r,n} ~ Mult(θ_r), m_{r,n} ~ Mult(β_{z_{r,n}})"
p.font.size = Pt(10.5); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(4)

p = tf_d.add_paragraph()
p.text = "✨ 핵심 산출물: 잠재 기능 분포 벡터 θ_r = (θ_{r,1}, ..., θ_{r,K})\n→ '한 지역이 단일 기능이 아닌 [주거 60% + 상업 40%]의 복합 기능을 가진다'는 현실을 완벽히 모델링!"
p.font.size = Pt(11); p.font.bold = True; p.font.color.rgb = ORANGE_MAX; p.space_before = Pt(10)

add_card(slide6, Inches(7.1), Inches(1.8), Inches(5.433), Inches(4.9))
fig7_path = os.path.join(FIGURES_DIR, "fig7_dmr_model.png")
if os.path.exists(fig7_path):
    slide6.shapes.add_picture(fig7_path, Inches(7.4), Inches(2.2), width=Inches(4.833))

box_f7_cap = slide6.shapes.add_textbox(Inches(7.3), Inches(4.6), Inches(5.0), Inches(1.8))
tf_f7 = box_f7_cap.text_frame; tf_f7.word_wrap = True
p = tf_f7.paragraphs[0]
p.text = "[Figure 7] DMR 기반 그래피컬 모델:\nPOI 특성 벡터 x_r가 잠재 토픽 사전분포 α_r를 결정하고, 관측된 이동 패턴 m_{r,n}의 우도(Likelihood)를 통해 Gibbs Sampling으로 파라미터를 추론함"
p.font.size = Pt(11); p.font.color.rgb = TEXT_MUTED

add_footer(slide6, 6, 12)


# ==========================================
# SLIDE 7: Step 3. Territory Identification
# ==========================================
slide7 = prs.slides.add_slide(blank_slide_layout)
set_slide_background(slide7, BG_LIGHT)
add_header(slide7, "Step 3. Territory Identification", "기능 지역 군집화 및 공간적 발현 강도(KDE) 추정", "유사 기능 구역들을 K-Means로 묶고, 가우시안 커널 밀도 추정을 통해 핵심 상권/코어 도출")

add_card(slide7, Inches(0.8), Inches(1.8), Inches(6.0), Inches(4.9))
box_t = slide7.shapes.add_textbox(Inches(1.1), Inches(2.0), Inches(5.4), Inches(4.5))
tf_t = box_t.text_frame; tf_t.word_wrap = True

p = tf_t.paragraphs[0]
p.text = "1️⃣ Region Aggregation (K-Means 군집화)"
p.font.size = Pt(13); p.font.bold = True; p.font.color.rgb = NAVY_DARK

p = tf_t.add_paragraph()
p.text = "• 각 구역의 K차원 기능 분포 벡터 θ_r에 K-Means 적용\n• 실루엣(Silhouette) 점수 기반 5-Fold 교차검증 → 최적 군집 수 k=9 확정"
p.font.size = Pt(11); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(3)

p = tf_t.add_paragraph()
p.text = "2️⃣ Functionality Intensity Estimation (KDE 강도 추정)"
p.font.size = Pt(13); p.font.bold = True; p.font.color.rgb = BLUE_TECH; p.space_before = Pt(10)

p = tf_t.add_paragraph()
p.text = "• 기능은 구역 내에 균일하지 않으며, 핵심 상권은 여러 구역에 걸침\n• 실제 택시 승하차 좌표에 가우시안 커널 밀도 추정(KDE) 적용:\n  λ(s) = Σ (1/nr²) K(d_{i,s} / r)\n• 최적 대역폭 r은 MISE 기준으로 결정하여 기능별 핫스팟/핵심 코어 시각화"
p.font.size = Pt(10.5); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(3)

p = tf_t.add_paragraph()
p.text = "3️⃣ Region Annotation (시맨틱 명명)"
p.font.size = Pt(13); p.font.bold = True; p.font.color.rgb = EMERALD_ACC; p.space_before = Pt(10)

p = tf_t.add_paragraph()
p.text = "• 4대 지표 종합: POI 내부/외부 랭킹, 주말/평일 통행 시계열,\n  KDE 핵심부 대표 POI, 기지 영역(자금성, 대학 등 Ground Truth)"
p.font.size = Pt(11); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(3)

add_card(slide7, Inches(7.1), Inches(1.8), Inches(5.433), Inches(4.9))
fig13_path = os.path.join(FIGURES_DIR, "fig13_intensity.png")
if os.path.exists(fig13_path):
    slide7.shapes.add_picture(fig13_path, Inches(7.4), Inches(2.1), width=Inches(4.833))

box_f13_cap = slide7.shapes.add_textbox(Inches(7.3), Inches(4.9), Inches(5.0), Inches(1.5))
tf_f13 = box_f13_cap.text_frame; tf_f13.word_wrap = True
p = tf_f13.paragraphs[0]
p.text = "[Figure 13] KDE 기반 기능 강도 추정 결과:\n(a) c1: 베이징 신 CBD 중심의 상업/비즈니스 코어\n(b) c4: 자금성 및 천단 중심의 역사 유적 코어"
p.font.size = Pt(11); p.font.color.rgb = TEXT_MUTED

add_footer(slide7, 7, 12)


# ==========================================
# SLIDE 8: Evaluation 1. Functional Regions
# ==========================================
slide8 = prs.slides.add_slide(blank_slide_layout)
set_slide_background(slide8, BG_LIGHT)
add_header(slide8, "3. Evaluation & Results (1)", "9대 도시 기능 지역 발굴 및 베이스라인 비교", "TF-IDF(POI 단독) 및 LDA(이동 단독) 대비 정적-동적 데이터를 결합한 DRoF의 압도적 정밀성")

fig9_path = os.path.join(FIGURES_DIR, "fig9_comparison.png")
if os.path.exists(fig9_path):
    add_card(slide8, Inches(0.8), Inches(1.75), Inches(11.733), Inches(2.7))
    slide8.shapes.add_picture(fig9_path, Inches(1.0), Inches(1.85), width=Inches(11.333))

add_card(slide8, Inches(0.8), Inches(4.6), Inches(3.7), Inches(2.2))
b1 = slide8.shapes.add_textbox(Inches(0.95), Inches(4.7), Inches(3.4), Inches(2.0))
tf_b1 = b1.text_frame; tf_b1.word_wrap = True
p = tf_b1.paragraphs[0]
p.text = "❌ (a) TF-IDF (POI만 사용)"
p.font.size = Pt(12); p.font.bold = True; p.font.color.rgb = RGBColor(220, 38, 38)
p = tf_b1.add_paragraph()
p.text = "• 성능 최악 (7개 군집)\n• 대학교(A)와 고등학교(D)를 미구분\n• 자금성(F)과 서단 상업지구(E)를 동일 군집으로 오분류\n• 왕징 주거지역을 수많은 소구역으로 파편화"
p.font.size = Pt(10); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(4)

add_card(slide8, Inches(4.8), Inches(4.6), Inches(3.7), Inches(2.2))
b2 = slide8.shapes.add_textbox(Inches(4.95), Inches(4.7), Inches(3.4), Inches(2.0))
tf_b2 = b2.text_frame; tf_b2.word_wrap = True
p = tf_b2.paragraphs[0]
p.text = "⚠️ (b) LDA (이동 데이터만 사용)"
p.font.size = Pt(12); p.font.bold = True; p.font.color.rgb = RGBColor(217, 119, 6)
p = tf_b2.add_paragraph()
p.text = "• 이동 패턴은 보나 장소 의미 상실 (9개 군집)\n• 왕징 상업지구(F)와 자금성 유적지를 동일 군집으로 묶음\n• 칭화대(E)와 중국농업대(B)를 같은 교육 지구로 묶지 못함"
p.font.size = Pt(10); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(4)

add_card(slide8, Inches(8.8), Inches(4.6), Inches(3.733), Inches(2.2), bg_color=CARD_LIGHT_BLUE, border_color=BLUE_TECH)
b3 = slide8.shapes.add_textbox(Inches(8.95), Inches(4.7), Inches(3.4), Inches(2.0))
tf_b3 = b3.text_frame; tf_b3.word_wrap = True
p = tf_b3.paragraphs[0]
p.text = "✅ (c) DRoF (제안 모델)"
p.font.size = Pt(12); p.font.bold = True; p.font.color.rgb = BLUE_TECH
p = tf_b3.add_paragraph()
p.text = "• 정적 POI + 동적 이동 완벽 융합 (9대 기능)\n• c0: 외교/대사관, c2: 교육/연구(중관촌)\n• c6: 성숙 주거, c8: 신흥 주거\n• c5: 발달 상업/엔터, c1: 신CBD 상업\n• c4: 역사 문화 유적(자금성 등)"
p.font.size = Pt(10); p.font.color.rgb = NAVY_DARK; p.space_before = Pt(4)

add_footer(slide8, 8, 12)


# ==========================================
# SLIDE 9: Evaluation 2. Mobility Dynamics
# ==========================================
slide9 = prs.slides.add_slide(blank_slide_layout)
set_slide_background(slide9, BG_LIGHT)
add_header(slide9, "3. Evaluation & Results (2)", "시계열 이동 동역학 및 기능별 유출입 검증", "주거지(아침 출근/저녁 퇴근) 및 상업지(평일 야간 vs 주말 오전)의 뚜렷한 통행 비대칭성 입증")

add_card(slide9, Inches(0.8), Inches(1.8), Inches(6.8), Inches(4.9))
fig10_path = os.path.join(FIGURES_DIR, "fig10_12_transitions.png")
if os.path.exists(fig10_path):
    slide9.shapes.add_picture(fig10_path, Inches(1.0), Inches(1.95), width=Inches(6.4))

box_f10_cap = slide9.shapes.add_textbox(Inches(1.0), Inches(5.6), Inches(6.4), Inches(0.9))
tf_f10 = box_f10_cap.text_frame; tf_f10.word_wrap = True
p = tf_f10.paragraphs[0]
p.text = "[Figure 10 & 12] 시간대별 통행 전이 매트릭스 히트맵:\n(좌) c6 vs c8 주거지 출퇴근 통행 비교 | (우) c5 상업지 평일 vs 주말 유입 시간대 역전"
p.font.size = Pt(10); p.font.color.rgb = TEXT_MUTED

add_card(slide9, Inches(7.9), Inches(1.8), Inches(4.633), Inches(4.9))
box_dyn = slide9.shapes.add_textbox(Inches(8.15), Inches(2.0), Inches(4.1), Inches(4.5))
tf_dyn = box_dyn.text_frame; tf_dyn.word_wrap = True

p = tf_dyn.paragraphs[0]
p.text = "🏠 성숙 주거(c6) vs 신흥 주거(c8)"
p.font.size = Pt(13); p.font.bold = True; p.font.color.rgb = NAVY_DARK

p = tf_dyn.add_paragraph()
p.text = "• 전형적 통행 곡선 일치:\n  - 아침 8~9시: 대규모 유출 (출근 통행)\n  - 저녁 17~18시: 대규모 유입 (귀가 통행)\n• 차이점: c6(성숙 주거)의 절대 통행량이 c8(신흥) 대비 훨씬 큼 (인구 밀도 반영)"
p.font.size = Pt(10.5); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(4)

p = tf_dyn.add_paragraph()
p.text = "🛍️ 발달 상업/엔터테인먼트(c5)"
p.font.size = Pt(13); p.font.bold = True; p.font.color.rgb = ORANGE_MAX; p.space_before = Pt(14)

p = tf_dyn.add_paragraph()
p.text = "• 주말과 평일의 유입 시점 극적 대비:\n  - 평일: 저녁 19~21시 이후 퇴근 후 유흥 유입 집중\n  - 주말: 오전 9~11시부터 주거지역(c6)에서 대규모 유입 시작\n• 단순 시간대 통계가 아닌 '출발지(Origin)'가 주거지임을 입증"
p.font.size = Pt(10.5); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(4)

add_footer(slide9, 9, 12)


# ==========================================
# SLIDE 10: Evaluation 3. City Evolution & Planning
# ==========================================
slide10 = prs.slides.add_slide(blank_slide_layout)
set_slide_background(slide10, BG_LIGHT)
add_header(slide10, "3. Evaluation & Results (3)", "연도별 도시 진화 탐지 및 법정 도시계획 사후 교정", "2010 vs 2011년 실제 도시 개발(철거/신축) 동향 포착 및 토지이용계획과의 오차 검증")

add_card(slide10, Inches(0.8), Inches(1.8), Inches(5.6), Inches(4.9))
fig15_path = os.path.join(FIGURES_DIR, "fig15_evolving.png")
if os.path.exists(fig15_path):
    slide10.shapes.add_picture(fig15_path, Inches(1.1), Inches(1.95), width=Inches(5.0))

box_e = slide10.shapes.add_textbox(Inches(1.1), Inches(4.6), Inches(5.0), Inches(1.9))
tf_e = box_e.text_frame; tf_e.word_wrap = True
p = tf_e.paragraphs[0]
p.text = "🏙️ 2010 vs 2011 연도별 도시 진화 포착"
p.font.size = Pt(13); p.font.bold = True; p.font.color.rgb = BLUE_TECH
p = tf_e.add_paragraph()
p.text = "• 첸먼(Qianmen) 거리: 2009년 대보수 후 2010년 공원 구역에서 발달 상업구역으로 전환\n• 차오양 신CBD 인근: 공사 구역에서 개발 상업구역으로 진화\n• C 구역 미스터리: 개발 상업구역에서 2011년 공사 구역(c7)으로 역전! → 2015년 완공될 베이징 최고층 빌딩 '차이나 준' 신축을 위한 2011년 부지 철거 사실 완벽 검증!"
p.font.size = Pt(9.5); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(3)

add_card(slide10, Inches(6.8), Inches(1.8), Inches(5.733), Inches(4.9))
fig16_path = os.path.join(FIGURES_DIR, "fig16_planning.png")
if os.path.exists(fig16_path):
    slide10.shapes.add_picture(fig16_path, Inches(7.1), Inches(1.95), width=Inches(5.133))

box_p = slide10.shapes.add_textbox(Inches(7.1), Inches(4.6), Inches(5.133), Inches(1.9))
tf_p = box_p.text_frame; tf_p.word_wrap = True
p = tf_p.paragraphs[0]
p.text = "📐 법정 토지이용계획(2002-2010) 사후 교정"
p.font.size = Pt(13); p.font.bold = True; p.font.color.rgb = EMERALD_ACC
p = tf_p.add_paragraph()
p.text = "• 정부 토지이용계획과 실제 DRoF 2011 결과 비교\n• 정부 계획상 신흥 주거지역으로 지정된 구역 내에서 상업 인프라(A, B, C 구역)가 급속도로 자생적 발전한 현실을 포착\n• 정책 입안자에게 도시계획 보정(Calibration) 및 인프라 추가 투입의 정량적 근거 제공"
p.font.size = Pt(9.5); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(3)

add_footer(slide10, 10, 12)


# ==========================================
# SLIDE 11: Takeaways for MAXIMUS (전면 개편)
# ==========================================
slide11 = prs.slides.add_slide(blank_slide_layout)
set_slide_background(slide11, BG_LIGHT)
add_header(slide11, "4. Takeaways for MAXIMUS", "팀 막시무스 (MAX-DCR 프로젝트)와의 핵심 접목점", "동대문구 50분 생활권 목적별 상권 추천 시스템 구축을 위한 3대 방법론적 솔루션")

card_w = Inches(3.7)
card_h = Inches(4.9)

# Card 1: POI + Mobility = 6 목적 라벨링
add_card(slide11, Inches(0.8), Inches(1.8), card_w, card_h)
c1_box = slide11.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(3.3), Inches(4.5))
tf_c1 = c1_box.text_frame; tf_c1.word_wrap = True
p = tf_c1.paragraphs[0]
p.text = "1️⃣ 식사·카페·공부 등 6대 목적\n     POI-이동 결합 잠재 프로파일"
p.font.size = Pt(13.5); p.font.bold = True; p.font.color.rgb = BLUE_TECH

p = tf_c1.add_paragraph()
p.text = "• 막시무스 팀의 당면 과제:\n  - B078(이동)과 B079(카드소비)에 개인 식별키가 없어 행 단위 직접 결합 불가\n  - 식사·카페·공부·여가·쇼핑·문화 6개 목적 라벨 정의 필요\n\n• DRoF 논문의 솔루션:\n  - 행정동 단위 집계 후 'POI(장소 메타) + B078(목적별 이동 단어)'를 DMR 토픽 모델로 융합\n  - 각 행정동의 6대 목적별 적합도를 잠재 확률 분포(θ_r)로 수학적으로 엄밀하게 도출 가능!"
p.font.size = Pt(10.5); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(8)

# Card 2: 통과형 vs 목적소비형 괴리 분리
add_card(slide11, Inches(4.8), Inches(1.8), card_w, card_h)
c2_box = slide11.shapes.add_textbox(Inches(5.0), Inches(2.0), Inches(3.3), Inches(4.5))
tf_c2 = c2_box.text_frame; tf_c2.word_wrap = True
p = tf_c2.paragraphs[0]
p.text = "2️⃣ 유입 ≠ 소비 괴리 해결:\n     통과형 vs 목적소비형 분리"
p.font.size = Pt(13.5); p.font.bold = True; p.font.color.rgb = ORANGE_MAX

p = tf_c2.add_paragraph()
p.text = "• 막시무스 팀의 당면 과제:\n  - 유동인구가 많아도 환승/통과객인지 실제 목적소비객인지 분리해야 함\n  - 회기동·가락1동 사례처럼 기대매출 대비 잔차 분석 필요\n\n• DRoF 논문의 솔루션:\n  - 도착(C_A)과 출발(C_L)의 시계열 비대칭성 분석\n  - 단순 통과 통행과 실제 체류를 가르는 KDE 기능 발현 강도(Intensity) 측정\n  - '체류 시간 & 출발지 특성'을 고려하여 환승 거점과 목적 상권을 정밀 분리!"
p.font.size = Pt(10.5); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(8)

# Card 3: Hidden Score & X1 Ranker
add_card(slide11, Inches(8.8), Inches(1.8), Inches(3.733), card_h)
c3_box = slide11.shapes.add_textbox(Inches(9.0), Inches(2.0), Inches(3.3), Inches(4.5))
tf_c3 = c3_box.text_frame; tf_c3.word_wrap = True
p = tf_c3.paragraphs[0]
p.text = "3️⃣ 숨은 상권(Hidden Score) &\n     X1 설명가능 랭커 고도화"
p.font.size = Pt(13.5); p.font.bold = True; p.font.color.rgb = EMERALD_ACC

p = tf_c3.add_paragraph()
p.text = "• 막시무스 팀의 당면 과제:\n  - '사람만 많은 핫플' 반복 추천 지양\n  - 접근성 대비 방문/소비가 기대 이상인 '숨은 상권' 발굴 및 SHAP 설명\n\n• DRoF 논문의 솔루션:\n  - 규모 편향을 통제한 사전분포(α_r) 대비 이동 우도 결합 메커니즘\n  - 절대 규모는 작아도 특정 기능 집중도가 높은 지역(c8 신흥주거, c2 교육연구 등) 분리 원리 차용\n  - X1 랭커의 Hidden Score 피처로 직결!"
p.font.size = Pt(10.5); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(8)

add_footer(slide11, 11, 12)


# ==========================================
# SLIDE 12: Conclusion & Q&A (Dark Theme)
# ==========================================
slide12 = prs.slides.add_slide(blank_slide_layout)
set_slide_background(slide12, NAVY_DARK)

box_fin = slide12.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.733), Inches(4.5))
tf_fin = box_fin.text_frame; tf_fin.word_wrap = True

p = tf_fin.paragraphs[0]
p.text = "THANK YOU"
p.font.size = Pt(36); p.font.bold = True; p.font.color.rgb = ORANGE_MAX

p = tf_fin.add_paragraph()
p.text = "Discovering Regions of Different Functions in a City Using Human Mobility and POIs"
p.font.size = Pt(18); p.font.bold = True; p.font.color.rgb = TEXT_WHITE; p.space_before = Pt(10)

p = tf_fin.add_paragraph()
p.text = "✨ 팀 막시무스 (MAXIMUS) 핵심 총평:\n1. B078(목적별 이동)과 POI의 이종 데이터 결합 한계를 극복할 수학적 토픽 모델(DMR) 해법 제시\n2. '유입 ≠ 소비' 문제를 해결할 시계열 통행 비대칭성 및 KDE 기능 발현 강도 분석 기법 수혈\n3. 단순 인기 순위가 아닌 '동대문구 출발 50분 생활권 숨은 목적 상권(Hidden Score)' 발굴을 위한 최적의 벤치마크"
p.font.size = Pt(12.5); p.font.color.rgb = RGBColor(203, 213, 225); p.space_before = Pt(16)

p = tf_fin.add_paragraph()
p.text = "질문과 토론을 환영합니다. (Q&A)"
p.font.size = Pt(16); p.font.bold = True; p.font.color.rgb = BLUE_TECH; p.space_before = Pt(20)

add_footer(slide12, 12, 12, dark_mode=True)

# 3. PPTX 파일 저장
output_pptx_path = r"c:\Users\User\Desktop\NEXUS\정기세션\outputs\DRoF_논문리뷰_발표자료.pptx"
prs.save(output_pptx_path)
print(f"Presentation updated successfully at: {output_pptx_path}")
