import os
import fitz  # PyMuPDF
from PIL import Image

pdf_path = r"C:\Users\User\Desktop\NEXUS\타팀\막시무스 논문리뷰.pdf"
out_dir = r"c:\Users\User\Desktop\NEXUS\정기세션\outputs\paper_figures"
os.makedirs(out_dir, exist_ok=True)

doc = fitz.open(pdf_path)
print(f"Total pages: {len(doc)}")

# We will render pages at high resolution (300 dpi -> zoom = 300/72 = 4.166) or extract images
# Rendering specific bounding boxes for figures gives crisp, publication-quality figures!
# Let's inspect page dimensions and define crops for key figures:
# Page rect is typically 612 x 792 (standard US Letter)

def crop_and_save(page_num, rect_points, filename):
    page = doc[page_num - 1]
    zoom = 3.0  # 3x resolution for high crispness
    mat = fitz.Matrix(zoom, zoom)
    rect = fitz.Rect(*rect_points)
    pix = page.get_pixmap(matrix=mat, clip=rect)
    save_path = os.path.join(out_dir, filename)
    pix.save(save_path)
    print(f"Saved: {filename} ({pix.width}x{pix.height})")
    return save_path

# Let's check page 1 (Figure 1: (a) functional regions, (b) intensity)
# Page 2 (Figure 2: Framework)
# Page 3 (Figure 3: Map Segmentation, Figure 4: Beijing road network)
# Page 4 (Figure 5: LDA, Figure 6: Analogy, Figure 7: DMR)
# Page 7 (Figure 9: Functional regions comparison (a) TF-IDF (b) LDA (c) DRoF)
# Page 8 (Figure 10: Transitions c6/c8, Figure 12: Transitions c5, Figure 13: Intensity, Figure 15: East area, Figure 16: Land use)

# Let's define bounding boxes by page inspection (in standard 612x792 pt coordinate system):
# Fig 1 on Page 1: bottom center
crop_and_save(1, (300, 480, 560, 680), "fig1_objectives.png")

# Fig 2 on Page 2: top right
crop_and_save(2, (320, 100, 560, 260), "fig2_framework.png")

# Fig 3 on Page 3: bottom
crop_and_save(3, (50, 600, 560, 750), "fig3_map_segmentation.png")

# Fig 4 on Page 3: top left
crop_and_save(3, (50, 90, 300, 310), "fig4_road_network.png")

# Fig 6 on Page 4: top right (Analogy)
crop_and_save(4, (320, 100, 560, 360), "fig6_analogy.png")

# Fig 7 on Page 4: middle right (DMR)
crop_and_save(4, (320, 365, 560, 470), "fig7_dmr_model.png")

# Fig 9 on Page 7: top (TF-IDF vs LDA vs DRoF)
crop_and_save(7, (50, 100, 560, 275), "fig9_comparison.png")

# Fig 10 & 12 on Page 8: Transitions
crop_and_save(8, (50, 90, 560, 265), "fig10_12_transitions.png")

# Fig 13 on Page 8: Functionality Intensity
crop_and_save(8, (50, 280, 300, 440), "fig13_intensity.png")

# Fig 15 & 16 on Page 8: Evolving & Land use planning
crop_and_save(8, (315, 540, 560, 670), "fig15_evolving.png")
crop_and_save(8, (315, 715, 560, 850), "fig16_planning.png")

print("All figures successfully cropped!")
