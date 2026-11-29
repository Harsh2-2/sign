"""Modern OpenCV HUD rendering helpers for the ASL Gesture Sentence Builder."""

import cv2
import numpy as np

# Dark slate theme palette (BGR format for OpenCV)
BG_COLOR = (23, 17, 13)          # #0D1117
CARD_BG = (34, 27, 22)           # #161B22
CARD_ALT_BG = (45, 36, 30)       # #1E242D
BORDER_COLOR = (59, 46, 38)      # #262E3B
TRACK_BG = (45, 38, 33)          # #21262D

TEXT_PRIMARY = (252, 246, 240)   # #F0F6FC
TEXT_SECONDARY = (158, 148, 139) # #8B949E
TEXT_MUTED = (118, 110, 102)     # #666E76

ACCENT_SKY = (248, 189, 56)      # #38BDF8
ACCENT_GREEN = (94, 197, 34)     # #22C55E
ACCENT_AMBER = (11, 158, 245)    # #F59E0B
ACCENT_CORAL = (68, 68, 239)     # #EF4444
ACCENT_INDIGO = (241, 102, 99)   # #6366F1

# Standard 21-point MediaPipe hand skeleton connections
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky & palm
)
FINGERTIP_IDS = {4, 8, 12, 16, 20}

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _draw_rounded_rect_mask(shape, pt1, pt2, radius):
    """Return a binary mask for a rounded rectangle."""
    mask = np.zeros(shape[:2], dtype=np.uint8)
    x1, y1 = pt1
    x2, y2 = pt2
    radius = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))

    if radius == 0:
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
        return mask

    cv2.rectangle(mask, (x1 + radius, y1), (x2 - radius, y2), 255, -1)
    cv2.rectangle(mask, (x1, y1 + radius), (x2, y2 - radius), 255, -1)
    for cx, cy in (
        (x1 + radius, y1 + radius),
        (x2 - radius, y1 + radius),
        (x1 + radius, y2 - radius),
        (x2 - radius, y2 - radius),
    ):
        cv2.circle(mask, (cx, cy), radius, 255, -1)
    return mask


def draw_rounded_rect(img, pt1, pt2, color, radius=10, thickness=-1, alpha=1.0):
    """Draw a filled or stroked rounded rectangle with optional alpha blending."""
    h, w = img.shape[:2]
    x1 = max(0, min(w - 1, int(pt1[0])))
    y1 = max(0, min(h - 1, int(pt1[1])))
    x2 = max(0, min(w - 1, int(pt2[0])))
    y2 = max(0, min(h - 1, int(pt2[1])))
    if x2 <= x1 or y2 <= y1:
        return

    radius = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))

    if thickness < 0:
        if alpha >= 1.0:
            if radius == 0:
                cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
            else:
                cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, -1)
                cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, -1)
                for cx, cy in (
                    (x1 + radius, y1 + radius),
                    (x2 - radius, y1 + radius),
                    (x1 + radius, y2 - radius),
                    (x2 - radius, y2 - radius),
                ):
                    cv2.circle(img, (cx, cy), radius, color, -1, cv2.LINE_AA)
        else:
            roi = img[y1:y2 + 1, x1:x2 + 1]
            if roi.size == 0:
                return
            overlay = roi.copy()
            draw_rounded_rect(overlay, (0, 0), (x2 - x1, y2 - y1), color, radius, -1, 1.0)
            mask = _draw_rounded_rect_mask(roi.shape, (0, 0), (x2 - x1, y2 - y1), radius) > 0
            blended = cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0)
            roi[mask] = blended[mask]
    else:
        if radius == 0:
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
            return
        cv2.line(img, (x1 + radius, y1), (x2 - radius, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + radius, y2), (x2 - radius, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + radius), (x1, y2 - radius), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + radius), (x2, y2 - radius), color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness, cv2.LINE_AA)


def draw_card(img, x, y, w, h, bg=CARD_BG, border=BORDER_COLOR, radius=12):
    """Draw a rounded card surface with a 1px border."""
    draw_rounded_rect(img, (x, y), (x + w, y + h), bg, radius=radius, thickness=-1)
    draw_rounded_rect(img, (x, y), (x + w, y + h), border, radius=radius, thickness=1)


def confidence_color(conf):
    """Map a [0, 1] confidence value to a status accent color."""
    if conf >= 0.75:
        return ACCENT_GREEN
    if conf >= 0.45:
        return ACCENT_AMBER
    return ACCENT_CORAL


def format_sign_label(sign):
    """Format raw model class labels for clean UI display."""
    if not sign or sign == "nothing":
        return "--"
    if sign == "space":
        return "SPACE"
    if sign == "del":
        return "DEL"
    return sign


def fit_text_left(text, max_width, scale, thickness):
    """Trim leading characters with an ellipsis when text exceeds max_width."""
    if not text:
        return ""
    (tw, _), _ = cv2.getTextSize(text, FONT, scale, thickness)
    if tw <= max_width:
        return text
    trimmed = text
    while len(trimmed) > 1:
        trimmed = trimmed[1:]
        candidate = "..." + trimmed
        (cw, _), _ = cv2.getTextSize(candidate, FONT, scale, thickness)
        if cw <= max_width:
            return candidate
    return "..."


def draw_hand_overlay(cam_view, hand, scale_x, scale_y, detected_sign, confidence, is_holding):
    """Draw hand skeleton, corner-bracket bbox, and confidence pill on the camera frame."""
    h, w = cam_view.shape[:2]
    lm_list = hand["lmList"]
    scaled_pts = [(int(lm[0] * scale_x), int(lm[1] * scale_y)) for lm in lm_list]

    # Hand skeleton connections
    for a, b in HAND_CONNECTIONS:
        if a < len(scaled_pts) and b < len(scaled_pts):
            cv2.line(cam_view, scaled_pts[a], scaled_pts[b], (235, 220, 180), 2, cv2.LINE_AA)

    # Landmark joints
    for idx, (px, py) in enumerate(scaled_pts):
        if idx in FINGERTIP_IDS:
            cv2.circle(cam_view, (px, py), 5, ACCENT_SKY, -1, cv2.LINE_AA)
            cv2.circle(cam_view, (px, py), 5, TEXT_PRIMARY, 1, cv2.LINE_AA)
        else:
            cv2.circle(cam_view, (px, py), 3, TEXT_PRIMARY, -1, cv2.LINE_AA)

    # Corner-bracket bounding box
    bx, by, bw, bh = hand["bbox"]
    pad = 16
    x1 = max(4, int(bx * scale_x) - pad)
    y1 = max(4, int(by * scale_y) - pad)
    x2 = min(w - 5, int((bx + bw) * scale_x) + pad)
    y2 = min(h - 5, int((by + bh) * scale_y) + pad)

    box_color = ACCENT_GREEN if is_holding else ACCENT_SKY
    corner = max(12, min(24, (x2 - x1) // 5, (y2 - y1) // 5))
    for cx, cy, dx, dy in (
        (x1, y1, 1, 1),
        (x2, y1, -1, 1),
        (x1, y2, 1, -1),
        (x2, y2, -1, -1),
    ):
        cv2.line(cam_view, (cx, cy), (cx + dx * corner, cy), box_color, 2, cv2.LINE_AA)
        cv2.line(cam_view, (cx, cy), (cx, cy + dy * corner), box_color, 2, cv2.LINE_AA)

    # Floating confidence score overlay above the hand box
    if detected_sign and detected_sign != "nothing":
        label = format_sign_label(detected_sign)
        conf_pct = f"{confidence * 100:.0f}%"
        pill_text = f"{label}   {conf_pct}"
        (tw, th), _ = cv2.getTextSize(pill_text, FONT, 0.58, 2)
        pill_w = tw + 24
        pill_h = th + 18

        px1 = max(8, min(w - pill_w - 8, x1))
        py1 = y1 - pill_h - 8
        if py1 < 44:  # Avoid colliding with top-left camera status pill
            py1 = min(h - pill_h - 8, y2 + 8)
        px2 = px1 + pill_w
        py2 = py1 + pill_h

        conf_col = confidence_color(confidence)
        draw_rounded_rect(cam_view, (px1, py1), (px2, py2), BG_COLOR, radius=8, thickness=-1, alpha=0.82)
        draw_rounded_rect(cam_view, (px1, py1), (px2, py2), conf_col, radius=8, thickness=1)

        # Mini vertical confidence indicator inside pill
        cv2.putText(cam_view, label, (px1 + 11, py2 - 9), FONT, 0.56, TEXT_PRIMARY, 1, cv2.LINE_AA)
        (lw, _), _ = cv2.getTextSize(label, FONT, 0.56, 1)
        cv2.putText(cam_view, conf_pct, (px1 + 11 + lw + 12, py2 - 9), FONT, 0.54, conf_col, 1, cv2.LINE_AA)


def render_ui(
    raw_frame,
    hand,
    detected_sign,
    confidence,
    top_predictions,
    hold_progress,
    elapsed_time,
    hold_threshold,
    current_word,
    full_sentence,
    just_committed=False,
    fps=0.0,
):
    """Compose the full modern ASL camera + HUD window frame."""
    orig_h, orig_w = raw_frame.shape[:2]
    cam_h = 450
    cam_w = int(round(orig_w * cam_h / max(orig_h, 1)))
    scale_x = cam_w / max(orig_w, 1)
    scale_y = cam_h / max(orig_h, 1)

    pad = 16
    gap = 14
    header_h = 44
    sidebar_w = 296
    transcript_h = 98
    footer_h = 22

    total_w = pad + cam_w + gap + sidebar_w + pad
    total_h = pad + header_h + gap + cam_h + gap + transcript_h + 8 + footer_h + pad

    canvas = np.full((total_h, total_w, 3), BG_COLOR, dtype=np.uint8)

    # --- 1. Header Bar ---
    hy = pad
    title_text = "ASL Sign-to-Speech"
    (title_w, _), _ = cv2.getTextSize(title_text, FONT, 0.72, 2)
    cv2.putText(canvas, title_text, (pad + 2, hy + 27), FONT, 0.72, TEXT_PRIMARY, 2, cv2.LINE_AA)
    cv2.putText(canvas, "Real-time hand sign recognition", (pad + 2 + title_w + 18, hy + 26), FONT, 0.43, TEXT_MUTED, 1, cv2.LINE_AA)

    # Right header status pills
    status_text = "HAND TRACKED" if hand is not None else "WAITING FOR HAND"
    status_col = ACCENT_GREEN if hand is not None else TEXT_SECONDARY
    (stw, _), _ = cv2.getTextSize(status_text, FONT, 0.42, 1)
    pill_w = stw + 32
    pill_x = total_w - pad - pill_w
    draw_rounded_rect(canvas, (pill_x, hy + 6), (pill_x + pill_w, hy + 34), CARD_BG, radius=14, thickness=-1)
    draw_rounded_rect(canvas, (pill_x, hy + 6), (pill_x + pill_w, hy + 34), BORDER_COLOR, radius=14, thickness=1)
    cv2.circle(canvas, (pill_x + 14, hy + 20), 4, status_col, -1, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (pill_x + 24, hy + 24), FONT, 0.42, status_col, 1, cv2.LINE_AA)

    if fps > 0:
        fps_text = f"{fps:.0f} FPS"
        (ftw, _), _ = cv2.getTextSize(fps_text, FONT, 0.42, 1)
        fp_w = ftw + 22
        fp_x = pill_x - 10 - fp_w
        draw_rounded_rect(canvas, (fp_x, hy + 6), (fp_x + fp_w, hy + 34), CARD_BG, radius=14, thickness=-1)
        draw_rounded_rect(canvas, (fp_x, hy + 6), (fp_x + fp_w, hy + 34), BORDER_COLOR, radius=14, thickness=1)
        cv2.putText(canvas, fps_text, (fp_x + 11, hy + 24), FONT, 0.42, TEXT_SECONDARY, 1, cv2.LINE_AA)

    # --- 2. Camera Viewport ---
    cam_x = pad
    cam_y = hy + header_h + gap
    cam_view = cv2.resize(raw_frame, (cam_w, cam_h), interpolation=cv2.INTER_LINEAR)

    is_holding = hand is not None and detected_sign != "nothing" and hold_progress > 0.0
    if hand is not None:
        draw_hand_overlay(cam_view, hand, scale_x, scale_y, detected_sign, confidence, is_holding)

    # Top-left translucent LIVE badge inside camera viewport
    draw_rounded_rect(cam_view, (12, 12), (92, 38), BG_COLOR, radius=12, thickness=-1, alpha=0.72)
    cv2.circle(cam_view, (26, 25), 4, ACCENT_CORAL, -1, cv2.LINE_AA)
    cv2.putText(cam_view, "LIVE", (37, 29), FONT, 0.44, TEXT_PRIMARY, 1, cv2.LINE_AA)

    # Paste camera viewport onto canvas and draw clean frame border
    canvas[cam_y:cam_y + cam_h, cam_x:cam_x + cam_w] = cam_view
    draw_rounded_rect(canvas, (cam_x, cam_y), (cam_x + cam_w, cam_y + cam_h), BORDER_COLOR, radius=4, thickness=2)

    # --- 3. Right Sidebar HUD ---
    sx = cam_x + cam_w + gap
    sy = cam_y

    # 3A. Predicted Sign & Confidence Card
    pred_h = 148
    draw_card(canvas, sx, sy, sidebar_w, pred_h)
    cv2.putText(canvas, "PREDICTED SIGN", (sx + 16, sy + 24), FONT, 0.42, TEXT_SECONDARY, 1, cv2.LINE_AA)

    has_sign = hand is not None and detected_sign != "nothing"
    disp_label = format_sign_label(detected_sign) if has_sign else "--"
    conf_col = confidence_color(confidence) if has_sign else TEXT_MUTED

    # Sign badge box on left
    badge_x, badge_y, badge_w, badge_h = sx + 16, sy + 38, 108, 72
    draw_rounded_rect(canvas, (badge_x, badge_y), (badge_x + badge_w, badge_y + badge_h), CARD_ALT_BG, radius=10, thickness=-1)
    draw_rounded_rect(canvas, (badge_x, badge_y), (badge_x + badge_w, badge_y + badge_h), conf_col if has_sign else BORDER_COLOR, radius=10, thickness=1)

    sign_scale = 1.45 if len(disp_label) <= 2 else (0.72 if len(disp_label) <= 4 else 0.62)
    (lw, lh), _ = cv2.getTextSize(disp_label, FONT, sign_scale, 2)
    tx = badge_x + (badge_w - lw) // 2
    ty = badge_y + (badge_h + lh) // 2
    cv2.putText(canvas, disp_label, (tx, ty), FONT, sign_scale, TEXT_PRIMARY if has_sign else TEXT_MUTED, 2, cv2.LINE_AA)

    # Confidence readout on right
    conf_x = badge_x + badge_w + 18
    conf_str = f"{confidence * 100:.1f}%" if has_sign else "0.0%"
    cv2.putText(canvas, conf_str, (conf_x, sy + 72), FONT, 0.92, conf_col, 2, cv2.LINE_AA)
    cv2.putText(canvas, "Confidence", (conf_x, sy + 95), FONT, 0.43, TEXT_SECONDARY, 1, cv2.LINE_AA)

    # Confidence bar along bottom of card
    bar_x, bar_y, bar_w, bar_h = sx + 16, sy + 124, sidebar_w - 32, 8
    draw_rounded_rect(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), TRACK_BG, radius=4, thickness=-1)
    if has_sign and confidence > 0:
        fill_w = max(8, int(bar_w * min(confidence, 1.0)))
        draw_rounded_rect(canvas, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), conf_col, radius=4, thickness=-1)

    # 3B. Hold Progress Bar Card
    hold_y = sy + pred_h + 12
    hold_h = 104
    draw_card(canvas, sx, hold_y, sidebar_w, hold_h)
    cv2.putText(canvas, "HOLD PROGRESS", (sx + 16, hold_y + 24), FONT, 0.42, TEXT_SECONDARY, 1, cv2.LINE_AA)

    pct_text = f"{min(hold_progress, 1.0) * 100:.0f}%" if has_sign else "0%"
    (ptw, _), _ = cv2.getTextSize(pct_text, FONT, 0.50, 1)
    prog_col = ACCENT_GREEN if (just_committed or hold_progress >= 0.85) else ACCENT_SKY
    cv2.putText(canvas, pct_text, (sx + sidebar_w - 16 - ptw, hold_y + 25), FONT, 0.50, prog_col if has_sign else TEXT_MUTED, 1, cv2.LINE_AA)

    hbar_x, hbar_y, hbar_w, hbar_h = sx + 16, hold_y + 42, sidebar_w - 32, 16
    draw_rounded_rect(canvas, (hbar_x, hbar_y), (hbar_x + hbar_w, hbar_y + hbar_h), TRACK_BG, radius=8, thickness=-1)
    if has_sign and hold_progress > 0:
        hfill_w = max(14, int(hbar_w * min(hold_progress, 1.0)))
        draw_rounded_rect(canvas, (hbar_x, hbar_y), (hbar_x + hfill_w, hbar_y + hbar_h), prog_col, radius=8, thickness=-1)

    if just_committed:
        hold_hint = "Sign added!"
        hint_col = ACCENT_GREEN
    elif has_sign:
        hold_hint = f"Holding '{disp_label}' ({elapsed_time:.1f}s / {hold_threshold:.1f}s)"
        hint_col = TEXT_SECONDARY
    else:
        hold_hint = "Show a sign steady for 1.0s to add"
        hint_col = TEXT_MUTED
    cv2.putText(canvas, hold_hint, (sx + 16, hold_y + 84), FONT, 0.42, hint_col, 1, cv2.LINE_AA)

    # 3C. Top 3 Alternatives Card
    alt_y = hold_y + hold_h + 12
    alt_h = cam_h - (pred_h + 12 + hold_h + 12)
    draw_card(canvas, sx, alt_y, sidebar_w, alt_h)
    cv2.putText(canvas, "TOP 3 ALTERNATIVES", (sx + 16, alt_y + 24), FONT, 0.42, TEXT_SECONDARY, 1, cv2.LINE_AA)

    display_alts = top_predictions[:3] if (hand is not None and top_predictions) else [("--", 0.0), ("--", 0.0), ("--", 0.0)]
    while len(display_alts) < 3:
        display_alts.append(("--", 0.0))

    row_start_y = alt_y + 40
    row_step = 44
    rank_colors = (ACCENT_SKY, ACCENT_INDIGO, TEXT_SECONDARY)

    for idx, (alt_label, alt_prob) in enumerate(display_alts):
        ry = row_start_y + idx * row_step
        is_active = hand is not None and alt_label != "--"
        col = rank_colors[idx] if is_active else TEXT_MUTED
        nice_label = format_sign_label(alt_label) if alt_label != "--" else "--"

        # Rank pill
        draw_rounded_rect(canvas, (sx + 16, ry), (sx + 38, ry + 20), CARD_ALT_BG, radius=5, thickness=-1)
        cv2.putText(canvas, f"#{idx + 1}", (sx + 19, ry + 14), FONT, 0.38, col, 1, cv2.LINE_AA)

        # Label & Percentage
        cv2.putText(canvas, nice_label, (sx + 48, ry + 15), FONT, 0.48, TEXT_PRIMARY if is_active else TEXT_MUTED, 1, cv2.LINE_AA)
        pct_s = f"{alt_prob * 100:.1f}%" if is_active else "0.0%"
        (psw, _), _ = cv2.getTextSize(pct_s, FONT, 0.43, 1)
        cv2.putText(canvas, pct_s, (sx + sidebar_w - 16 - psw, ry + 15), FONT, 0.43, col, 1, cv2.LINE_AA)

        # Alternative probability bar
        abar_x, abar_y, abar_w, abar_h = sx + 16, ry + 26, sidebar_w - 32, 6
        draw_rounded_rect(canvas, (abar_x, abar_y), (abar_x + abar_w, abar_y + abar_h), TRACK_BG, radius=3, thickness=-1)
        if is_active and alt_prob > 0:
            afill_w = max(6, int(abar_w * min(alt_prob, 1.0)))
            draw_rounded_rect(canvas, (abar_x, abar_y), (abar_x + afill_w, abar_y + abar_h), col, radius=3, thickness=-1)

    # --- 4. Bottom Transcript Card ---
    tr_y = cam_y + cam_h + gap
    tr_w = total_w - 2 * pad
    draw_card(canvas, pad, tr_y, tr_w, transcript_h)

    # Active word row
    cv2.putText(canvas, "CURRENT WORD", (pad + 18, tr_y + 26), FONT, 0.42, TEXT_SECONDARY, 1, cv2.LINE_AA)
    word_disp = current_word if current_word else "Waiting for signs..."
    word_col = ACCENT_AMBER if current_word else TEXT_MUTED
    word_fit = fit_text_left(word_disp, tr_w - 180, 0.68, 2)
    cv2.putText(canvas, word_fit, (pad + 152, tr_y + 28), FONT, 0.68, word_col, 2 if current_word else 1, cv2.LINE_AA)

    # Subtle divider
    cv2.line(canvas, (pad + 18, tr_y + 46), (pad + tr_w - 18, tr_y + 46), BORDER_COLOR, 1)

    # Full sentence row
    cv2.putText(canvas, "SENTENCE", (pad + 18, tr_y + 76), FONT, 0.42, TEXT_SECONDARY, 1, cv2.LINE_AA)
    sent_clean = full_sentence.strip()
    sent_disp = sent_clean if sent_clean else "Hold 'space' to speak word and append here"
    sent_col = TEXT_PRIMARY if sent_clean else TEXT_MUTED
    sent_fit = fit_text_left(sent_disp, tr_w - 180, 0.62, 2)
    cv2.putText(canvas, sent_fit, (pad + 152, tr_y + 78), FONT, 0.62, sent_col, 2 if sent_clean else 1, cv2.LINE_AA)

    # --- 5. Footer Controls ---
    fy = tr_y + transcript_h + 22
    footer_text = "Gestures:  'space' Speak & Next Word   |   'del' Backspace   |   'nothing' Idle       Keys:  Q / Esc to Quit"
    cv2.putText(canvas, footer_text, (pad + 4, fy), FONT, 0.41, TEXT_MUTED, 1, cv2.LINE_AA)

    return canvas
