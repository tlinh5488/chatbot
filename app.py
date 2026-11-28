"""
HealthMeet Chatbot UI (Gradio)
Giao diện tương tác người dùng độc lập
"""

import os
import inspect
import gradio as gr
from PIL import Image, ImageDraw

# Import các tài nguyên từ core backend
from core import (
    respond, reset_chat, SPECIALTIES, ASSETS_DIR, BOT_NAME,
    get_current_flow_state
)

# ---- Avatar bot (PNG tròn xanh nhạt + dấu thập y tế) ----
def make_avatar(path):
    try:
        if os.path.exists(path):
            return path
        S_ = 512
        im = Image.new("RGBA", (S_, S_), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.ellipse((0, 0, S_ - 1, S_ - 1), fill="#e0f2fe")
        c, a, b = S_ // 2, 70, 190                     # tâm, nửa bề rộng nét, nửa chiều dài
        d.rounded_rectangle((c - a, c - b, c + a, c + b), 40, fill="#0284c7")
        d.rounded_rectangle((c - b, c - a, c + b, c + a), 40, fill="#0284c7")
        im.resize((128, 128), Image.LANCZOS).save(path)
        return path
    except Exception:
        return None

AVATAR = make_avatar(os.path.join(ASSETS_DIR, "healthmeet_avatar.png"))

# ---- Nội dung hội thoại ----
WELCOME = (
    f"Xin chào! Mình là **{BOT_NAME}** - trợ lý sức khỏe của bạn.\n\n"
    "Mình có thể giải đáp thông tin y tế, gợi ý chuyên khoa và giúp bạn **đặt / hủy lịch khám**.\n\n"
    "*Bạn hãy mô tả triệu chứng đang gặp phải hoặc chọn yêu cầu bên dưới nhé!*"
)
ERROR_MSG = ("Xin lỗi, hiện tại hệ thống tư vấn đang bận hoặc mất kết nối máy chủ. "
             "Bạn vui lòng thử lại sau giây lát nhé!")
TYPING = '<div class="hm-typing"><span></span><span></span><span></span></div>'

DEFAULT_CHIPS = ["Đặt lịch khám ngay", "Đau dạ dày nên ăn gì?", "Triệu chứng tiểu đường", "Hủy lịch hẹn"]
CHIP_VALUE = {"Có, đặt lịch": "có", "Thay đổi thông tin": "không", "Buổi sáng": "sáng", "Buổi chiều": "chiều"}
N_CHIPS = 6
LAST_USER = {"msg": ""}

def chips_for_state(error=False):
    """Gợi ý nhanh theo trạng thái hội thoại (giống nút trả lời nhanh của chatbot thật)."""
    if error:
        return ["Thử lại", "Đặt lịch khám ngay"]
    fl, aw, stage = get_current_flow_state()
    if fl == "booking":
        if stage == "confirm":
            return ["Có, đặt lịch", "Thay đổi thông tin", "Thoát"]
        if aw == "specialty":
            return SPECIALTIES[:5] + ["Thoát"]
        if aw == "date":
            return ["Hôm nay", "Ngày mai", "Thoát"]
        if aw == "time":
            return ["Buổi sáng", "Buổi chiều", "Thoát"]
        return ["Thoát"]
    if fl == "cancel":
        return ["Thoát"]
    return DEFAULT_CHIPS

def chip_updates(labels, interactive=True):
    labels = labels[:N_CHIPS]
    ups = [gr.update(value=l, visible=True, interactive=interactive) for l in labels]
    return ups + [gr.update(visible=False) for _ in range(N_CHIPS - len(labels))]

def step(msg, history):
    msg = (msg or "").strip()
    history = list(history or [])
    msg = CHIP_VALUE.get(msg, msg)
    if msg == "Thử lại":
        msg = LAST_USER["msg"]
    if not msg:
        yield (history, "", *chip_updates(chips_for_state()))
        return
    LAST_USER["msg"] = msg
    history += [{"role": "user", "content": msg}, {"role": "assistant", "content": TYPING}]
    yield (history, "", *chip_updates(chips_for_state(), interactive=False))   # hiện "đang soạn tin…"
    err = False
    try:
        reply = respond(msg)
    except Exception as e:
        print("[HealthMeet] lỗi:", str(e)[:200])
        reply, err = ERROR_MSG, True
    history[-1] = {"role": "assistant", "content": reply}
    yield (history, "", *chip_updates(chips_for_state(err)))

def step_from_chip(label, history):
    yield from step(label, history)

def new_chat():
    reset_chat()
    LAST_USER["msg"] = ""
    return ([{"role": "assistant", "content": WELCOME}], "", *chip_updates(DEFAULT_CHIPS))

# ---- CSS ----
SEND_ICON = ("url(\"data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='white'>"
             "<path d='M2.5 20.5 22 12 2.5 3.5l.01 6.6L16 12 2.51 13.9z'/></svg>\")")
CSS = """
:root, .dark { color-scheme: light; }
.gradio-container { background: linear-gradient(160deg,#e0f2fe 0%,#f0f9ff 55%,#ffffff 100%) !important; max-width: 100% !important; }
footer { display: none !important; }
#hm-app { max-width: 440px; margin: 14px auto !important; background: #fff !important; border-radius: 20px; overflow: hidden;
          border: 1px solid #bae6fd; box-shadow: 0 14px 44px rgba(2,132,199,.22); padding: 0 !important; gap: 0 !important; }
/* header */
#hm-header { background: linear-gradient(135deg,#0369a1,#0ea5e9) !important; padding: 14px 16px !important; gap: 10px !important;
             align-items: center !important; flex-wrap: nowrap !important; border: none !important; }
#hm-brand { display: flex; align-items: center; gap: 12px; }
#hm-brand .logo { width: 42px; height: 42px; border-radius: 50%; background: #e0f2fe; display: flex; align-items: center; justify-content: center; }
#hm-brand .name { color: #fff; font-weight: 700; font-size: 18px; line-height: 1.2; }
#hm-brand .status { color: #e0f2fe; font-size: 12.5px; }
#hm-brand .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #4ade80; margin-right: 6px; }
#hm-reset { flex: 0 0 38px !important; min-width: 38px !important; width: 38px !important; height: 38px; padding: 0 !important; border-radius: 50% !important;
            background: rgba(255,255,255,.18) !important; color: #fff !important; border: none !important; font-size: 18px !important; }
#hm-reset:hover { background: rgba(255,255,255,.32) !important; }
/* khung chat */
#hm-chat { border: none !important; box-shadow: none !important; }
/* 1. nền sáng cho mọi khung chứa (kể cả khi Gradio ở chế độ tối) */
#hm-app #hm-chat, #hm-app #hm-chat > div, #hm-app #hm-chat .wrapper, #hm-app #hm-chat .bubble-wrap,
#hm-app #hm-chat .message-wrap, #hm-app #hm-chat .message-row, #hm-app #hm-chat .flex-wrap,
#hm-app #hm-chat .chatbot, #hm-app #hm-chat .panel-wrap { background: #f8fbfe !important; }
/* 2. bong bóng */
#hm-chat [data-testid="user"], #hm-chat .message.user {
    background: #0284c7 !important; border: none !important; border-radius: 18px 18px 4px 18px !important; }
#hm-chat [data-testid="bot"], #hm-chat .message.bot {
    background: #fff !important; border: 1px solid #e0f2fe !important;
    border-radius: 18px 18px 18px 4px !important; box-shadow: 0 1px 4px rgba(2,132,199,.10) !important; }
/* 3. lớp lồng bên trong: bỏ viền/nền để chỉ còn 1 bong bóng */
#hm-chat .message [data-testid="bot"], #hm-chat .message [data-testid="user"],
#hm-chat [data-testid="bot"] .message.bot, #hm-chat [data-testid="user"] .message.user {
    background: transparent !important; border: none !important; box-shadow: none !important; border-radius: 0 !important; }
/* 4. màu xchữ: bot = đen, user = trắng */
#hm-chat [data-testid="bot"], #hm-chat .message.bot,
#hm-chat [data-testid="bot"] *, #hm-chat .message.bot * { color: #0f172a !important; opacity: 1 !important; }
#hm-chat [data-testid="user"], #hm-chat .message.user,
#hm-chat [data-testid="user"] *, #hm-chat .message.user * { color: #ffffff !important; opacity: 1 !important; }
#hm-chat .message { font-size: 15px; line-height: 1.55; }
#hm-chat .avatar-image { border-radius: 50% !important; background: #e0f2fe; }
/* 5. ẩn nút chia sẻ / xóa / sao chép của Gradio */
#hm-chat .icon-button-wrapper, #hm-chat .message-buttons, #hm-chat .message-buttons-bubble,
#hm-chat button.copy, #hm-chat button[aria-label="Copy message"], #hm-chat button[aria-label="Clear"],
#hm-chat button[aria-label="Share"], #hm-chat button[aria-label="Copy conversation"] { display: none !important; }
#hm-chat .hm-typing span { background: #7dd3fc !important; }
/* ẩn khung đen "đang xử lý" + đồng hồ đếm giây + viền cam của Gradio */
#hm-app .wrap.default, #hm-app .wrap.center, #hm-app .wrap.minimal, #hm-app .translucent, #hm-app .timer,
#hm-app .progress-text, #hm-app .meta-text, #hm-app .meta-text-center, #hm-app .eta-bar,
#hm-app .status-tracker, #hm-app .loading, #hm-app .progress-level { display: none !important; }
#hm-app .generating, #hm-app .pending, #hm-app .block.generating, #hm-app .block.pending {
    border: none !important; outline: none !important; box-shadow: none !important; animation: none !important; }
/* typing */
.hm-typing { display: flex; gap: 5px; padding: 6px 2px; }
.hm-typing span { width: 8px; height: 8px; border-radius: 50%; background: #7dd3fc; animation: hm-bounce 1.2s infinite ease-in-out; }
.hm-typing span:nth-child(2) { animation-delay: .15s; } .hm-typing span:nth-child(3) { animation-delay: .3s; }
@keyframes hm-bounce { 0%,60%,100% { transform: translateY(0); opacity: .5; } 30% { transform: translateY(-6px); opacity: 1; } }
/* nút trả lời nhanh */
#hm-chips { background: #f8fbfe !important; padding: 6px 14px 10px !important; gap: 8px !important; flex-wrap: wrap !important; border: none !important; }
.hm-chip { flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; background: #fff !important; color: #0369a1 !important;
           border: 1px solid #bae6fd !important; border-radius: 999px !important; font-weight: 600 !important; font-size: 13.5px !important;
           padding: 7px 14px !important; box-shadow: none !important; }
.hm-chip:hover:not([disabled]) { background: #e0f2fe !important; border-color: #38bdf8 !important; }
/* ô nhập */
#hm-input-row { padding: 10px 14px 6px !important; gap: 10px !important; align-items: center !important; flex-wrap: nowrap !important;
                border-top: 1px solid #e2e8f0 !important; background: #fff !important; }
#hm-input, #hm-input > label, #hm-input .container { background: transparent !important; border: none !important; box-shadow: none !important; padding: 0 !important; }
#hm-input textarea { border-radius: 999px !important; border: 1px solid #cbd5e1 !important; background: #fff !important; color: #0f172a !important;
                     padding: 12px 18px !important; font-size: 15px !important; box-shadow: none !important; }
#hm-input textarea:focus { border-color: #0284c7 !important; box-shadow: 0 0 0 3px rgba(2,132,199,.15) !important; }
#hm-send { flex: 0 0 46px !important; min-width: 46px !important; width: 46px !important; height: 46px; border-radius: 50% !important; padding: 0 !important;
           font-size: 0 !important; border: none !important; background: #0284c7 __SEND__ center / 22px no-repeat !important; }
#hm-send:hover { background-color: #0369a1 !important; }
#hm-note { text-align: center; font-size: 11.5px; color: #94a3b8; padding: 2px 16px 12px; background: #fff; }
""".replace("__SEND__", SEND_ICON)

LOGO_SVG = ("<svg width='26' height='26' viewBox='0 0 24 24'><path fill='#0284c7' "
            "d='M9 2h6a1 1 0 0 1 1 1v5h5a1 1 0 0 1 1 1v6a1 1 0 0 1-1 1h-5v5a1 1 0 0 1-1 1H9a1 1 0 0 1-1-1v-5H3a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1h5V3a1 1 0 0 1 1-1z'/></svg>")
HEADER_HTML = (f"<div id='hm-brand'><div class='logo'>{LOGO_SVG}</div><div><div class='name'>{BOT_NAME}</div>"
               "<div class='status'><span class='dot'></span>Đang trực tuyến · Tư vấn &amp; đặt lịch khám</div></div></div>")
NOTE_HTML = ("<div id='hm-note'>Thông tin chỉ mang tính tham khảo, không thay thế bác sĩ.<br>"
             "Trường hợp khẩn cấp hãy gọi <b>115</b>.</div>")

def build(cls, **kw):
    """Tạo component, bỏ qua tham số mà phiên bản Gradio đang dùng không hỗ trợ."""
    ps = inspect.signature(cls.__init__).parameters
    return cls(**{k: v for k, v in kw.items() if k in ps})

def create_ui():
    blocks_kw = dict(title=f"{BOT_NAME} — Trợ lý sức khỏe")
    launch_kw = dict(share=True, debug=False)
    if "css" in inspect.signature(gr.Blocks.__init__).parameters:
        blocks_kw["css"] = CSS
    else:                                   # Gradio ≥ 6: css truyền vào launch()
        launch_kw["css"] = CSS

    with gr.Blocks(**blocks_kw) as demo:
        with gr.Column(elem_id="hm-app"):
            with gr.Row(elem_id="hm-header"):
                gr.HTML(HEADER_HTML)
                btn_reset = gr.Button("↻", elem_id="hm-reset")
            chat = build(gr.Chatbot, value=[{"role": "assistant", "content": WELCOME}], type="messages", elem_id="hm-chat",
                         height=470, show_label=False, container=False, avatar_images=(None, AVATAR),
                         bubble_full_width=False, show_copy_button=False, show_share_button=False,
                         sanitize_html=True, label=BOT_NAME)
            with gr.Row(elem_id="hm-chips"):
                chip_btns = [gr.Button(DEFAULT_CHIPS[i] if i < len(DEFAULT_CHIPS) else "", elem_classes="hm-chip",
                                       visible=i < len(DEFAULT_CHIPS)) for i in range(N_CHIPS)]
            with gr.Row(elem_id="hm-input-row"):
                box = build(gr.Textbox, placeholder="Mô tả triệu chứng hoặc hỏi đặt lịch...", show_label=False, container=False,
                            lines=1, max_lines=4, scale=8, elem_id="hm-input", autofocus=True)
                btn_send = gr.Button("Gửi", elem_id="hm-send", scale=1)
            gr.HTML(NOTE_HTML)

        outs = [chat, box] + chip_btns
        box.submit(step, [box, chat], outs)
        btn_send.click(step, [box, chat], outs)
        for b in chip_btns:
            b.click(step_from_chip, [b, chat], outs)
        btn_reset.click(new_chat, None, outs)

    return demo, launch_kw

if __name__ == "__main__":
    reset_chat()
    demo, launch_kw = create_ui()
    demo.queue().launch(**launch_kw)
