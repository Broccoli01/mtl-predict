import matplotlib.pyplot as plt
import matplotlib.patches as patches

def draw_compact_unet():
    # Setup figure
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Constants
    ENC_X = 2
    DEC_X = 10
    BLOCK_W = 2.5
    BLOCK_H = 1.0
    V_GAP = 1.8
    START_Y = 8.5
    
    # Colors (Paper friendly)
    c_enc = '#d9e6f2' # Light blue
    c_dec = '#d9f2d9' # Light green
    c_bot = '#e6e6fa' # Lavender
    c_attn = '#fff2cc' # Light yellow
    c_head = '#ffe6cc' # Light orange
    c_inter = '#f2d9e6' # Light pink
    c_edge = '#333333'
    
    # Style
    box_style = dict(boxstyle="round,pad=0.1", ec=c_edge, lw=1)
    
    # --- Helper Functions ---
    def draw_block(x, y, w, h, text, color, subtext=None):
        rect = patches.FancyBboxPatch((x, y), w, h, fc=color, **box_style)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=9, fontweight='bold', color='#222')
        if subtext:
             ax.text(x + w/2, y + h*0.15, subtext, ha='center', va='center', fontsize=7, color='#444')
        return (x+w/2, y, x+w/2, y+h, x+w, y+h/2, x, y+h/2) # B, T, R, L

    def draw_attn(x, y, w, h):
        # Small box attached to the right of encoder blocks
        rect = patches.FancyBboxPatch((x, y), w, h, fc=c_attn, **box_style)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, "Std\nAttn", ha='center', va='center', fontsize=6)
        return (x, y+h/2)

    # --- Draw Nodes ---
    
    # Encoders
    encs = []
    enc_labels = ["Enc 1\n(64ch)", "Enc 2\n(128ch)", "Enc 3\n(256ch)", "Enc 4\n(512ch)"]
    enc_dims = ["256x256", "128x128", "64x64", "32x32"]
    
    curr_y = START_Y
    for i in range(4):
        blk = draw_block(ENC_X, curr_y, BLOCK_W, BLOCK_H, enc_labels[i], c_enc, enc_dims[i])
        encs.append(blk)
        curr_y -= V_GAP

    # Bottleneck
    bot_y = curr_y
    bot = draw_block(6, bot_y, BLOCK_W, BLOCK_H, "Bottleneck\n(512ch)", c_bot, "32x32")
    
    # Decoders
    decs = []
    dec_labels = ["Dec 1\n(256ch)", "Dec 2\n(128ch)", "Dec 3\n(64ch)", "Dec 4\n(32ch)"]
    dec_dims = ["64x64", "128x128", "256x256", "256x256"]
    
    # Align decoders with encoders (bottom up)
    # Dec 1 aligns with Enc 3, Dec 2 with Enc 2, etc.
    # Wait, strictly:
    # Enc 4 -> Bottleneck -> Dec 1 (Up from Bot, Skip from Enc 3? No)
    # Standard Unet:
    # Enc 1 (L1) ----------------> Dec (L1)
    #   |                            ^
    # Enc 2 (L2) -------------> Dec (L2)
    #   |                         ^
    # Enc 3 (L3) ----------> Dec (L3)
    #   |                      ^
    # Enc 4 (L4) --------> Dec (L4) ?? No Usually Bottleneck is L5
    
    # Let's map based on the user code:
    # Enc: [64, 128, 256, 512]
    # Bot: 512
    # Dec: [256, 128, 64, 32]
    
    # Layout:
    # Y=4: Enc1 (64) ........................ Dec4 (32)
    # Y=3: Enc2 (128) ....................... Dec3 (64)
    # Y=2: Enc3 (256) ....................... Dec2 (128)
    # Y=1: Enc4 (512) ....................... Dec1 (256)
    # Y=0: ......... Bottleneck (512) .........
    
    # Re-draw based on this alignment
    ax.clear()
    ax.axis('off')
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    
    encs = []
    decs = []
    
    # Y-positions for levels
    levels_y = [8, 6, 4, 2] # Top to Bottom
    
    # Draw Encoders
    for i, y in enumerate(levels_y):
        blk = draw_block(ENC_X, y, BLOCK_W, BLOCK_H, enc_labels[i], c_enc, enc_dims[i])
        encs.append(blk)
        # Add Attn
        draw_attn(ENC_X + BLOCK_W - 0.2, y - 0.3, 0.8, 0.6) # Overlap slightly or put next to it
        
    # Draw Bottleneck
    bot = draw_block(6, 0.2, 4, BLOCK_H, "Bottleneck\n(512ch)", c_bot, "32x32")
    # Add Attn to Bot
    draw_attn(6 + 4 - 0.2, 0.2 - 0.1, 0.8, 0.6) # Just illustrative
    
    # Draw Decoders
    # Dec 1 corresponds to Enc 4 level?
    # Code:
    # Dec 1 (256) connects to Enc 3 (256)?
    # dec_layers[0] takes input from bottom (512->256) and skip from enc[-2] (256)
    # So Dec 1 is at level of Enc 3.
    # Dec 2 at level of Enc 2.
    # Dec 3 at level of Enc 1.
    # Dec 4 is above Enc 1? Or at Enc 1 level?
    # enc_outputs: [E0(64), E1(128), E2(256), E3(512)]
    # dec[0] uses skip enc[-2] = E2. So Dec 1 is at E2 level (Level 2).
    # dec[1] uses skip enc[-3] = E1. So Dec 2 is at E1 level (Level 1).
    # dec[2] uses skip enc[-4] = E0. So Dec 3 is at E0 level (Level 0).
    # dec[3] uses skip enc[0] (fallback/same). So Dec 4 is same level? Or higher?
    # Usually Unet has same depth. The code has 4 dec layers.
    # Let's place Dec 1 at Y=4, Dec 2 at Y=6, Dec 3 at Y=8.
    # Dec 4 (32ch) is an extra upsampling layer. Place it at Y=9.5 or just beside.
    
    # Let's adjust Y levels to fit 5 layers vertically effectively.
    ys = [7.5, 5.5, 3.5, 1.5] # E0, E1, E2, E3
    
    # Encoders Redraw
    encs = []
    for i, y in enumerate(ys):
        blk = draw_block(ENC_X, y, BLOCK_W, BLOCK_H, enc_labels[i], c_enc, enc_dims[i])
        encs.append(blk)
        # Attn
        # Put attn box clearly attached
        ax.add_patch(patches.FancyBboxPatch((ENC_X + BLOCK_W, y+0.2), 0.6, 0.6, fc=c_attn, **box_style))
        ax.text(ENC_X + BLOCK_W + 0.3, y+0.5, "Std\nAttn", fontsize=6, ha='center', va='center')

    # Bottleneck Redraw
    bot = draw_block(6, -0.5, 4, BLOCK_H, "Bottleneck\n(512ch)", c_bot, "32x32") # Lower
    
    # Decoders
    # Dec 1 (256) at Y=3.5 (Match E2)
    d1 = draw_block(DEC_X, ys[2], BLOCK_W, BLOCK_H, "Dec 1\n(256ch)", c_dec, "64x64")
    # Dec 2 (128) at Y=5.5 (Match E1)
    d2 = draw_block(DEC_X, ys[1], BLOCK_W, BLOCK_H, "Dec 2\n(128ch)", c_dec, "128x128")
    # Dec 3 (64) at Y=7.5 (Match E0)
    d3 = draw_block(DEC_X, ys[0], BLOCK_W, BLOCK_H, "Dec 3\n(64ch)", c_dec, "256x256")
    # Dec 4 (32) Above?
    d4 = draw_block(DEC_X, ys[0] + 2.0, BLOCK_W, BLOCK_H, "Dec 4\n(32ch)", c_dec, "256x256")
    
    decs = [d1, d2, d3, d4]

    # --- Connections ---
    
    # Downstream (Encoders): blk = (cx, top_y, cx, bottom_y, right_x, cy, left_x, cy)
    arrow_args = dict(arrowstyle="->", color="#444", lw=1.5)
    for i in range(3):
        ax.annotate("", xy=(encs[i+1][0], encs[i+1][1]), xytext=(encs[i][0], encs[i][3]), arrowprops=arrow_args)
    # To Bottleneck
    ax.annotate("", xy=(bot[0], bot[1]), xytext=(encs[3][0], encs[3][3]), arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.2", color="#444", lw=1.5))
    
    # Upstream (Decoders)
    # Bot to Dec 1
    ax.annotate("", xy=(decs[0][0], decs[0][1]), xytext=(bot[0], bot[3]), arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.2", color="#444", lw=1.5))
    # Dec to Dec
    ax.annotate("", xy=(decs[1][0], decs[1][1]), xytext=(decs[0][0], decs[0][3]), arrowprops=arrow_args)
    ax.annotate("", xy=(decs[2][0], decs[2][1]), xytext=(decs[1][0], decs[1][3]), arrowprops=arrow_args)
    ax.annotate("", xy=(decs[3][0], decs[3][1]), xytext=(decs[2][0], decs[2][3]), arrowprops=arrow_args)
    
    # Skip Connections (right of enc -> left of dec)
    skip_args = dict(arrowstyle="->", color="#666", ls="--", lw=1)
    # Enc 3 (256) -> Dec 1
    ax.annotate("", xy=(decs[0][6], decs[0][7]), xytext=(encs[2][4], encs[2][5]), arrowprops=skip_args)
    # Enc 2 (128) -> Dec 2
    ax.annotate("", xy=(decs[1][6], decs[1][7]), xytext=(encs[1][4], encs[1][5]), arrowprops=skip_args)
    # Enc 1 (64) -> Dec 3
    ax.annotate("", xy=(decs[2][6], decs[2][7]), xytext=(encs[0][4], encs[0][5]), arrowprops=skip_args)
    # Enc 1 (64) -> Dec 4 (Fallback skip)
    ax.annotate("Skip", xy=(decs[3][6], decs[3][7]), xytext=(encs[0][4], encs[0][5]), arrowprops=dict(arrowstyle="->", color="#666", ls="--", lw=1, connectionstyle="arc3,rad=-0.4"))

    # --- Heads & Interaction ---
    # Above Dec 4
    head_y = ys[0] + 4.0
    
    # Interaction Block (Center)
    inter_x = DEC_X + BLOCK_W/2
    inter = draw_block(DEC_X - 1.5, head_y, 5.5, 0.8, "Cross-Task Interaction", c_inter)
    
    # Heads (Task 1 & 2) - between Dec4 and Interaction
    # Actually code: Dec4 -> Heads -> Interaction -> Output
    # So Heads are before Interaction?
    # Code: 
    # task1_out = self.task1_head(x)  <-- x is output of decoder
    # task1_out, task2_out = self.cross_task_interaction(task1_out, task2_out)
    
    # Visual flow: Dec4 -> [Head 1, Head 2] -> [Interaction] -> [Out 1, Out 2]
    
    # Redo Top Section
    # Dec 4 is at ys[0] + 2.0 = 9.5
    # Let's shift everything down to fit.
    
    plt.close()
    # 单图布局：统一比例，保证瓶颈和顶部都在视口内
    fig, ax = plt.subplots(figsize=(11, 10))
    ax.set_xlim(-0.5, 14)
    ax.set_ylim(-0.5, 13)
    ax.axis('off')
    
    # Y 从下到上：Bottleneck -> Enc4 -> (Enc3,Dec1) -> (Enc2,Dec2) -> (Enc1,Dec3) -> Dec4 -> Heads -> Interaction
    y_l3, y_l2, y_l1 = 2.5, 4.5, 6.5
    enc_x = 1.2
    dec_x = 9
    w, h = 2.5, 1.0
    
    # 箭头样式（与第一套一致）
    arrow_args = dict(arrowstyle="->", color="#444", lw=1.5)
    skip_args = dict(arrowstyle="->", color="#666", ls="--", lw=1)
    
    # Draw Encoders (Enc1 在上对应高分辨率)
    e3 = draw_block(enc_x, y_l3, w, h, "Enc 3\n(256ch)", c_enc)
    e2 = draw_block(enc_x, y_l2, w, h, "Enc 2\n(128ch)", c_enc)
    e1 = draw_block(enc_x, y_l1, w, h, "Enc 1\n(64ch)", c_enc)
    e4 = draw_block(enc_x, 0.8, w, h, "Enc 4\n(512ch)", c_enc)
    
    # Draw Input above Enc 1
    ax.annotate("", xy=(e1[0], e1[1]), xytext=(e1[0], e1[1]+0.8), arrowprops=arrow_args)
    ax.text(e1[0], e1[1]+0.95, "Input\n(11ch)", ha='center', va='bottom', fontsize=9)
    
    # Draw Bottleneck（放在可见范围内，避免 y=-0.5 被裁切）
    bot = draw_block(5, 0.2, 3, 1.0, "Bottleneck\n(512ch)", c_bot)
    
    # Draw Decoders
    d1 = draw_block(dec_x, y_l3, w, h, "Dec 1\n(256ch)", c_dec)
    d2 = draw_block(dec_x, y_l2, w, h, "Dec 2\n(128ch)", c_dec)
    d3 = draw_block(dec_x, y_l1, w, h, "Dec 3\n(64ch)", c_dec)
    d4 = draw_block(dec_x, 8.0, w, h, "Dec 4\n(32ch)", c_dec)
    
    # Connect Enc (bottom of one -> top of next)
    ax.annotate("", xy=(e2[0], e2[1]), xytext=(e1[0], e1[3]), arrowprops=arrow_args)
    ax.annotate("", xy=(e3[0], e3[1]), xytext=(e2[0], e2[3]), arrowprops=arrow_args)
    ax.annotate("", xy=(e4[0], e4[1]), xytext=(e3[0], e3[3]), arrowprops=arrow_args)
    ax.annotate("", xy=(bot[0], bot[1]), xytext=(e4[0], e4[3]), arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.2", color="#444"))
    
    # Connect Dec
    ax.annotate("", xy=(d1[0], d1[1]), xytext=(bot[0], bot[3]), arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.2", color="#444"))
    ax.annotate("", xy=(d2[0], d2[1]), xytext=(d1[0], d1[3]), arrowprops=arrow_args)
    ax.annotate("", xy=(d3[0], d3[1]), xytext=(d2[0], d2[3]), arrowprops=arrow_args)
    ax.annotate("", xy=(d4[0], d4[1]), xytext=(d3[0], d3[3]), arrowprops=arrow_args)
    
    # Skips (right of enc -> left of dec)
    ax.annotate("", xy=(d1[6], d1[7]), xytext=(e3[4], e3[5]), arrowprops=skip_args)
    ax.annotate("", xy=(d2[6], d2[7]), xytext=(e2[4], e2[5]), arrowprops=skip_args)
    ax.annotate("", xy=(d3[6], d3[7]), xytext=(e1[4], e1[5]), arrowprops=skip_args)
    ax.annotate("Skip", xy=(d4[6], d4[7]), xytext=(e1[4], e1[5]), arrowprops=dict(arrowstyle="->", color="#666", ls="--", connectionstyle="arc3,rad=-0.5"))

    # Heads (Side by side above Dec 4)
    h1 = draw_block(dec_x - 1.5, 9.5, 2.0, 0.8, "Head 1", c_head)
    h2 = draw_block(dec_x + 1.8, 9.5, 2.0, 0.8, "Head 2", c_head)
    
    # Split arrow from Dec 4
    ax.annotate("", xy=(h1[0], h1[1]), xytext=(d4[0], d4[3]), arrowprops=arrow_args)
    ax.annotate("", xy=(h2[0], h2[1]), xytext=(d4[0], d4[3]), arrowprops=arrow_args)
    
    # Interaction
    # Draw as a bar connecting H1 and H2
    # Or a block above them?
    # They interact, then output.
    # Let's put a block "Interaction" spanning both
    inter = draw_block(dec_x, 11, 4, 0.6, "Cross-Task Interaction", c_inter)
    
    ax.annotate("", xy=(inter[0]-1, inter[1]), xytext=(h1[0], h1[3]), arrowprops=arrow_args)
    ax.annotate("", xy=(inter[0]+1, inter[1]), xytext=(h2[0], h2[3]), arrowprops=arrow_args)
    
    # Outputs
    ax.annotate("Congestion", xy=(inter[0]-1, inter[1]+0.8), xytext=(inter[0]-1, inter[1]), arrowprops=arrow_args)
    ax.annotate("DRC", xy=(inter[0]+1, inter[1]+0.8), xytext=(inter[0]+1, inter[1]), arrowprops=arrow_args)

    # Attn Labels (right side of block: blk[4], blk[5])
    for blk in [e1, e2, e3, e4]:
        ax.text(blk[4]-0.2, blk[5], "+Std", fontsize=7, color='orange', ha='right', fontweight='bold')
    ax.text(bot[4]-0.2, bot[5], "+Std", fontsize=7, color='orange', ha='right', fontweight='bold')

    plt.tight_layout()
    plt.savefig('compact_unet.png', dpi=300)
    plt.close()

draw_compact_unet()
