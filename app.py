import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import ChineseCLIPProcessor, ChineseCLIPModel
import sqlite3
import pickle
import uuid

# ================= 1. 基础设置与模型加载 =================
st.set_page_config(page_title="智能失物招领系统", page_icon="🎒", layout="wide")
loading_text = st.info("⏳ 正在唤醒 AI 视觉大脑（首次加载约需 30-60 秒），请稍候...")


@st.cache_resource
def load_model():
    model_name = "OFA-Sys/chinese-clip-vit-base-patch16"
    model = ChineseCLIPModel.from_pretrained(model_name)
    processor = ChineseCLIPProcessor.from_pretrained(model_name)
    return model, processor


model, processor = load_model()
loading_text.empty()


# ================= 2. 特征提取函数 =================
def get_image_features(image):
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = model.get_image_features(**inputs)
        features = outputs.pooler_output if hasattr(outputs, 'pooler_output') else outputs
        features = F.normalize(features, p=2, dim=-1)
    return features


def get_text_features(text):
    inputs = processor(text=[text], return_tensors="pt", padding=True)
    with torch.no_grad():
        outputs = model.get_text_features(**inputs)
        features = outputs.pooler_output if hasattr(outputs, 'pooler_output') else outputs
        features = F.normalize(features, p=2, dim=-1)
    return features


# ================= 3. 数据库持久化（加分项三） =================
# 建立 SQLite 数据库连接
conn = sqlite3.connect('lost_and_found.db', check_same_thread=False)
c = conn.cursor()
# 创建物品表：ID, 图片路径, 拾物者描述, 拾物者联系方式, 图片特征向量, 状态(0:待认领, 1:已匹配)
c.execute('''CREATE TABLE IF NOT EXISTS items 
             (id TEXT PRIMARY KEY, img_path TEXT, desc TEXT, contact TEXT, feature BLOB, status INTEGER)''')
# 创建认领申请表：ID, 物品ID, 失主隐藏特征描述, 状态(0:待审核, 1:通过)
c.execute('''CREATE TABLE IF NOT EXISTS claims 
             (id TEXT PRIMARY KEY, item_id TEXT, hidden_feature TEXT, status INTEGER)''')
conn.commit()


def add_item(img_path, desc, contact, feature_tensor):
    item_id = str(uuid.uuid4())[:8]
    # 将 Tensor 序列化为二进制存入库
    feat_blob = pickle.dumps(feature_tensor.numpy())
    c.execute("INSERT INTO items (id, img_path, desc, contact, feature, status) VALUES (?, ?, ?, ?, ?, 0)",
              (item_id, img_path, desc, contact, feat_blob))
    conn.commit()


def get_all_items():
    c.execute("SELECT id, img_path, desc, contact, feature, status FROM items")
    rows = c.fetchall()
    items = []
    for row in rows:
        items.append({
            "id": row[0], "img_path": row[1], "desc": row[2],
            "contact": row[3], "feature": pickle.loads(row[4]), "status": row[5]
        })
    return items


# ================= 4. 界面与业务逻辑 =================
st.title("🎒 校园智能失物招领平台")
st.markdown("---")

# 侧边栏分为三个模块
menu = st.sidebar.radio("请选择功能模块：", ["📸 拾物者发布", "🔍 失主查找", "🛡️ 拾物者审核中心"])

# ---------------- 模块一：拾物者发布 ----------------
if menu == "📸 拾物者发布":
    st.header("📸 发布捡到的物品")
    st.info("请上传物品图片（必填）。系统将自动提取跨模态特征并持久化保存。")

    col1, col2 = st.columns(2)
    with col1:
        uploaded_img = st.file_uploader("上传物品照片", type=["jpg", "jpeg", "png"])
        if uploaded_img:
            img = Image.open(uploaded_img).convert("RGB")
            st.image(img, caption="预览图片", width=300)
    with col2:
        text_desc = st.text_input("拾物者描述（选填）", "")
        contact = st.text_input("您的联系方式（选填，我们将严格保密）", "")

        if st.button("确认发布"):
            if uploaded_img is not None:
                with st.spinner("正在提取图片特征并写入数据库..."):
                    # 1. 保存图片到本地
                    if not os.path.exists("images"): os.makedirs("images")
                    img_filename = f"images/{uuid.uuid4().hex[:8]}.jpg"
                    img.save(img_filename)

                    # 2. 提取特征
                    img_feature = get_image_features(img)

                    # 3. 写入数据库
                    add_item(img_filename, text_desc, contact, img_feature)
                    st.success("🎉 发布成功！已存入系统数据库。")
                    st.balloons()
            else:
                st.warning("请上传物品照片！")

# ---------------- 模块二：失主查找 ----------------
elif menu == "🔍 失主查找":
    st.header("🔍 寻找丢失的物品")
    search_mode = st.radio("选择搜索方式：", ["输入文字描述（文搜图）", "上传相似图片（图搜图）"])

    query_feature = None
    prompt_text = ""

    if search_mode == "输入文字描述（文搜图）":
        search_text = st.text_input("请描述您丢失的物品（例如：白色水杯）", "白色水杯")
        if search_text:
            # 【加分项四：Prompt 优化】拼接提示词，让 CLIP 更好理解
            prompt_text = f"一张关于{search_text}的照片"
            st.caption(f"🔍 系统后台智能改写：`{prompt_text}`")

    else:
        # 【加分项一：以图搜图】
        search_img = st.file_uploader("上传您丢失物品的照片（如淘宝截图）", type=["jpg", "jpeg", "png"])
        if search_img:
            query_img = Image.open(search_img).convert("RGB")
            st.image(query_img, width=200)
            prompt_text = "以图搜图查询"

    if st.button("开始智能匹配"):
        if search_mode == "输入文字描述（文搜图）" and search_text:
            query_feature = get_text_features(prompt_text)
        elif search_mode == "上传相似图片（图搜图）" and search_img:
            query_feature = get_image_features(query_img)
        else:
            st.warning("请提供有效的搜索条件！")
            st.stop()

        items = get_all_items()
        if not items:
            st.warning("⚠️ 系统图库为空。")
        else:
            with st.spinner("正在进行跨模态特征比对..."):
                results = []
                for item in items:
                    # 计算余弦相似度
                    score = (query_feature @ torch.tensor(item["feature"]).T).item()
                    results.append((score, item))

                results.sort(key=lambda x: x[0], reverse=True)
                st.markdown("### 匹配结果")
                THRESHOLD = 0.25
                found = False

                for score, item in results:
                    if score > THRESHOLD and item["status"] == 0:  # 只展示还没被认领的
                        found = True
                        st.success(f"✅ 疑似您的物品！相似度：{score * 100:.1f}%")
                        col1, col2 = st.columns([1, 3])
                        with col1:
                            st.image(item["img_path"], width=150)
                        with col2:
                            st.write(f"**拾物者描述：** {item['desc'] if item['desc'] else '无'}")

                            # 【加分项二：隐藏特征盲审】
                            with st.expander("🛡️ 申请认领（需通过盲审）"):
                                st.write(
                                    "为防止恶意冒领，请填写只有失主才知道的**隐藏特征**（例如：杯底有划痕、内部颜色等）：")
                                secret_text = st.text_input("隐藏特征描述", key=f"secret_{item['id']}")
                                if st.button("提交认领申请", key=f"btn_{item['id']}"):
                                    if secret_text:
                                        claim_id = str(uuid.uuid4())[:8]
                                        c.execute(
                                            "INSERT INTO claims (id, item_id, hidden_feature, status) VALUES (?, ?, ?, 0)",
                                            (claim_id, item["id"], secret_text))
                                        conn.commit()
                                        st.success("✅ 申请已提交！请等待拾物者审核。")
                                    else:
                                        st.warning("请填写隐藏特征！")
                        st.markdown("---")
                if not found:
                    st.error("❌ 暂未在图库中找到匹配的物品。")

# ---------------- 模块三：拾物者审核中心 ----------------
elif menu == "🛡️ 拾物者审核中心":
    st.header("🛡️ 认领审核中心")
    st.info("这里显示失主提交的认领申请。请核对失主填写的隐藏特征是否与物品相符。")

    # 联表查询：找出所有待审核的认领申请和对应的物品信息
    c.execute('''SELECT claims.id, claims.hidden_feature, items.img_path, items.desc, items.contact, items.id 
                 FROM claims JOIN items ON claims.item_id = items.id 
                 WHERE claims.status = 0 AND items.status = 0''')
    pending_claims = c.fetchall()

    if not pending_claims:
        st.write("暂无待审核的认领申请。")
    else:
        for claim in pending_claims:
            claim_id, hidden_feat, img_path, item_desc, item_contact, item_id = claim
            with st.container():
                col1, col2 = st.columns([1, 3])
                with col1:
                    st.image(img_path, width=150)
                with col2:
                    st.write(f"**物品描述：** {item_desc}")
                    st.write(f"**失主填写的隐藏特征：** 🔒 {hidden_feat}")
                    if st.button("确认无误，同意认领", key=f"approve_{claim_id}"):
                        # 更新认领表状态
                        c.execute("UPDATE claims SET status = 1 WHERE id = ?", (claim_id,))
                        # 更新物品表状态为已认领(1)
                        c.execute("UPDATE items SET status = 1 WHERE id = ?", (item_id,))
                        conn.commit()
                        st.success("✅ 审核通过！物品已成功归还。")
                        st.rerun()  # 刷新页面
                st.markdown("---")
