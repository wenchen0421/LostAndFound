import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import ChineseCLIPProcessor, ChineseCLIPModel
import uuid
import json
from supabase import create_client, Client
from torchvision import transforms

# ================= 1. 初始化云端连接 =================
# ⚠️⚠️⚠️ 把这里替换成你自己的 Supabase 设置 ⚠️⚠️⚠️
SUPABASE_URL = "https://omcsrdczmaktyxtvmkqe.supabase.co"
SUPABASE_KEY = "sb_publishable_iLRIxg9B21jeiHl986DL5A_72E7eTy9"

# 初始化 Supabase 客户端
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# ================= 2. 基础设置与模型加载 =================
st.set_page_config(page_title="智能失物招领系统", page_icon="🎒", layout="wide")
loading_text = st.info("⏳ 正在唤醒 AI 视觉大脑，请稍候...")


@st.cache_resource
def load_model():
    model_name = "OFA-Sys/chinese-clip-vit-base-patch16"
    model = ChineseCLIPModel.from_pretrained(model_name)
    processor = ChineseCLIPProcessor.from_pretrained(model_name)
    return model, processor


model, processor = load_model()
loading_text.empty()

# ================= 3. 特征提取函数（加入中心裁剪优化） =================
from torchvision import transforms

# 定义预处理：先缩小，再从中心切出一个 224x224 的正方形（切掉四周杂乱的背景）
image_preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224)
])


def get_image_features(image):
    # 1. 关键优化：把图片强制裁掉边缘背景！
    image = image_preprocess(image)

    # 2. 正常提取特征
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = model.get_image_features(**inputs)
        # 兼容提取
        if hasattr(outputs, 'image_embeds'):
            features = outputs.image_embeds
        elif isinstance(outputs, torch.Tensor):
            features = outputs
        elif hasattr(outputs, 'pooler_output'):
            features = outputs.pooler_output
        else:
            features = outputs

        features = F.normalize(features, p=2, dim=-1)
    return features


def get_text_features(text):
    inputs = processor(text=[text], return_tensors="pt", padding=True)
    with torch.no_grad():
        outputs = model.get_text_features(**inputs)
        # 强行提取出 Tensor
        if hasattr(outputs, 'text_embeds'):
            features = outputs.text_embeds
        elif isinstance(outputs, torch.Tensor):
            features = outputs
        elif hasattr(outputs, 'pooler_output'):
            features = outputs.pooler_output
        else:
            features = outputs

        features = F.normalize(features, p=2, dim=-1)
    return features


# ================= 4. 页面与业务逻辑 =================
st.title("🎒 校园智能失物招领平台")
st.markdown("---")
menu = st.sidebar.radio("请选择功能模块：", ["📸 拾物者发布", "🔍 失主查找", "🛡️ 拾物者审核中心"])

# ---------------- 模块一：发布 ----------------
if menu == "📸 拾物者发布":
    st.header("📸 发布捡到的物品")
    st.info("请上传物品图片。系统将自动提取特征并永久保存在云端数据库。")

    col1, col2 = st.columns(2)
    with col1:
        uploaded_img = st.file_uploader("上传物品照片", type=["jpg", "jpeg", "png"])
        if uploaded_img:
            img = Image.open(uploaded_img).convert("RGB")
            st.image(img, caption="预览图片")
    with col2:
        text_desc = st.text_input("拾物者描述（选填）", "")
        contact = st.text_input("您的联系方式（选填）", "")

        if st.button("确认发布"):
            if uploaded_img is not None:
                with st.spinner("正在提取特征并上传至云端..."):
                    try:
                        # 1. 存图到云端图床
                        img_bytes = uploaded_img.getvalue()
                        img_filename = f"{uuid.uuid4().hex[:8]}.jpg"
                        supabase.storage.from_("images").upload(img_filename, img_bytes)
                        # 获取图片公网URL
                        img_url = supabase.storage.from_("images").get_public_url(img_filename)

                        # 2. 提取特征
                        img_feature = get_image_features(img)
                        feat_list = img_feature.tolist()[0]

                        # 3. 写入云数据库
                        supabase.table("items").insert({
                            "id": str(uuid.uuid4())[:8],
                            "image_url": img_url,
                            "desc_text": text_desc,
                            "contact": contact,
                            "feature": json.dumps(feat_list),
                            "status": 0
                        }).execute()

                        st.success("🎉 发布成功！数据已永久保存至云端。")
                        st.balloons()
                    except Exception as e:
                        st.error(f"发布失败：{str(e)}")

# ---------------- 模块二：失主查找 ----------------
elif menu == "🔍 失主查找":
    st.header("🔍 寻找丢失的物品")

    search_mode = st.radio("请选择您的搜索方式：", ["✍️ 输入文字描述（文搜图）", "🖼️ 上传物品照片（图搜图）"])

    query_feature = None
    search_text = ""

    if search_mode == "✍️ 输入文字描述（文搜图）":
        search_text = st.text_input("请描述您丢失的物品", "白色雨伞")
        if search_text:
            query_feature = get_text_features(f"一张关于{search_text}的照片")
    else:
        search_img = st.file_uploader("上传您丢失物品的照片（支持网图截图）", type=["jpg", "jpeg", "png"])
        if search_img:
            img_for_search = Image.open(search_img).convert("RGB")
            st.image(img_for_search, caption="您上传的查询图片", width=200)
            query_feature = get_image_features(img_for_search)

    if st.button("开始智能匹配"):
        if query_feature is not None:
            with st.spinner("正在从云端数据库检索..."):
                try:
                    response = supabase.table("items").select("*").eq("status", 0).execute()
                    items = response.data

                    if not items:
                        st.warning("⚠️ 云端图库暂时为空。")
                    else:
                        results = []
                        for item in items:
                            feature_list = json.loads(item["feature"])
                            db_feat = torch.tensor(feature_list).unsqueeze(0)

                            score = (query_feature @ db_feat.T).item()
                            results.append((score, item))

                        results.sort(key=lambda x: x[0], reverse=True)

                        st.markdown("### 匹配结果")
                        THRESHOLD = 0.25
                        found = False

                        top_score = results[0][0] if len(results) > 0 else 0

                        for idx, (score, item) in enumerate(results):
                            if score < THRESHOLD:
                                break
                            if idx > 0 and (score / top_score) < 0.8:
                                continue

                            found = True
                            st.success(f"✅ 疑似您的物品！相似度：{score * 100:.1f}%")

                            col1, col2 = st.columns([1, 3])
                            with col1:
                                st.image(item["image_url"], caption="匹配物品")
                            with col2:
                                st.write(f"**描述：** {item['desc_text'] if item['desc_text'] else '无'}")
                                with st.expander("🛡️ 申请认领（需通过盲审）"):
                                    secret = st.text_input("填写物品隐藏特征", key=f"sec_{item['id']}")
                                    if st.button("提交申请", key=f"btn_{item['id']}"):
                                        if secret:
                                            msg_key = 'msg_' + str(item['id'])
                                            try:
                                                supabase.table("claims").insert({
                                                    "id": str(uuid.uuid4())[:8],
                                                    "item_id": item["id"],
                                                    "hidden_feature": secret,
                                                    "status": 0
                                                }).execute()
                                                st.session_state[msg_key] = "success"
                                            except Exception as e:
                                                st.session_state[msg_key] = str(e)

                                    msg_key = 'msg_' + str(item['id'])
                                    if st.session_state.get(msg_key) == "success":
                                        st.success("✅ 已提交！请等待拾物者审核。")
                                    elif st.session_state.get(msg_key):
                                        st.error("提交失败，错误信息: " + st.session_state[msg_key])

                            st.markdown("---")

                        if not found:
                            st.error("❌ 暂未找到匹配物品。")
                except Exception as e:
                    st.error(f"查询失败：{str(e)}")

# ---------------- 模块三：审核 ----------------
elif menu == "🛡️ 拾物者审核中心":
    st.header("🛡️ 认领审核中心")

    try:
        claims_res = supabase.table("claims").select("*").eq("status", 0).execute()
        claims = claims_res.data

        if not claims:
            st.write("暂无待审核的申请。")
        else:
            for claim in claims:
                item_res = supabase.table("items").select("*").eq("id", claim["item_id"]).execute()
                if item_res.data:
                    item = item_res.data[0]
                    with st.container():
                        col1, col2 = st.columns([1, 3])
                        with col1:
                            st.image(item["image_url"], caption="物品图片")
                        with col2:
                            st.write(f"**物品描述：** {item['desc_text']}")
                            st.write(f"**失主证明：** 🔒 {claim['hidden_feature']}")
                            if st.button("确认无误，同意认领", key=f"app_{claim['id']}"):
                                supabase.table("claims").update({"status": 1}).eq("id", claim["id"]).execute()
                                supabase.table("items").update({"status": 1}).eq("id", item["id"]).execute()
                                st.success("✅ 审核通过！物品已归还。")
                                st.rerun()
                        st.markdown("---")
    except Exception as e:
        st.error(f"加载审核列表失败：{str(e)}")
