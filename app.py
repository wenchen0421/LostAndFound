import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import ChineseCLIPProcessor, ChineseCLIPModel
import uuid
import json
import hashlib
from supabase import create_client, Client
from torchvision import transforms

# ================= 1. 初始化云端连接 =================
SUPABASE_URL = "https://omcsrdczmaktyxtvmkqe.supabase.co"
SUPABASE_KEY = "sb_publishable_iLRIxg9B21jeiHl986DL5A_72E7eTy9"

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# ================= 2. 基础设置与模型加载 =================
st.set_page_config(page_title="智能失物招领系统", page_icon="🎒", layout="wide")

# 密码加密函数（防止数据库泄露看到明文密码）
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

# ================= 3. 登录与注册模块 =================
if 'logged_in' not in st.session_state:
    st.session_state['logged_in'] = False
    st.session_state['user_id'] = ""

if not st.session_state['logged_in']:
    st.title("🎒 校园智能失物招领平台")
    st.info("欢迎使用！请先登录或注册。")
    
    tab1, tab2 = st.tabs(["🔒 登录", "📝 注册新账号"])
    
    # ----- 登录 Tab -----
    with tab1:
        login_id = st.text_input("学号（10位数字）", key="login_id")
        login_pwd = st.text_input("密码", type="password", key="login_pwd")
        if st.button("登录", type="primary"):
            if len(login_id) != 10 or not login_id.isdigit():
                st.error("学号必须是 10 位数字！")
            elif not login_pwd:
                st.error("请输入密码！")
            else:
                # 去云端查这个学号
                res = supabase.table("users").select("*").eq("student_id", login_id).execute()
                if not res.data:
                    st.error("该学号未注册！")
                else:
                    db_user = res.data[0]
                    if db_user["password"] == hash_password(login_pwd):
                        st.session_state['logged_in'] = True
                        st.session_state['user_id'] = login_id
                        st.success("登录成功！正在跳转...")
                        st.rerun()
                    else:
                        st.error("密码错误！")
                        
    # ----- 注册 Tab -----
    with tab2:
        reg_id = st.text_input("设置学号（10位数字）", key="reg_id")
        reg_pwd = st.text_input("设置密码（最少6位）", type="password", key="reg_pwd")
        reg_pwd2 = st.text_input("确认密码", type="password", key="reg_pwd2")
        
        if st.button("注册账号"):
            # 输入格式校验
            if len(reg_id) != 10 or not reg_id.isdigit():
                st.error("注册失败：学号必须是 10 位纯数字！")
            elif len(reg_pwd) < 6:
                st.error("注册失败：密码长度不能少于 6 位！")
            elif reg_pwd != reg_pwd2:
                st.error("注册失败：两次输入的密码不一致！")
            else:
                # 查重
                check = supabase.table("users").select("*").eq("student_id", reg_id).execute()
                if check.data:
                    st.error("该学号已被注册，请直接登录！")
                else:
                    # 写入云端
                    try:
                        supabase.table("users").insert({
                            "student_id": reg_id,
                            "password": hash_password(reg_pwd)
                        }).execute()
                        st.success("🎉 注册成功！请切换到左侧【登录】标签进行登录。")
                        st.balloons()
                    except Exception as e:
                        st.error(f"注册出错：{str(e)}")
                        
    st.stop() # 未登录时，停止执行下面的代码

# ================= 4. 已登录状态：侧边栏与模型加载 =================
st.sidebar.success(f"👤 当前用户：{st.session_state['user_id']}")
if st.sidebar.button("退出登录"):
    st.session_state['logged_in'] = False
    st.session_state['user_id'] = ""
    st.rerun()

st.sidebar.markdown("---")
menu = st.sidebar.radio("请选择功能模块：", ["📸 拾物者发布", "🔍 失主查找", "🛡️ 拾物者审核中心"])

st.title("🎒 校园智能失物招领平台")
st.markdown("---")

# 延迟加载模型（因为登录阶段不需要模型）
with st.spinner("⏳ 正在唤醒 AI 视觉大脑，请稍候..."):
    @st.cache_resource
    def load_model():
        model_name = "OFA-Sys/chinese-clip-vit-base-patch16"
        model = ChineseCLIPModel.from_pretrained(model_name)
        processor = ChineseCLIPProcessor.from_pretrained(model_name)
        return model, processor
    model, processor = load_model()

# ================= 5. 特征提取 =================
image_preprocess = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])

def get_image_features(image):
    image = image_preprocess(image)
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = model.get_image_features(**inputs)
        features = outputs.image_embeds if hasattr(outputs, 'image_embeds') else (outputs if isinstance(outputs, torch.Tensor) else outputs.pooler_output)
        features = F.normalize(features, p=2, dim=-1)
    return features

def get_text_features(text):
    inputs = processor(text=[text], return_tensors="pt", padding=True)
    with torch.no_grad():
        outputs = model.get_text_features(**inputs)
        features = outputs.text_embeds if hasattr(outputs, 'text_embeds') else (outputs if isinstance(outputs, torch.Tensor) else outputs.pooler_output)
        features = F.normalize(features, p=2, dim=-1)
    return features

# ================= 6. 业务逻辑 =================
user_id = st.session_state['user_id']

# ---------------- 模块一：发布 ----------------
if menu == "📸 拾物者发布":
    st.header("📸 发布捡到的物品")
    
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
                with st.spinner("正在上传至云端..."):
                    try:
                        img_bytes = uploaded_img.getvalue()
                        img_filename = f"{uuid.uuid4().hex[:8]}.jpg"
                        supabase.storage.from_("images").upload(img_filename, img_bytes)
                        img_url = supabase.storage.from_("images").get_public_url(img_filename)
                        
                        img_feature = get_image_features(img)
                        
                        supabase.table("items").insert({
                            "id": str(uuid.uuid4())[:8],
                            "image_url": img_url,
                            "desc_text": text_desc,
                            "contact": contact,
                            "feature": json.dumps(img_feature.tolist()[0]),
                            "publisher_id": user_id,
                            "status": 0
                        }).execute()
                        
                        st.success("🎉 发布成功！")
                        st.balloons()
                    except Exception as e:
                        st.error(f"发布失败：{str(e)}")

# ---------------- 模块二：失主查找 ----------------
elif menu == "🔍 失主查找":
    st.header("🔍 寻找丢失的物品")
    
    search_mode = st.radio("请选择搜索方式：", ["✍️ 输入文字描述", "🖼️ 上传物品照片"])
    query_feature = None
    search_text = ""
    
    if search_mode == "✍️ 输入文字描述":
        search_text = st.text_input("描述物品", "白色雨伞")
        if search_text:
            query_feature = get_text_features(f"一张关于{search_text}的照片")
    else:
        search_img = st.file_uploader("上传照片", type=["jpg", "jpeg", "png"])
        if search_img:
            query_feature = get_image_features(Image.open(search_img).convert("RGB"))
    
    if st.button("开始智能匹配"):
        if query_feature is not None:
            with st.spinner("正在检索..."):
                try:
                    response = supabase.table("items").select("*").eq("status", 0).neq("publisher_id", user_id).execute()
                    items = response.data
                    
                    if not items:
                        st.warning("⚠️ 未找到其他人发布的物品。")
                        st.session_state["search_results"] = []
                    else:
                        results = []
                        for item in items:
                            db_feat = torch.tensor(json.loads(item["feature"])).unsqueeze(0)
                            score = (query_feature @ db_feat.T).item()
                            results.append((score, item))
                        results.sort(key=lambda x: x[0], reverse=True)
                        st.session_state["search_results"] = results
                except Exception as e:
                    st.error(f"查询失败：{str(e)}")

    if "search_results" in st.session_state and st.session_state["search_results"]:
        results = st.session_state["search_results"]
        st.markdown("### 匹配结果")
        found = False
        top_score = results[0][0] if len(results) > 0 else 0
        
        for idx, (score, item) in enumerate(results):
            if score < 0.25: break
            if idx > 0 and (score / top_score) < 0.8: continue
                
            found = True
            st.success(f"✅ 疑似您的物品！相似度：{score * 100:.1f}%")
            col1, col2 = st.columns([1, 3])
            with col1:
                st.image(item["image_url"], caption="匹配物品")
            with col2:
                st.write(f"**描述：** {item['desc_text']}")
                with st.expander("🛡️ 申请认领"):
                    secret = st.text_input("填写隐藏特征", key=f"sec_{item['id']}")
                    if st.button("提交申请", key=f"btn_{item['id']}"):
                        if secret:
                            msg_key = 'msg_' + str(item['id'])
                            try:
                                supabase.table("claims").insert({
                                    "id": str(uuid.uuid4())[:8],
                                    "item_id": item["id"],
                                    "hidden_feature": secret,
                                    "claimant_id": user_id,
                                    "status": 0
                                }).execute()
                                st.session_state[msg_key] = "success"
                            except Exception as e:
                                st.session_state[msg_key] = str(e)
                                
                    msg_key = 'msg_' + str(item['id'])
                    if st.session_state.get(msg_key) == "success":
                        st.success("✅ 已提交！等待审核。")
                    elif st.session_state.get(msg_key):
                        st.error("提交失败: " + st.session_state[msg_key])
            st.markdown("---")
        if not found:
            st.error("❌ 未找到匹配物品。")

# ---------------- 模块三：审核 ----------------
elif menu == "🛡️ 拾物者审核中心":
    st.header("🛡️ 认领审核中心")
    
    try:
        my_items_res = supabase.table("items").select("id").eq("publisher_id", user_id).execute()
        my_item_ids = [i["id"] for i in my_items_res.data]
        
        if not my_item_ids:
            st.write("您还没有发布过任何物品。")
        else:
            claims_res = supabase.table("claims").select("*").eq("status", 0).in_("item_id", my_item_ids).execute()
            claims = claims_res.data
            
            if not claims:
                st.write("您的物品暂无待审核申请。")
            else:
                for claim in claims:
                    item_res = supabase.table("items").select("*").eq("id", claim["item_id"]).execute()
                    item = item_res.data[0]
                    with st.container():
                        col1, col2 = st.columns([1, 3])
                        with col1:
                            st.image(item["image_url"], caption="物品图片")
                        with col2:
                            st.write(f"**物品描述：** {item['desc_text']}")
                            st.write(f"**申请人学号：** 👤 {claim.get('claimant_id', '未知')}")
                            st.write(f"**失主证明：** 🔒 {claim['hidden_feature']}")
                            if st.button("同意认领", key=f"app_{claim['id']}"):
                                supabase.table("claims").update({"status": 1}).eq("id", claim["id"]).execute()
                                supabase.table("items").update({"status": 1}).eq("id", item["id"]).execute()
                                st.success("✅ 已归还！")
                                st.rerun()
                        st.markdown("---")
    except Exception as e:
        st.error(f"加载失败：{str(e)}")
