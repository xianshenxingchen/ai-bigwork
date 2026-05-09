import os
import sys
import subprocess
import pandas as pd
from openai import OpenAI
import warnings
warnings.filterwarnings('ignore')

# ================= 配置常量 =================
DEEPSEEK_MODEL = "deepseek-chat"
OUTPUT_DIR = "outputs"

# ================= 核心函数 =================
def get_api_key_direct():
    """直接交互式输入 API Key"""
    print("\n🔑 请输入 DeepSeek API Key:")
    print("💡 获取地址: https://platform.deepseek.com/api_keys")
    try:
        key = input("👤 直接输入: ").strip()
    except KeyboardInterrupt:
        print("\n👋 已取消输入，程序退出。")
        sys.exit(0)

    if not key:
        print("❌ 输入为空，程序终止。")
        sys.exit(1)

    print(f"✅ 已接收 Key (长度: {len(key)} 字符)")
    return key

def test_api_connection(client):
    """快速验证 API Key 是否有效"""
    print("⏳ 正在验证 API 连接与 Key 有效性...")
    try:
        res = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": "回复 OK"}],
            max_tokens=5,
            temperature=0.0
        )
        content = res.choices[0].message.content.strip().upper()
        if "OK" in content:
            print("✅ API 连接测试成功！密钥有效。")
            return True
        else:
            print("❌ API 返回内容异常，请检查 Key 或账户状态。")
            return False
    except Exception as e:
        print(f"❌ 连接测试失败: {type(e).__name__}: {e}")
        print("💡 请检查：1. Key是否正确 2. 是否已开通服务 3. 网络是否通畅")
        return False

def run_pipeline_step(script_name, desc):
    print(f"\n{'='*50}")
    print(f"📦 执行 {desc} ({script_name})...")
    print(f"{'='*50}")
    result = subprocess.run([sys.executable, script_name], capture_output=False)
    if result.returncode != 0:
        print(f"❌ {script_name} 执行失败，请检查上方报错。")
        sys.exit(1)
    print(f"✅ {desc} 完成。")

def build_llm_context():
    ctx = []
    if os.path.exists("data_quality_report.csv"):
        try:
            df_q = pd.read_csv("data_quality_report.csv")
            summary = df_q[["missing_rate_%", "outlier_rate_%"]].describe().to_string()
            ctx.append(f"【数据质量报告摘要】\n{summary}\n(完整数据见 data_quality_report.csv)")
        except Exception as e:
            ctx.append(f"⚠️ 质量报告读取失败: {e}")

    if os.path.exists(f"{OUTPUT_DIR}/model_comparison.csv"):
        try:
            df_m = pd.read_csv(f"{OUTPUT_DIR}/model_comparison.csv")
            ctx.append(f"【模型性能对比】\n{df_m.to_string()}")
        except Exception as e:
            ctx.append(f"⚠️ 模型报告读取失败: {e}")

    if os.path.exists(OUTPUT_DIR):
        charts = [f for f in os.listdir(OUTPUT_DIR) if f.endswith((".png", ".jpg"))]
        ctx.append(f"【已生成分析图表】\n{', '.join(charts) if charts else '无'}")

    ctx.append("""
【任务背景】
数据源：纽约出租车(NYC Taxi)行程记录，已清洗并提取时间/区域特征。
核心指标：区域×时段出行需求量、行程距离、车费、乘客数、高峰时段标记。
建模目标：预测特定区域与时段的出行需求，对比神经网络(MLP)与随机森林(RF)表现。
    """)
    
    full_ctx = "\n".join(ctx)
    MAX_CHARS = 12000
    if len(full_ctx) > MAX_CHARS:
        print(f"⚠️ 上下文过长 ({len(full_ctx)} 字符)，已自动截断至 {MAX_CHARS}")
        full_ctx = full_ctx[:MAX_CHARS] + "\n...(已截断)"
    return full_ctx

def chat_with_llm(question, context, client):
    system_prompt = """你是一个资深数据科学家与城市交通分析专家。
请严格基于提供的【数据质量摘要】【模型性能对比】【图表清单】及【任务背景】回答问题。
要求：
1. 数据驱动：引用具体指标（如MAE、RMSE、缺失率、高峰时段等）支撑结论。
2. 客观严谨：若问题超出数据范围或需额外数据验证，明确说明局限性。
3. 可操作：针对业务场景（如调度、定价、资源分配）给出落地建议。"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"{context}\n\n👤 用户问题：{question}"}
    ]

    print(f"🔍 上下文长度: {len(context)} 字符 | 模型: {DEEPSEEK_MODEL}")
    try:
        response = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=messages,
            temperature=0.3,
            max_tokens=1500,
            stream=False
        )
        if response.choices and len(response.choices) > 0:
            return response.choices[0].message.content
        else:
            return "❌ API 返回空响应，请检查模型配额或网络。"
    except Exception as e:
        print(f"❌ DeepSeek 请求异常: {type(e).__name__}: {e}")
        return None

# ================= 主流程 =================
def main():
    print("🚀 启动 NYC Taxi 数据分析与 DeepSeek 问答流水线...")
    
    # 1. 直接输入并验证 API Key
    api_key = get_api_key_direct()
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    if not test_api_connection(client):
        sys.exit(1)

    # 2. 执行数据处理与建模流水线
    run_pipeline_step("model1.py", "数据清洗与特征工程")
    run_pipeline_step("model2.py", "可视化探索分析")
    run_pipeline_step("model3.py", "建模与对比实验")

    # 3. 构建上下文并进入问答模式
    print("\n📖 正在汇总分析结果，构建大模型上下文...")
    context = build_llm_context()

    print("\n" + "="*60)
    print("💬 流水线执行完毕！已进入【DeepSeek 智能问答】模式")
    print("💡 提示：输入 'exit' 退出 | 输入 'context' 查看当前注入内容")
    print("="*60)

    while True:
        user_q = input("\n👤 请输入您的问题: ").strip()
        if user_q.lower() in ["exit", "quit", "q"]:
            print("👋 感谢使用，再见！")
            break
        if user_q.lower() == "context":
            print("\n" + context + "\n")
            continue
        if not user_q:
            continue

        print("🤖 DeepSeek 正在分析数据并生成回答...\n")
        answer = chat_with_llm(user_q, context, client)
        if answer:
            print(f"💡 {answer}\n")

if __name__ == "__main__":
    main()
