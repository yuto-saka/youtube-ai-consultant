import datetime
import hashlib
import re
import time
import pandas as pd
import streamlit as st
from googleapiclient.discovery import build
from google import genai
from google.genai import types
from ddgs import DDGS

# ページ設定
st.set_page_config(
    page_title="YouTube AI分析ツール",
    layout="wide"
)

# 日本標準時（JST）の定義（深夜0:00リセット用）
JST = datetime.timezone(datetime.timedelta(hours=9))


# --- サーバー全体で共有されるリロード対策＆結果キャッシュ ---
@st.cache_resource
def get_server_state():
    """ブラウザをリロードしても消えないサーバー側の管理領域"""
    return {
        "date": datetime.datetime.now(JST).date(),
        "total_runs_today": 0,
        "last_run_time": 0.0,
        "analysis_cache": {}  # 同じ動画の再分析を防ぐキャッシュ {cache_key: 結果辞書}
    }


MAX_GLOBAL_FREE_RUNS_PER_DAY = 15  # アプリ全体で1日15回まで無料枠を提供
COOLDOWN_SECONDS = 20              # 連続連打を防ぐ待機秒数


# --- ヘルパー関数 ---
def get_secret_key(key_name: str) -> str:
    try:
        return st.secrets.get(key_name, "")
    except Exception:
        return ""


def extract_video_id(url_or_id: str) -> str:
    url_or_id = url_or_id.strip()
    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",
        r"^([0-9A-Za-z_-]{11})$"
    ]
    for p in patterns:
        match = re.search(p, url_or_id)
        if match:
            return match.group(1)
    return url_or_id


def call_gemini_with_retry(client, contents, max_retries=3, wait_seconds=10):
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=contents
            )
            return response.text
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                raise RuntimeError("QUOTA_EXCEEDED")
            if "503" in err_str and attempt < max_retries - 1:
                st.toast(f"サーバー混雑のため{wait_seconds}秒待機して再試行します ({attempt + 1}/{max_retries})")
                time.sleep(wait_seconds)
            else:
                raise e


def parse_analytics_csv(uploaded_file) -> str:
    if uploaded_file is None:
        return "（アナリティクスCSVは未アップロードです。公開データのみで分析します）"
    try:
        try:
            df = pd.read_csv(uploaded_file, encoding="utf-8")
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding="cp932")

        summary = "【アップロードされたYouTube Studio アナリティクスCSVデータ】\n"
        summary += f"列名一覧: {', '.join(df.columns.tolist())}\n"
        summary += f"全データ行数: {len(df)}行\n\n"
        summary += "▼ データ抜粋（推移・数値）:\n"
        summary += df.head(40).to_string(index=False)
        return summary
    except Exception as e:
        return f"（CSV読み込みエラー: {e}）"


def get_youtube_analytics_data(youtube_api_key: str, video_id: str):
    youtube = build("youtube", "v3", developerKey=youtube_api_key)

    video_res = youtube.videos().list(
        part="snippet,statistics",
        id=video_id
    ).execute()

    if not video_res["items"]:
        raise ValueError("動画が見つかりませんでした。URLまたはIDを確認してください。")

    item = video_res["items"][0]
    snippet = item["snippet"]
    stats = item["statistics"]
    channel_id = snippet["channelId"]

    views = int(stats.get("viewCount", 0))
    likes = int(stats.get("likeCount", 0))
    comment_count = int(stats.get("commentCount", 0))
    like_rate = (likes / views * 100) if views > 0 else 0

    comments = []
    try:
        comment_res = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=15,
            order="relevance",
            textFormat="plainText"
        ).execute()
        for c in comment_res["items"]:
            comments.append(c["snippet"]["topLevelComment"]["snippet"]["textDisplay"])
    except Exception:
        comments.append("（コメントはオフになっています）")

    recent_titles = []
    recent_views = []
    recent_like_rates = []
    channel_desc = ""

    try:
        ch_res = youtube.channels().list(
            part="snippet,contentDetails",
            id=channel_id
        ).execute()
        if ch_res["items"]:
            ch_item = ch_res["items"][0]
            channel_desc = ch_item["snippet"].get("description", "")[:300]
            uploads_playlist_id = ch_item["contentDetails"]["relatedPlaylists"]["uploads"]

            pl_res = youtube.playlistItems().list(
                part="snippet",
                playlistId=uploads_playlist_id,
                maxResults=10
            ).execute()

            recent_ids = []
            for p in pl_res["items"]:
                recent_titles.append(p["snippet"]["title"])
                vid = p["snippet"]["resourceId"]["videoId"]
                if vid != video_id:
                    recent_ids.append(vid)

            if recent_ids:
                stats_res = youtube.videos().list(
                    part="statistics",
                    id=",".join(recent_ids)
                ).execute()
                for s_item in stats_res["items"]:
                    s = s_item["statistics"]
                    v = int(s.get("viewCount", 0))
                    l = int(s.get("likeCount", 0))
                    if v > 0:
                        recent_views.append(v)
                        recent_like_rates.append(l / v * 100)
    except Exception:
        pass

    avg_views = int(sum(recent_views) / len(recent_views)) if recent_views else views
    avg_like_rate = (sum(recent_like_rates) / len(recent_like_rates)) if recent_like_rates else like_rate
    hit_ratio = (views / avg_views) if avg_views > 0 else 1.0

    return {
        "video_id": video_id,
        "title": snippet["title"],
        "channel": snippet["channelTitle"],
        "thumbnail": snippet["thumbnails"].get("high", {}).get("url", ""),
        "channel_desc": channel_desc,
        "recent_titles": recent_titles,
        "views": views,
        "likes": likes,
        "comment_count": comment_count,
        "like_rate": like_rate,
        "avg_views": avg_views,
        "avg_like_rate": avg_like_rate,
        "hit_ratio": hit_ratio,
        "comments": comments
    }


def search_web(query: str, max_results=4) -> str:
    results_text = []
    try:
        with DDGS() as ddgs:
            results = ddgs.text(query, region="jp-jp", max_results=max_results)
            for r in results:
                results_text.append(f"・{r['title']}: {r['body']}")
    except Exception as e:
        results_text.append(f"検索エラー: {e}")
    return "\n".join(results_text)


# --- 3つのAIエージェント ---
def agent1_research_context(client, data):
    query_prompt = f"""
以下のYouTube動画の裏にある背景（チャンネルの特色、出演者の関係性、過去の経緯、テーマの社会的背景など）を調べるためのWeb検索キーワードを3つだけ出力してください。
1行に1キーワードずつ、余計な説明なしで書いてください。
チャンネル名: {data['channel']} / タイトル: {data['title']}
コメントの一部: {" / ".join(data['comments'][:5])}
"""
    q_text = call_gemini_with_retry(client, query_prompt)
    queries = [q.strip() for q in q_text.strip().split("\n") if q.strip()][:3]

    web_info = ""
    for q in queries:
        web_info += f"\n【検索語: {q}】\n" + search_web(q, max_results=4)

    summary_prompt = f"""
あなたはYouTube業界に精通した冷静なリサーチャーです。
【Web検索結果】【直近動画タイトル】【視聴者コメント】をもとに、この動画のジャンルと背景を整理してください。
※ネットの冗談・釣りタイトルと、客観的な事実を必ず区別してください。
※見出しや本文に絵文字は一切使用しないでください。

【Web検索結果】
{web_info}

【直近10本の動画タイトル】
{chr(10).join([f"- {t}" for t in data['recent_titles']])}

【視聴者コメント】
{chr(10).join([f"- {c}" for c in data['comments'][:10]])}

【出力項目】
1. **動画ジャンルの判定**：（例：ゲーム実況・グループエンタメ / 実写バラエティ / ビジネス・教育解説 / Vlog・ライフスタイル / 料理・ハウツー など）
2. **客観的な事実（ファクト）**：チャンネルの特色や出演者、扱っているテーマの確実な事実。
3. **視聴者が期待している文脈・前提**：過去の動画からの流れ、内輪ネタ（プロレス）、または視聴者が抱えている悩み・好奇心など。
"""
    return call_gemini_with_retry(client, summary_prompt), queries


def agent2_visual_mapping(client, data, context_info, studio_csv_text):
    video_url = f"https://www.youtube.com/watch?v={data['video_id']}"
    mapping_prompt = f"""
あなたは映像の「行動記録・構成記録専門のアシスタント」です。
勝手な解釈はせず、動画の**「視覚情報（画面配置・出演者や立ち絵・図解やテロップ）」と「音声・進行」の客観的事実**だけを記録してください。
※見出しや本文に絵文字は一切使用しないでください。

【ジャンル別の観察ルール（動画の種類に合わせて自動切替）】
- **エンタメ・ゲーム実況・実写バラエティの場合**：演者同士の位置・服装・立ち絵・表情の変化、誰が誰に何を言ったか（ボケ・ツッコミ・無視など）を記録する。
- **解説・ビジネス・教育系の場合**：冒頭の結論提示、話の論理構成、図解・スライド・強調テロップの切り替わり、説明が長くなる箇所を記録する。
- **Vlog・ライフスタイル・料理系の場合**：映像のテンポ、カット割り、カメラワーク、BGM・環境音の変化、テロップやナレーションの入れ方を記録する。

※もし【YouTube Studio アナリティクスCSV】に「視聴者維持率の急落ポイント（離脱が多い時間帯）」や「山場」がある場合は、**その時間帯に画面と音声で何が起きていたか**も必ずピンポイントで記録してください。

【事前知識】
{context_info}

【YouTube Studio アナリティクスデータ】
{studio_csv_text}

【視聴者コメント】
{chr(10).join([f"- {c}" for c in data['comments'][:10]])}

【出力項目】
1. **画面構成・出演者（または視覚要素）の整理**
2. **重要な展開・演出のタイムライン記録（5〜7箇所）**
   - タイムスタンプごとに、画面の変化と発言・ナレーションの事実を時系列で正確に記録。
3. **離脱・維持率変化ポイントの映像記録（アナリティクスデータがある場合）**
   - 数値が急落・維持されている時間帯に、動画内で何が起きていたかの事実記録。
"""
    contents = types.Content(
        parts=[
            types.Part(file_data=types.FileData(file_uri=video_url)),
            types.Part(text=mapping_prompt)
        ]
    )
    return call_gemini_with_retry(client, contents)


def agent3_growth_consultant(client, data, context_info, visual_log, studio_csv_text):
    prompt = f"""
あなたは人気YouTuberのチャンネル構成を手掛ける放送作家です。
【公開アナリティクス数値】【YouTube Studio 詳細データ】【事前文脈】【映像・進行記録】をもとに、小手先の編集テクニックではなく、**「視聴者の期待値コントロール」と「構成の緩急（フリとオチの設計）」**という本質的な視点からこの動画を分析してください。

【絶対に守るルール】
1. **小手先の編集テクニックの提案は禁止。** 「早送りにする」「テロップを強調する」「効果音を入れる」「ワイプを出す」といった表層的な編集指示は一切書かないこと。論じるのは「情報の出し順」「話題の切り替え」「視聴者の期待とのギャップ」のみとする。
2. **「削るべき中だるみ」と「削ってはいけない必要なタメ（助走）」を明確に区別すること。**
   - 維持率が下がっている場面やテンポが落ちている場面について、「視聴者がクリック前に抱いた期待（サムネ・タイトルの約束）と画面で起きていることのズレ」を言語化する。
   - 同時に、一見ダレているように見えても「後半の〇〇という山場（オチ）を爆発させるために不可欠な前フリ（助走）」である場面については、**「なぜここは削ってはいけないのか」**を構成作家の視点で擁護・解説すること。
3. **【映像・進行記録】にないセリフやタイムスタンプを捏造しないこと。** 記録にある流れや時間帯の範囲内で正確に論じること。
4. **次回企画案で「クビ」「解散」「大喧嘩」のような安易な釣りタイトルを並べるのは禁止。** 今回の動画が視聴者に受け入れられた本質的な構造（例：ピリついた話題を笑いに昇華するバランスなど）を踏まえた企画を出すこと。
5. 「ハイブリッド」「メタ認知」「ダイナミクス」「記号化」「カタルシス」などの横文字は禁止。普通の日本語で鋭く書くこと。見出しや本文に絵文字は一切使用しないこと。

【公開アナリティクス数値データ】
- 今回の再生数: {data['views']:,}回（直近平均: {data['avg_views']:,}回 → **平均比 {data['hit_ratio']:.2f}倍**）
- 今回の高評価率: {data['like_rate']:.2f}%（直近平均: {data['avg_like_rate']:.2f}%）
- コメント数: {data['comment_count']:,}件

【YouTube Studio 詳細アナリティクスデータ】
{studio_csv_text}

【事前文脈】
{context_info}

【映像・進行記録】
{visual_log}

【出力項目】

1. **「サムネ・タイトルの約束」と「本編」の心理的ギャップ分析**
   - 視聴者はタイトルとサムネイルを見て「どんな結末・どんな感情」を約束されたと思ってクリックしたのか。そして本編を見た結果、その期待がどう裏切られ（あるいは満たされ）、平均比 {data['hit_ratio']:.2f}倍という数字や高評価率・コメント数に繋がったのかを解剖してください。

2. **離脱の心理構造：なぜ視聴者はここで冷めたのか（期待値のズレの特定）**
   - 維持率が落ちた区間、または本編の中で「視聴者の関心が途切れた瞬間」を2箇所特定し、以下の視点で言語化してください。
     - **その瞬間に画面で起きていたこと**（映像・進行記録に基づく事実）
     - **視聴者が冷めた心理的理由**（「クリック前に期待していた本題」と「今見せられている話」の間にどんなズレが生じたのか、なぜ情報の新陳代謝が止まったと感じたのか）
     - **構成上の処方箋**（どの話題の順番を入れ替えるべきだったか、どの情報を先に提示していれば視聴者の期待を繋ぎ止められたか）

3. **プロの構成判断：一見ダレているが「絶対に削ってはいけないタメ（助走）」の特定**
   - 動画の中で、一見すると雑談や緩いやり取りでテンポが落ちているように見えるものの、**「この助走（前フリ）があったからこそ、後半の〇〇の場面が面白くなった」という不可欠なタメの区間**を1〜2箇所特定してください。
   - なぜそこを削ると動画全体の面白さが死んでしまうのか、フリとオチの構造を解説してください。

4. **視聴者の感情を最も動かした「構成の勝利ポイント」ベスト3**
   - 最もウケた・引き込まれた展開を3つ挙げ、事前の空気作りから回収までの「構成上の仕掛け」を解説してください。

5. **今回の構造を応用した「次回企画案」3選**
   - 今回の動画で成功した「視聴者がクリックせずにいられない入口の作り方」と「本編での期待値の回収方法」を応用した次回企画を3つ提案してください（各案：**仮タイトル**／**視聴者に約束する期待値**／**本編での回収の仕掛け**）。
"""
    return call_gemini_with_retry(client, prompt)


def render_analysis_result(result_bundle: dict, is_cached: bool = False):
    """分析結果を画面に描画する共通関数"""
    data = result_bundle["data"]
    final_report = result_bundle["final_report"]
    visual_log = result_bundle["visual_log"]
    context_info = result_bundle["context_info"]
    studio_csv_text = result_bundle["studio_csv_text"]

    if is_cached:
        st.success("この動画はすでに分析済みのため、キャッシュから結果を即座に表示しました（API枠は消費していません）。")

    col_img, col_info = st.columns([1, 2])
    with col_img:
        if data["thumbnail"]:
            st.image(data["thumbnail"], use_container_width=True)
    with col_info:
        st.subheader(data["title"])
        st.write(f"**チャンネル:** {data['channel']}")

        m1, m2, m3 = st.columns(3)
        m1.metric(
            label="再生数（直近平均比）",
            value=f"{data['views']:,} 回",
            delta=f"平均の {data['hit_ratio']:.2f} 倍（平均 {data['avg_views']:,}回）"
        )
        m2.metric(
            label="高評価率（直近平均比）",
            value=f"{data['like_rate']:.2f} %",
            delta=f"{data['like_rate'] - data['avg_like_rate']:+.2f} %（平均 {data['avg_like_rate']:.2f}%）"
        )
        m3.metric(
            label="コメント数",
            value=f"{data['comment_count']:,} 件"
        )

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs([
        "グロース戦略・改善レポート",
        "映像・離脱ポイント記録",
        "事前リサーチメモ",
        "読み込んだCSVデータ"
    ])

    with tab1:
        st.markdown(final_report)
        st.download_button(
            label="レポートをMarkdown形式でダウンロード",
            data=final_report,
            file_name=f"youtube_analysis_{data['video_id']}.md",
            mime="text/markdown"
        )

    with tab2:
        st.markdown(visual_log)

    with tab3:
        st.markdown(context_info)

    with tab4:
        st.text(studio_csv_text)


# --- UI（画面レイアウト） ---
st.title("YouTube AI分析ツール")
st.caption("全ジャンル対応｜アナリティクス（維持率・CTR・平均比）× 映像・構成分析から、離脱の原因と伸びる次の一手を導き出します。")

# サーバー状態の日付リセット確認（日本時間 0:00 基準）
server_state = get_server_state()
today = datetime.datetime.now(JST).date()
if server_state["date"] != today:
    server_state["date"] = today
    server_state["total_runs_today"] = 0
    server_state["analysis_cache"] = {}

with st.sidebar:
    st.header("APIキー設定（任意）")
    st.caption("空欄のままでも、公開中の無料お試し枠でそのまま分析できます。")
    user_yt_key = st.text_input("YouTube Data API Key（任意）", type="password")
    user_gemini_key = st.text_input("Gemini API Key（任意）", type="password")

    st.divider()
    st.header("アナリティクス連携（任意）")
    uploaded_csv = st.file_uploader(
        "YouTube StudioのCSVをアップロード",
        type=["csv"],
        help="YouTube Studio > アナリティクス > 詳細モード > 右上のエクスポート(CSV)からダウンロードした維持率やCTRのCSVファイルを入れられます。"
    )
    if uploaded_csv:
        st.success("アナリティクスCSVを読み込みました。")

    st.divider()
    st.markdown("**使い方**")
    st.markdown("1. 分析したいYouTube動画のURLを入力\n2. （任意）YouTube StudioのCSVを添付\n3. 「分析を開始する」をクリック")

secret_yt_key = get_secret_key("YOUTUBE_API_KEY")
secret_gemini_key = get_secret_key("GEMINI_API_KEY")

using_free_tier = False
if user_yt_key and user_gemini_key:
    active_yt_key = user_yt_key
    active_gemini_key = user_gemini_key
else:
    active_yt_key = secret_yt_key
    active_gemini_key = secret_gemini_key
    using_free_tier = True

if using_free_tier and active_yt_key and active_gemini_key:
    remaining_today = max(0, MAX_GLOBAL_FREE_RUNS_PER_DAY - server_state["total_runs_today"])
    st.info(
        f"現在 **APIキー不要の無料お試しモード** で公開中です（本日の全体残り枠: **{remaining_today} / {MAX_GLOBAL_FREE_RUNS_PER_DAY} 回**・毎日0:00リセット）\n\n"
        "※無制限に分析したい場合は、左サイドバーからご自身のAPIキーを入力してください。"
    )

video_input = st.text_input(
    "分析したいYouTube動画のURL または 動画ID を入力してください",
    placeholder="例: https://www.youtube.com/watch?v=..."
)

if st.button("アナリティクス＆構成分析を開始する", type="primary"):
    if not video_input:
        st.error("YouTube動画のURLまたはIDを入力してください。")
    else:
        video_id = extract_video_id(video_input)
        studio_csv_text = parse_analytics_csv(uploaded_csv)

        # キャッシュキーの作成（動画ID ＋ CSV内容のハッシュ）
        csv_hash = hashlib.md5(studio_csv_text.encode("utf-8")).hexdigest()[:8]
        cache_key = f"{video_id}_{csv_hash}"

        # 1. すでに同じ動画（＋同じCSV条件）がキャッシュにある場合はAPIを使わず即表示
        if cache_key in server_state["analysis_cache"]:
            render_analysis_result(server_state["analysis_cache"][cache_key], is_cached=True)

        # 2. 新規分析の場合のチェック
        elif not active_yt_key or not active_gemini_key:
            st.error("APIキーが設定されていません。左側のサイドバーから YouTube API Key と Gemini API Key を入力してください。")
        elif using_free_tier and server_state["total_runs_today"] >= MAX_GLOBAL_FREE_RUNS_PER_DAY:
            st.warning(
                "本日の無料お試し枠（全体上限）が終了しました。\n\n"
                "引き続き分析する場合は、左側のサイドバーにご自身の無料APIキー（Google AI Studio / Google Cloud）を入力してください。"
            )
        elif using_free_tier and (time.time() - server_state["last_run_time"] < COOLDOWN_SECONDS):
            wait = int(COOLDOWN_SECONDS - (time.time() - server_state["last_run_time"]))
            st.warning(f"アクセス集中防止のため、あと {wait} 秒待ってから再度お試しください。")
        else:
            # 実行カウントを先に記録（リロード対策）
            if using_free_tier:
                server_state["total_runs_today"] += 1
                server_state["last_run_time"] = time.time()

            client = genai.Client(api_key=active_gemini_key)

            try:
                with st.spinner("YouTubeアナリティクスデータと直近10本の平均値を取得中..."):
                    data = get_youtube_analytics_data(active_yt_key, video_id)

                with st.status("3つの専門AIエージェントが連携して分析中...", expanded=True) as status:
                    st.write("**Step 1（リサーチ担当）**: ジャンル判定・チャンネル背景・文脈を調査中...")
                    context_info, queries = agent1_research_context(client, data)
                    st.write(f"└ 検索完了: `{', '.join(queries)}`")

                    st.write("**Step 2（映像・進行記録担当）**: 画面構成・演出・離脱箇所の映像を記録中...")
                    visual_log = agent2_visual_mapping(client, data, context_info, studio_csv_text)
                    st.write("└ 映像・進行タイムライン記録完了")

                    st.write("**Step 3（グロース戦略コンサルタント）**: 維持率・数値と魅力を統合し改善戦略を作成中...")
                    final_report = agent3_growth_consultant(client, data, context_info, visual_log, studio_csv_text)
                    st.write("└ コンサルティングレポート完成")

                    status.update(label="すべての分析が完了しました", state="complete", expanded=False)

                result_bundle = {
                    "data": data,
                    "final_report": final_report,
                    "visual_log": visual_log,
                    "context_info": context_info,
                    "studio_csv_text": studio_csv_text
                }

                # サーバー側にキャッシュ保存（同じ動画の連続分析を防止）
                server_state["analysis_cache"][cache_key] = result_bundle

                render_analysis_result(result_bundle, is_cached=False)

            except RuntimeError as re_err:
                if "QUOTA_EXCEEDED" in str(re_err):
                    st.warning("現在アクセスが集中しており、本日の無料お試しAPI枠が上限に達しました。左側のサイドバーにご自身の無料APIキーを入力するとすぐにご利用いただけます。")
                else:
                    st.error(f"エラーが発生しました: {re_err}")
            except Exception as e:
                st.error(f"エラーが発生しました: {e}")
