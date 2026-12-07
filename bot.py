import os
import io
import wave
import asyncio
import discord
from discord.ext import commands
from discord.ext import voice_recv
from dotenv import load_dotenv
from google import genai
from deepgram import DeepgramClient, PrerecordedOptions, FileSource
import edge_tts

load_dotenv()
DISCORD_BOT_TOKEN = os.getenv("DISCORD_BOT_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")

gemini_client = genai.Client(api_key=GEMINI_API_KEY)
deepgram = DeepgramClient(DEEPGRAM_API_KEY)

intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix="!", intents=intents)

session_data = {
    "is_active": False,
    "channel_id": None,
    "history": [],
    "voice_client": None,
    "voice_name": "en-US-JennyNeural",
    "is_bot_speaking": False
}

TUTOR_SYSTEM_PROMPT = """
You are 'Sam', an encouraging, friendly, and patient English conversation tutor.
The user is talking with you via a live voice call.
Guidelines:
1. Keep your spoken responses concise (1-2 sentences) so the conversation flows naturally.
2. Use clear, intermediate-level everyday conversational English.
3. Always ask one natural follow-up question to keep the conversation moving forward.
4. Do not lecture grammar during the conversation.
"""

FEEDBACK_SYSTEM_PROMPT = """
You are an expert English tutor. Analyze the English conversation log between Sam (Tutor) and the Student.
Write an encouraging, practical feedback report in Korean with the following structure:

## 📊 오늘의 전화영어 피드백 리포트

### 1. 🌟 잘한 점 (Strengths)
- 학생이 적극적으로 표현한 점 2가지

### 2. 💡 문장 교정 (Corrections & Better Expressions)
- 학생이 말한 어색하거나 틀린 문장 -> 자연스러운 원어민 표현 2~3개 비교 및 설명

### 3. 📝 오늘의 유용한 단어/숙어 (Key Vocabulary)
- 오늘 대화와 관련된 유용한 표현 3개와 예문

### 4. 🎯 한 줄 총평 및 팁
- 다음 대화를 위한 격려 한마디
"""

async def text_to_speech(text: str, filename: str = "temp_voice.mp3"):
    communicate = edge_tts.Communicate(text, session_data["voice_name"])
    await communicate.save(filename)
    return filename

def play_audio(voice_client, audio_path):
    if not voice_client or not voice_client.is_connected():
        return

    session_data["is_bot_speaking"] = True

    def after_playing(error):
        session_data["is_bot_speaking"] = False
        if error:
            print(f"[Playback Error]: {error}")

    try:
        if voice_client.is_playing():
            voice_client.stop()
        source = discord.FFmpegOpusAudio(audio_path, options="-loglevel warning")
        voice_client.play(source, after=after_playing)
    except Exception as e:
        session_data["is_bot_speaking"] = False
        print(f"[Playback Exception]: {e}")

async def handle_user_speech(user_text, text_channel):
    """사용자 음성 인식 결과를 처리하여 답변 및 음성 송출"""
    if not user_text.strip():
        return

    session_data["history"].append(f"Student: {user_text}")
    await text_channel.send(f"🗣️ **You:** {user_text}")

    recent_context = "\n".join(session_data["history"][-6:])
    prompt = f"{TUTOR_SYSTEM_PROMPT}\n\nRecent Conversation:\n{recent_context}\n\nStudent: {user_text}\nSam:"

    try:
        res = gemini_client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )
        reply = res.text.strip()
        session_data["history"].append(f"Sam: {reply}")

        await text_channel.send(f"🎙️ **Sam:** {reply}")

        audio_file = await text_to_speech(reply)
        play_audio(session_data["voice_client"], audio_file)

    except Exception as e:
        await text_channel.send(f"⚠️ 대화 처리 오류: `{e}`")

class AudioBufferSink(voice_recv.AudioSink):
    """사용자의 마이크 음성 패킷을 버퍼링 후 발화 감지 시 STT 전송"""
    def __init__(self, bot_loop, text_channel):
        super().__init__()
        self.bot_loop = bot_loop
        self.text_channel = text_channel
        self.buffer = bytearray()
        self.silence_count = 0

    def wants_opus(self) -> bool:
        return False  # PCM 48kHz 스테레오 16bit 수신

    def write(self, user, data):
        # 봇이 말하는 도중에는 사용자 수신 버퍼링 건너뜀 (에코 방지)
        if session_data["is_bot_speaking"]:
            return

        pcm = data.pcm
        energy = sum(abs(int.from_bytes(pcm[i:i+2], 'little', signed=True)) for i in range(0, len(pcm), 2)) / (len(pcm) / 2)

        if energy > 500:  # 음성 입력 감지 임계값
            self.buffer.extend(pcm)
            self.silence_count = 0
        else:
            if len(self.buffer) > 0:
                self.silence_count += 1
                # 약 1초간 침묵 유지 시 문장 종료로 판단 (50프레임 ≈ 1초)
                if self.silence_count > 50:
                    audio_data = bytes(self.buffer)
                    self.buffer.clear()
                    self.silence_count = 0
                    asyncio.run_coroutine_threadsafe(self.process_stt(audio_data), self.bot_loop)

    async def process_stt(self, pcm_bytes):
        # 1초 미만의 짧은 잡음은 무시
        if len(pcm_bytes) < 48000 * 2 * 2 * 0.8:
            return

        # WAV 파일 포맷 인메모리 생성 (48000Hz, Stereo, 16-bit)
        wav_io = io.BytesIO()
        with wave.open(wav_io, 'wb') as wav_file:
            wav_file.setnchannels(2)
            wav_file.setsampwidth(2)
            wav_file.setframerate(48000)
            wav_file.writeframes(pcm_bytes)
        wav_io.seek(0)

        try:
            payload: FileSource = {"buffer": wav_io.read()}
            options = PrerecordedOptions(
                model="nova-2",
                language="en",
                smart_format=True
            )
            response = deepgram.listen.rest.v("1").transcribe_file(payload, options)
            transcript = response.results.channels[0].alternatives[0].transcript

            if transcript.strip():
                await handle_user_speech(transcript, self.text_channel)
        except Exception as e:
            print(f"[STT Exception]: {e}")

@bot.event
async def on_ready():
    print("========================================")
    print(f"Logged in as: {bot.user.name}")
    print("AI Voice Call Tutor Bot is ready!")
    print("========================================")

@bot.command(name="start")
async def start_session(ctx):
    if not ctx.author.voice:
        await ctx.send("⚠️ 먼저 통화할 음성 채널에 들어간 뒤 `!start`를 쳐주세요!")
        return

    if session_data["is_active"]:
        await ctx.send("⚠️ 이미 통화 세션이 진행 중입니다.")
        return

    voice_channel = ctx.author.voice.channel
    try:
        # 음성 수신 전용 클라이언트(VoiceRecvClient)로 연결
        vc = await voice_channel.connect(cls=voice_recv.VoiceRecvClient)
        session_data["voice_client"] = vc
    except Exception as e:
        await ctx.send(f"⚠️ 연결 실패: {e}")
        return

    session_data["is_active"] = True
    session_data["channel_id"] = ctx.channel.id
    session_data["history"] = []

    # 음성 수신 리스너 등록
    loop = asyncio.get_running_loop()
    sink = AudioBufferSink(loop, ctx.channel)
    vc.listen(sink)

    greeting = "Hello! I'm Sam. It's so nice to talk to you. How are you doing today?"
    session_data["history"].append(f"Sam: {greeting}")

    await ctx.send("📞 **실시간 전화영어 통화가 연결되었습니다!**\n🎙️ 이제 마이크로 편하게 영어로 말씀하시면 됩니다. (종료: `!end`)")
    await ctx.send(f"🎙️ **Sam:** {greeting}")

    audio_file = await text_to_speech(greeting)
    play_audio(session_data["voice_client"], audio_file)

@bot.command(name="end")
async def end_session(ctx):
    if not session_data["is_active"]:
        await ctx.send("진행 중인 세션이 없습니다.")
        return

    await ctx.send("⏹️ **통화를 종료합니다. 피드백 리포트를 작성 중입니다...**")

    if session_data["voice_client"]:
        if session_data["voice_client"].is_listening():
            session_data["voice_client"].stop_listening()
        await session_data["voice_client"].disconnect()
        session_data["voice_client"] = None

    session_data["is_active"] = False

    student_logs = [h for h in session_data["history"] if h.startswith("Student:")]
    if not student_logs:
        await ctx.send("⚠️ 대화 기록이 없어 피드백 생성을 건너뜁니다.")
        return

    full_log = "\n".join(session_data["history"])
    prompt = f"{FEEDBACK_SYSTEM_PROMPT}\n\n[Conversation Log]:\n{full_log}"

    try:
        res = gemini_client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )
        report = res.text.strip()
        if len(report) > 1900:
            for part in [report[i:i+1900] for i in range(0, len(report), 1900)]:
                await ctx.send(part)
        else:
            await ctx.send(report)
    except Exception as e:
        await ctx.send(f"⚠️ 피드백 생성 오류: `{e}`")

bot.run(DISCORD_BOT_TOKEN)